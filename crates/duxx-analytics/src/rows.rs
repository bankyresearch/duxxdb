//! Tables whose rows come from the host and not from files, such as those of
//! an operational database.

use crate::error::StorageFailed;
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::ScalarValue;
use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown, TableType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

/// Any error a source of rows can return. It is logged, not shown.
pub type RowsError = Box<dyn std::error::Error + Send + Sync>;

/// The rows of one scan, a batch at a time.
pub type RowBatches = Box<dyn Iterator<Item = Result<RecordBatch, RowsError>> + Send>;

/// Where the rows of a table come from, if not from files.
///
/// Both methods, and the iterator, are called on threads where blocking is
/// fine. A query that names the table twice scans it twice, perhaps at the
/// same time.
pub trait RowSource: Send + Sync {
    /// Start reading the given columns, which are positions in the schema the
    /// table was registered with. Batches must have these columns, in this
    /// order and with the types of that schema.
    ///
    /// Rows for which one of the `conditions` is not true may be left out. The
    /// engine checks all of them again, so ignoring them is always right.
    ///
    /// The iterator is dropped when no more rows are needed.
    fn scan(&self, columns: &[usize], conditions: &[Condition]) -> Result<RowBatches, RowsError>;
}

/// A comparison between a column of whole numbers and a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Condition {
    /// The position of the column in the schema of the table.
    pub column: usize,
    pub comparison: Comparison,
    pub value: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

impl Comparison {
    fn new(operator: &Operator, swapped: bool) -> Option<Self> {
        Some(match (operator, swapped) {
            (Operator::Eq, _) => Self::Equal,
            (Operator::Lt, false) | (Operator::Gt, true) => Self::Less,
            (Operator::LtEq, false) | (Operator::GtEq, true) => Self::LessOrEqual,
            (Operator::Gt, false) | (Operator::Lt, true) => Self::Greater,
            (Operator::GtEq, false) | (Operator::LtEq, true) => Self::GreaterOrEqual,
            _ => return None,
        })
    }
}

fn condition(
    name: &str,
    comparison: Comparison,
    value: &ScalarValue,
    schema: &SchemaRef,
) -> Option<Condition> {
    let column = schema.index_of(name).ok()?;
    if !schema.field(column).data_type().is_integer() || !value.data_type().is_integer() {
        return None;
    }
    match value.cast_to(&DataType::Int64) {
        Ok(ScalarValue::Int64(Some(value))) => Some(Condition {
            column,
            comparison,
            value,
        }),
        _ => None,
    }
}

/// `filter` as conditions that must all hold, or `None` if it is anything
/// else.
fn conditions(filter: &Expr, schema: &SchemaRef) -> Option<Vec<Condition>> {
    match filter {
        Expr::BinaryExpr(b) if b.op == Operator::And => {
            let mut all = conditions(&b.left, schema)?;
            all.extend(conditions(&b.right, schema)?);
            Some(all)
        }
        Expr::BinaryExpr(b) => {
            let (column, value, swapped) = match (b.left.as_ref(), b.right.as_ref()) {
                (Expr::Column(c), Expr::Literal(v, _)) => (c, v, false),
                (Expr::Literal(v, _), Expr::Column(c)) => (c, v, true),
                _ => return None,
            };
            let comparison = Comparison::new(&b.op, swapped)?;
            Some(vec![condition(&column.name, comparison, value, schema)?])
        }
        Expr::Between(b) if !b.negated => {
            match (b.expr.as_ref(), b.low.as_ref(), b.high.as_ref()) {
                (Expr::Column(c), Expr::Literal(low, _), Expr::Literal(high, _)) => Some(vec![
                    condition(&c.name, Comparison::GreaterOrEqual, low, schema)?,
                    condition(&c.name, Comparison::LessOrEqual, high, schema)?,
                ]),
                _ => None,
            }
        }
        _ => None,
    }
}

/// A registered table over a [`RowSource`].
pub(crate) struct Rows {
    pub schema: SchemaRef,
    pub source: Arc<dyn RowSource>,
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Rows")
    }
}

#[async_trait]
impl TableProvider for Rows {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        let judge = |f: &&Expr| match conditions(f, &self.schema) {
            Some(_) => TableProviderFilterPushDown::Inexact,
            None => TableProviderFilterPushDown::Unsupported,
        };
        Ok(filters.iter().map(judge).collect())
    }

    async fn scan(
        &self,
        _: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let columns = match projection {
            Some(columns) => columns.to_vec(),
            None => (0..self.schema.fields().len()).collect(),
        };
        let schema = Arc::new(self.schema.project(&columns)?);
        let scan = Scan {
            schema: schema.clone(),
            source: self.source.clone(),
            columns,
            conditions: filters
                .iter()
                .filter_map(|f| conditions(f, &self.schema))
                .flatten()
                .collect(),
        };
        let exec =
            StreamingTableExec::try_new(schema, vec![Arc::new(scan)], None, None, false, limit)?;
        Ok(Arc::new(exec))
    }
}

#[derive(Clone)]
struct Scan {
    /// The columns this scan gives.
    schema: SchemaRef,
    source: Arc<dyn RowSource>,
    columns: Vec<usize>,
    conditions: Vec<Condition>,
}

impl fmt::Debug for Scan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Rows")
    }
}

impl Scan {
    /// A batch without columns could not say how many rows it has, so one
    /// column is always asked for.
    fn start(&self) -> Result<RowBatches, RowsError> {
        let columns: &[usize] = match self.columns.as_slice() {
            [] => &[0],
            columns => columns,
        };
        self.source.scan(columns, &self.conditions)
    }

    /// Makes sure that a batch is what the plan was made for.
    fn fit(&self, batch: &RecordBatch) -> Result<RecordBatch, RowsError> {
        if self.columns.is_empty() {
            let rows = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
            let empty = RecordBatch::try_new_with_options(self.schema.clone(), vec![], &rows);
            return Ok(empty?);
        }
        let named =
            |s: &SchemaRef| -> Vec<_> { s.fields().iter().map(|f| f.name().clone()).collect() };
        if named(&batch.schema()) != named(&self.schema) {
            return Err(format!(
                "the rows have the columns {:?} and not {:?}",
                named(&batch.schema()),
                named(&self.schema)
            )
            .into());
        }
        // Checks the types, and that columns which cannot be null are not.
        Ok(RecordBatch::try_new(
            self.schema.clone(),
            batch.columns().to_vec(),
        )?)
    }
}

/// A scan between two batches.
struct Reading {
    scan: Scan,
    /// `None` until the first batch is asked for.
    rows: Option<RowBatches>,
}

impl Reading {
    fn next(mut self) -> Result<Option<(RecordBatch, Self)>, RowsError> {
        let rows = match &mut self.rows {
            Some(rows) => rows,
            none => none.insert(self.scan.start()?),
        };
        let Some(batch) = rows.next().transpose()? else {
            return Ok(None);
        };
        Ok(Some((self.scan.fit(&batch)?, self)))
    }
}

impl PartitionStream for Scan {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let most = ctx.session_config().batch_size();
        let memory = MemoryConsumer::new("rows").register(ctx.memory_pool());
        let start = Some(Reading {
            scan: self.clone(),
            rows: None,
        });
        // Each batch is fetched in a call of its own, so a source that nobody
        // reads from for a while holds no thread. Otherwise a join of many
        // such tables could wait for the threads that they hold themselves.
        let batches = futures::stream::try_unfold(
            (start, VecDeque::new(), memory),
            move |(mut reading, mut ready, memory)| async move {
                loop {
                    if let Some(batch) = ready.pop_front() {
                        return Ok(Some((batch, (reading, ready, memory))));
                    }
                    let Some(open) = reading.take() else {
                        return Ok(None);
                    };
                    let fetched = tokio::task::spawn_blocking(move || open.next())
                        .await
                        .unwrap_or_else(|e| Err(e.into())); // a panic in the source
                    let Some((batch, open)) = fetched.map_err(failed)? else {
                        return Ok(None);
                    };
                    reading = Some(open);
                    // Counts towards the memory limit until the next one.
                    memory.try_resize(batch.get_array_memory_size())?;
                    for from in (0..batch.num_rows()).step_by(most) {
                        ready.push_back(batch.slice(from, most.min(batch.num_rows() - from)));
                    }
                }
            },
        );
        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), batches))
    }
}

fn failed(e: RowsError) -> DataFusionError {
    tracing::warn!(error = %e, "reading the rows of a table failed");
    DataFusionError::External(Box::new(StorageFailed))
}
