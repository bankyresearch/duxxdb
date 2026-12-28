//! Parquet as DataFusion reads it, except for what it concludes from the
//! lowest and highest values that a file keeps about each column.
//!
//! For floating point columns those leave out "not a number" (NaN), and most
//! files do not say that they did. DataFusion takes them as covering every
//! row. A column of 1.5, NaN and 1.5 would come back as 1.5 three times, and
//! `x > 1.5` would skip the file, although NaN counts as higher than any other
//! number. So for these columns they are not used at all.

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::Session;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, Statistics};
use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
use datafusion::datasource::file_format::parquet::ParquetFormat;
use datafusion::datasource::file_format::{FileFormat, FileMeta};
use datafusion::datasource::physical_plan::{FileScanConfig, FileSource};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{LexOrdering, PhysicalExpr};
use datafusion::physical_expr_adapter::{
    DefaultPhysicalExprAdapterFactory, PhysicalExprAdapter, PhysicalExprAdapterFactory,
};
use datafusion::physical_plan::ExecutionPlan;
use object_store::{ObjectMeta, ObjectStore};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Whether values of this type are, or hold, floating point numbers.
fn floating(kind: &DataType) -> bool {
    match kind {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::Struct(fields) => fields.iter().any(|f| floating(f.data_type())),
        DataType::Dictionary(_, value) => floating(value),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => floating(f.data_type()),
        DataType::RunEndEncoded(_, f) => floating(f.data_type()),
        DataType::Union(fields, _) => fields.iter().any(|(_, f)| floating(f.data_type())),
        _ => false,
    }
}

fn floating_column(schema: &Schema, name: &str) -> bool {
    schema
        .field_with_name(name)
        .is_ok_and(|f| floating(f.data_type()))
}

/// Reads Parquet files. Use it together with [`Predicates`].
#[derive(Debug, Default)]
pub(crate) struct Parquet(ParquetFormat);

fn honest(mut statistics: Statistics, schema: &Schema) -> Statistics {
    for (column, field) in statistics.column_statistics.iter_mut().zip(schema.fields()) {
        if floating(field.data_type()) {
            column.min_value = Precision::Absent;
            column.max_value = Precision::Absent;
            column.sum_value = Precision::Absent;
        }
    }
    statistics
}

/// A file sorted by such a column may have put NaN anywhere.
fn sorted(ordering: Option<LexOrdering>, schema: &Schema) -> Option<LexOrdering> {
    ordering.filter(|o| {
        !o.iter()
            .flat_map(|by| collect_columns(&by.expr))
            .any(|c| floating_column(schema, c.name()))
    })
}

#[async_trait]
impl FileFormat for Parquet {
    fn get_ext(&self) -> String {
        self.0.get_ext()
    }

    fn get_ext_with_compression(&self, compression: &FileCompressionType) -> Result<String> {
        self.0.get_ext_with_compression(compression)
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        self.0.compression_type()
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> Result<SchemaRef> {
        self.0.infer_schema(state, store, objects).await
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Statistics> {
        let found = self.0.infer_stats(state, store, schema.clone(), object);
        Ok(honest(found.await?, &schema))
    }

    async fn infer_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Option<LexOrdering>> {
        let found = self.0.infer_ordering(state, store, schema.clone(), object);
        Ok(sorted(found.await?, &schema))
    }

    async fn infer_stats_and_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<FileMeta> {
        let found = self
            .0
            .infer_stats_and_ordering(state, store, schema.clone(), object);
        let mut found = found.await?;
        found.statistics = honest(found.statistics, &schema);
        found.ordering = sorted(found.ordering, &schema);
        Ok(found)
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        conf: FileScanConfig,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.0.create_physical_plan(state, conf).await
    }

    fn file_source(&self, schema: TableSchema) -> Arc<dyn FileSource> {
        self.0.file_source(schema)
    }
}

/// Fits conditions to the columns of each file, as DataFusion does, and then
/// hides floating point columns in them from the code that skips parts of a
/// file. That code leaves alone what it does not know.
#[derive(Debug)]
pub(crate) struct Predicates;

impl PhysicalExprAdapterFactory for Predicates {
    fn create(&self, table: SchemaRef, file: SchemaRef) -> Result<Arc<dyn PhysicalExprAdapter>> {
        let usual = DefaultPhysicalExprAdapterFactory.create(table, file.clone())?;
        Ok(Arc::new(Predicate { usual, file }))
    }
}

#[derive(Debug)]
struct Predicate {
    usual: Arc<dyn PhysicalExprAdapter>,
    file: SchemaRef,
}

impl PhysicalExprAdapter for Predicate {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let expr = self.usual.rewrite(expr)?;
        if expr.data_type(&self.file)? != DataType::Boolean {
            return Ok(expr); // a value to return, not a condition
        }
        let hide = |node: Arc<dyn PhysicalExpr>| {
            let hidden = node
                .downcast_ref::<Column>()
                .is_some_and(|c| floating_column(&self.file, c.name()));
            Ok(if hidden {
                let node = Arc::new(Hidden(node)) as _;
                Transformed::new(node, true, TreeNodeRecursion::Jump)
            } else {
                Transformed::no(node)
            })
        };
        Ok(expr.transform_down(hide)?.data)
    }
}

/// The same value as the column inside.
#[derive(Debug, Eq)]
struct Hidden(Arc<dyn PhysicalExpr>);

// Not derived: https://github.com/rust-lang/rust/issues/78808
impl PartialEq for Hidden {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq(&other.0)
    }
}

impl Hash for Hidden {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl fmt::Display for Hidden {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl PhysicalExpr for Hidden {
    fn data_type(&self, schema: &Schema) -> Result<DataType> {
        self.0.data_type(schema)
    }

    fn nullable(&self, schema: &Schema) -> Result<bool> {
        self.0.nullable(schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        self.0.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.0]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [child] = <[_; 1]>::try_from(children).expect("one child");
        Ok(Arc::new(Self(child)))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt_sql(f)
    }
}
