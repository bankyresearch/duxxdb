//! `search(source, text, k [, vector])`: DuxxDB's hybrid recall as a table.

use crate::catalog::Visible;
use crate::error::SearchFailed;
use arrow::array::{
    ArrayRef, AsArray, Float32Array, Int64Array, ListBuilder, StringArray, StringBuilder,
    TimestampNanosecondArray, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Float32Type, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use datafusion::catalog::streaming::StreamingTable;
use datafusion::catalog::{TableFunctionArgs, TableFunctionImpl, TableProvider};
use datafusion::common::{plan_datafusion_err, plan_err, ScalarValue};
use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::SendableRecordBatchStream;
use duxx_memory::{MemoryHit, MemoryStore};
use std::fmt;
use std::sync::{Arc, LazyLock};

/// Name of the table function in SQL.
pub(crate) const SEARCH: &str = "search";

/// Any error an embedding function can return. It is logged, not shown.
pub type EmbedError = Box<dyn std::error::Error + Send + Sync>;

type Embed = dyn Fn(&str) -> Result<Vec<f32>, EmbedError> + Send + Sync;

/// A memory store that SQL can search, and how to embed the search text.
#[derive(Clone)]
pub struct SearchSource {
    store: MemoryStore,
    embed: Arc<Embed>,
}

impl SearchSource {
    /// `embed` must produce the same kind of vectors the store was filled
    /// with. It runs on a thread where blocking, such as an HTTP call, is
    /// fine. It is not called when the SQL passes its own vector.
    pub fn new(
        store: MemoryStore,
        embed: impl Fn(&str) -> Result<Vec<f32>, EmbedError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            store,
            embed: Arc::new(embed),
        }
    }
}

impl fmt::Debug for SearchSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SearchSource")
    }
}

static SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let utc = || DataType::Timestamp(TimeUnit::Nanosecond, Some("+00:00".into()));
    let tag = Field::new("item", DataType::Utf8, true);
    Arc::new(Schema::new(vec![
        Field::new("rank", DataType::Int64, false),
        Field::new("id", DataType::UInt64, false),
        Field::new("score", DataType::Float32, false),
        Field::new("key", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, true),
        Field::new("tags", DataType::List(Arc::new(tag)), false),
        Field::new("provenance", DataType::Utf8, true),
        Field::new("importance", DataType::Float32, false),
        Field::new("created_at", utc(), true),
        Field::new("access_count", DataType::UInt64, false),
        Field::new("last_recalled_at", utc(), true),
    ]))
});

/// The `search` function of one session. The agent key comes from the host
/// and is held here; no argument of the function can name or change it.
pub(crate) struct SearchFunction {
    pub visible: Visible,
    pub agent_key: Option<Arc<str>>,
    pub max_rows: usize,
}

impl fmt::Debug for SearchFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SearchFunction")
    }
}

impl TableFunctionImpl for SearchFunction {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (source, text, k, vector) = match args.exprs() {
            [s, t, k] => (s, t, k, None),
            [s, t, k, v] => (s, t, k, Some(v)),
            _ => return plan_err!("usage: search(source, text, k [, vector])"),
        };
        let source_name = string(source, "source")?;
        let source = self
            .visible
            .registry
            .name(&source_name)
            .ok()
            .and_then(|n| self.visible.search(&n))
            .ok_or_else(|| plan_datafusion_err!("search source '{source_name}' not found"))?;
        let Some(key) = &self.agent_key else {
            return plan_err!("search needs an agent key, and this session has none");
        };
        let search = Search {
            source: source.clone(),
            key: key.clone(),
            text: string(text, "text")?,
            k: row_count(k, self.max_rows)?,
            vector: vector.map(|v| numbers(v, source.store.dim())).transpose()?,
        };
        let table = StreamingTable::try_new(SCHEMA.clone(), vec![Arc::new(search)])?;
        Ok(Arc::new(table))
    }
}

/// Arguments arrive already simplified, so a constant expression is a literal.
fn literal<'a>(e: &'a Expr, what: &str) -> DfResult<&'a ScalarValue> {
    match e {
        Expr::Literal(v, _) if !v.is_null() => Ok(v),
        _ => plan_err!("search: {what} must be a constant"),
    }
}

fn string(e: &Expr, what: &str) -> DfResult<String> {
    match literal(e, what)?.try_as_str() {
        Some(Some(s)) => Ok(s.to_string()),
        _ => plan_err!("search: {what} must be text"),
    }
}

fn row_count(e: &Expr, max: usize) -> DfResult<usize> {
    let v = literal(e, "k")?;
    if v.data_type().is_integer() {
        if let Ok(ScalarValue::Int64(Some(k))) = v.cast_to(&DataType::Int64) {
            if k >= 1 && k as u64 <= max as u64 {
                return Ok(k as usize);
            }
        }
    }
    plan_err!("search: k must be a whole number from 1 to {max}")
}

fn numbers(e: &Expr, dim: usize) -> DfResult<Vec<f32>> {
    let list = DataType::List(Arc::new(Field::new("item", DataType::Float32, true)));
    // A failed cast means the argument was not an array of numbers.
    if let Ok(ScalarValue::List(array)) = literal(e, "vector")?.cast_to(&list) {
        let values = array.value(0);
        let vector = values.as_primitive::<Float32Type>().iter().collect();
        if let Some(vector) = usable(vector, dim) {
            return Ok(vector);
        }
    }
    plan_err!("search: vector must be an array of {dim} finite numbers")
}

fn usable(vector: Option<Vec<f32>>, dim: usize) -> Option<Vec<f32>> {
    vector.filter(|v| v.len() == dim && v.iter().all(|x| x.is_finite()))
}

/// One planned search. It runs when the query runs, not when it is planned,
/// so `EXPLAIN` searches nothing.
struct Search {
    source: SearchSource,
    key: Arc<str>,
    text: String,
    k: usize,
    vector: Option<Vec<f32>>,
}

impl fmt::Debug for Search {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Search")
    }
}

impl PartitionStream for Search {
    fn schema(&self) -> &SchemaRef {
        &SCHEMA
    }

    fn execute(&self, ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let SearchSource { store, embed } = self.source.clone();
        let (key, text, k) = (self.key.clone(), self.text.clone(), self.k);
        let vector = self.vector.clone();
        let run = move || -> Result<RecordBatch, EmbedError> {
            let vector = match vector {
                Some(v) => v,
                None => usable(Some(embed(&text)?), store.dim())
                    .ok_or("the embedding has the wrong size or is not finite")?,
            };
            Ok(to_batch(&store.recall_readonly(&key, &text, &vector, k)?)?)
        };
        let rows = async move {
            let done = tokio::task::spawn_blocking(run).await;
            // The first error is a panic, in the embedding function or below.
            let batch = done.unwrap_or_else(|e| Err(e.into())).map_err(|e| {
                tracing::warn!(error = %e, "search failed");
                DataFusionError::External(Box::new(SearchFailed))
            })?;
            // Counts towards the engine's memory limit while it is handed on.
            let memory = MemoryConsumer::new(SEARCH).register(ctx.memory_pool());
            memory.try_grow(batch.get_array_memory_size())?;
            Ok(batch)
        };
        Box::pin(RecordBatchStreamAdapter::new(
            SCHEMA.clone(),
            futures::stream::once(rows),
        ))
    }
}

fn to_batch(hits: &[MemoryHit]) -> Result<RecordBatch, arrow::error::ArrowError> {
    fn all<'a, T, A: FromIterator<T> + 'static>(
        hits: &'a [MemoryHit],
        f: impl Fn(&'a MemoryHit) -> T,
    ) -> Arc<A> {
        Arc::new(hits.iter().map(f).collect())
    }
    // Zero stands for "not known" and "never" in the store.
    let time = |ns: u128| i64::try_from(ns).ok().filter(|ns| *ns != 0);
    let times = |f: fn(&MemoryHit) -> u128| -> ArrayRef {
        let array: TimestampNanosecondArray = hits.iter().map(|h| time(f(h))).collect();
        Arc::new(array.with_timezone("+00:00"))
    };
    let mut tags = ListBuilder::new(StringBuilder::new());
    for hit in hits {
        tags.append_value(hit.memory.tags.iter().map(Some));
    }
    RecordBatch::try_new(
        SCHEMA.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=hits.len() as i64)),
            all::<_, UInt64Array>(hits, |h| Some(h.memory.id)),
            all::<_, Float32Array>(hits, |h| Some(h.score)),
            all::<_, StringArray>(hits, |h| Some(h.memory.key.as_str())),
            all::<_, StringArray>(hits, |h| Some(h.memory.text.as_str())),
            all::<_, StringArray>(hits, |h| h.memory.kind.as_deref()),
            Arc::new(tags.finish()),
            all::<_, StringArray>(hits, |h| h.memory.provenance.as_deref()),
            all::<_, Float32Array>(hits, |h| Some(h.memory.importance)),
            times(|h| h.memory.created_at_unix_ns),
            all::<_, UInt64Array>(hits, |h| Some(h.memory.access_count)),
            times(|h| h.memory.last_recalled_unix_ns),
        ],
    )
}
