//! Run a read-only SQL query and print the result.
//!
//! ```text
//! cargo run -p duxx-analytics --example query
//!     a query over sample orders joined with a memory search
//! cargo run -p duxx-analytics --example query -- "SELECT city, sum(amount) FROM data GROUP BY city"
//!     your own SQL over the sample orders, as the table `data`
//! cargo run -p duxx-analytics --example query -- "SELECT count(*) FROM data" my.parquet
//!     your own SQL over your own Parquet file or folder
//! ```

use duxx_analytics::arrow::array::{Float64Array, Int64Array, StringArray, UInt64Array};
use duxx_analytics::arrow::record_batch::RecordBatch;
use duxx_analytics::arrow::util::pretty::print_batches;
use duxx_analytics::{AllowAll, Engine, Limits, SearchSource};
use duxx_memory::MemoryStore;
use parquet::arrow::ArrowWriter;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const DEMO: &str = "
SELECT m.rank, round(m.score, 4) AS score, m.text, o.id AS order_id, o.city, o.amount
FROM search('memories', 'refund for a late parcel', 5) AS m
JOIN data AS o ON o.memory_id = m.id
ORDER BY m.rank";

const NOTES: [(&str, &str, f64); 6] = [
    ("asked for a refund, parcel was late", "Pune", 1250.0),
    ("wants a blue wallet as a gift", "Delhi", 890.0),
    ("refund done, happy with the service", "Goa", 430.0),
    ("parcel arrived late but intact", "Pune", 2100.0),
    ("changed the delivery address", "Delhi", 75.5),
    ("asked about bulk prices", "Goa", 15000.0),
];

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let sql = args.next().unwrap_or_else(|| DEMO.to_string());

    let scratch = tempfile::tempdir()?;
    let data = match args.next() {
        Some(path) => PathBuf::from(path),
        None => write_sample(scratch.path())?,
    };

    let engine = Engine::new(Limits::default())?;
    engine.register_parquet("data", &data).await?;
    engine.register_search(
        "memories",
        SearchSource::new(sample_memories()?, |t| Ok(embed(t))),
    )?;

    // One local user, so everything registered is allowed.
    let session = engine.session(Arc::new(AllowAll)).with_agent_key("demo");
    print_batches(&session.query(&sql).await?.collect().await?)?;
    Ok(())
}

fn write_sample(dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let n = NOTES.len() as i64;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(101..101 + n)) as _,
        ),
        (
            "memory_id",
            Arc::new(UInt64Array::from_iter_values(1..=n as u64)) as _,
        ),
        (
            "city",
            Arc::new(StringArray::from_iter_values(NOTES.map(|x| x.1))) as _,
        ),
        (
            "amount",
            Arc::new(Float64Array::from_iter_values(NOTES.map(|x| x.2))) as _,
        ),
    ])?;
    let path = dir.join("orders.parquet");
    let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(path)
}

/// Ids start at 1, so memory `i` is about order `100 + i`.
fn sample_memories() -> Result<MemoryStore, Box<dyn Error>> {
    let store = MemoryStore::new(DIM);
    for (text, _, _) in NOTES {
        store.remember("demo", text, embed(text))?;
    }
    Ok(store)
}

const DIM: usize = 64;

/// Counts words into buckets: enough for a demo, not a real embedding.
fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    for word in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let bucket = word
            .bytes()
            .fold(7usize, |h, b| h * 31 % 10_007 + b as usize);
        v[bucket % DIM] += 1.0;
    }
    v
}
