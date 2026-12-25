#![allow(dead_code)] // each test file uses its own part of this

use duxx_analytics::arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray, UInt64Array};
use duxx_analytics::arrow::record_batch::RecordBatch;
use duxx_analytics::arrow::util::pretty::pretty_format_batches;
use duxx_analytics::{AllowAll, AllowList, Engine, Error, Limits, SearchSource, Session};
use duxx_memory::{MemoryMeta, MemoryStore};
use parquet::arrow::ArrowWriter;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const DIM: usize = 8;

pub fn vector(seed: u64) -> Vec<f32> {
    (0..DIM)
        .map(|i| ((seed + 1) as f32 * (i + 1) as f32).sin())
        .collect()
}

/// A toy embedding that depends on the text only.
pub fn embed(text: &str) -> Vec<f32> {
    vector(text.bytes().map(u64::from).sum())
}

pub fn write(path: &Path, columns: Vec<(&str, ArrayRef)>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Orders `from..to`; order `i` points at memory `i`.
pub fn write_orders(path: &Path, from: u64, to: u64) {
    let ids = from..to;
    write(
        path,
        vec![
            (
                "id",
                Arc::new(Int64Array::from_iter_values(ids.clone().map(|i| i as i64))) as _,
            ),
            (
                "memory_id",
                Arc::new(UInt64Array::from_iter_values(ids.clone())) as _,
            ),
            (
                "city",
                Arc::new(StringArray::from_iter_values(
                    ids.clone()
                        .map(|i| ["Pune", "Delhi", "Goa"][i as usize % 3]),
                )) as _,
            ),
            (
                "amount",
                Arc::new(Float64Array::from_iter_values(ids.map(|i| i as f64 * 1.5))) as _,
            ),
        ],
    );
}

/// 60 memories, ids 1 to 60, shared between the keys `alice` and `bob`.
pub fn store() -> MemoryStore {
    let store = MemoryStore::new(DIM);
    for i in 1..=60u64 {
        let key = if i % 2 == 0 { "alice" } else { "bob" };
        let meta = MemoryMeta {
            importance: Some(i as f32),
            kind: (i % 3 == 0).then(|| "episodic".to_string()),
            tags: vec![format!("t{}", i % 4), "all".into()],
            provenance: (i % 5 == 0).then(|| format!("crm:{i}")),
        };
        let topic = ["refund late", "wallet blue", "refund wallet"][i as usize % 3];
        store
            .remember_with(key, format!("{key} {topic} {i}"), vector(i), meta)
            .unwrap();
    }
    store
}

pub struct Fixture {
    pub dir: tempfile::TempDir,
    pub engine: Engine,
    pub store: MemoryStore,
}

/// `orders` and `secret` tables, `private.pay` table, `memories` and `hidden`
/// search sources.
pub async fn fixture_with(limits: Limits) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new(limits).unwrap();
    for (table, file) in [
        ("orders", "orders.parquet"),
        ("secret", "topsecretfile.parquet"),
        ("private.pay", "pay.parquet"),
    ] {
        let path = dir.path().join(file);
        write_orders(&path, 1, 61);
        engine.register_parquet(table, &path).await.unwrap();
    }
    let store = store();
    for name in ["memories", "hidden"] {
        let source = SearchSource::new(store.clone(), |t: &str| Ok(embed(t)));
        engine.register_search(name, source).unwrap();
    }
    Fixture { dir, engine, store }
}

pub async fn fixture() -> Fixture {
    fixture_with(Limits {
        threads: 2,
        ..Limits::default()
    })
    .await
}

impl Fixture {
    /// Sees everything, as `alice`.
    pub fn open(&self) -> Session {
        self.engine
            .session(Arc::new(AllowAll))
            .with_agent_key("alice")
    }

    /// Sees `orders` and `memories` only, as `alice`.
    pub fn limited(&self) -> Session {
        let policy = AllowList::new()
            .table("orders")
            .unwrap()
            .search("memories")
            .unwrap();
        self.engine
            .session(Arc::new(policy))
            .with_agent_key("alice")
    }
}

pub async fn rows(session: &Session, sql: &str) -> Vec<RecordBatch> {
    match session.query(sql).await {
        Ok(q) => q.collect().await.unwrap_or_else(|e| panic!("{sql}: {e}")),
        Err(e) => panic!("{sql}: {e}"),
    }
}

/// The result as printed text.
pub async fn text(session: &Session, sql: &str) -> String {
    pretty_format_batches(&rows(session, sql).await)
        .unwrap()
        .to_string()
}

/// Cells of a result, row by row, as text.
pub async fn cells(session: &Session, sql: &str) -> Vec<Vec<String>> {
    let table = text(session, sql).await;
    table
        .lines()
        .filter(|l| l.starts_with('|'))
        .skip(1)
        .map(|l| {
            l.trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        })
        .collect()
}

pub async fn error(session: &Session, sql: &str) -> Error {
    match session.query(sql).await {
        Err(e) => e,
        Ok(q) => match q.collect().await {
            Err(e) => e,
            Ok(b) => panic!("{sql} should fail but returned {b:?}"),
        },
    }
}

/// Wait until the engine has let go of everything it was using.
pub async fn until_idle(engine: &Engine) {
    let start = Instant::now();
    while engine.active_queries() > 0 || engine.memory_in_use() > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "work goes on after the query ended"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
