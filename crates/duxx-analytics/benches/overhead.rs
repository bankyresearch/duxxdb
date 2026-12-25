//! What this crate's layer costs on top of plain DataFusion.
//!
//! Runs the same SQL over the same Parquet file through [`Engine`] and
//! through a plain DataFusion `SessionContext` with the same number of
//! threads, taking turns, and prints the median time of each. Then does the
//! same for `search()` against calling the store directly.
//!
//! `cargo bench -p duxx-analytics --bench overhead` (rows: `DUXX_BENCH_ROWS`)

use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use duxx_analytics::arrow::array::{Float64Array, Int64Array, StringArray};
use duxx_analytics::arrow::record_batch::RecordBatch;
use duxx_analytics::{AllowAll, Engine, Limits, SearchSource};
use duxx_memory::MemoryStore;
use parquet::arrow::ArrowWriter;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const THREADS: usize = 4;

/// Name, SQL, how often to run it.
const QUERIES: [(&str, &str, usize); 8] = [
    ("no table (fixed cost)", "SELECT 1", 400),
    ("count from metadata", "SELECT count(*) FROM t", 200),
    (
        "filter and sum",
        "SELECT sum(amount) FROM t WHERE day < 90 AND city <> 'city_3'",
        40,
    ),
    (
        "group, 50 groups",
        "SELECT city, count(*), avg(amount) FROM t GROUP BY city",
        40,
    ),
    (
        "group, many groups",
        "SELECT customer, sum(amount) AS s FROM t GROUP BY customer ORDER BY s DESC LIMIT 10",
        20,
    ),
    (
        "join with itself",
        "SELECT a.city, count(*) FROM t a JOIN t b ON a.id = b.customer GROUP BY a.city",
        20,
    ),
    (
        "text functions",
        "SELECT max(length(upper(city) || '-' || replace(city, '_', ' '))) FROM t",
        20,
    ),
    (
        "return many rows",
        "SELECT id, city, amount FROM t WHERE day < 60",
        40,
    ),
];

fn main() {
    let rows: usize = std::env::var("DUXX_BENCH_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3_000_000);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("t.parquet");
    write(&file, rows);
    let size = std::fs::metadata(&file).unwrap().len() as f64 / 1e6;
    println!("{rows} rows, {size:.0} MB of Parquet, {THREADS} threads\n");

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(THREADS)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let plain =
            SessionContext::new_with_config(SessionConfig::new().with_target_partitions(THREADS));
        plain
            .register_parquet("t", file.to_str().unwrap(), ParquetReadOptions::default())
            .await
            .unwrap();
        let engine = Engine::new(Limits {
            threads: THREADS,
            memory_bytes: 2 << 30,
            time: None,
            ..Limits::default()
        })
        .unwrap();
        engine.register_parquet("t", &file).await.unwrap();
        let ours = engine.session(Arc::new(AllowAll)).with_agent_key("a");

        println!(
            "{:<24}{:>12}{:>12}{:>12}",
            "query", "plain", "engine", "added"
        );
        for (name, sql, n) in QUERIES {
            let (p, o) = compare(
                n,
                || async { count(&plain.sql(sql).await.unwrap().collect().await.unwrap()) },
                || async { count(&ours.query(sql).await.unwrap().collect().await.unwrap()) },
            )
            .await;
            report(name, p, o);
        }

        let store = memories(20_000);
        let search = SearchSource::new(store.clone(), |_: &str| Ok(vector(7)));
        engine.register_search("m", search).unwrap();
        let sql = "SELECT id, score, text FROM search('m', 'note 42 blue', 10) ORDER BY rank";
        let (p, o) = compare(
            300,
            || async {
                store
                    .recall_readonly("a", "note 42 blue", &vector(7), 10)
                    .unwrap()
                    .len()
            },
            || async { count(&ours.query(sql).await.unwrap().collect().await.unwrap()) },
        )
        .await;
        println!(
            "\n{:<24}{:>12}{:>12}{:>12}",
            "20,000 memories", "direct", "engine", "added"
        );
        report("search, top 10", p, o);
    });
}

fn count(batches: &[RecordBatch]) -> usize {
    batches.iter().map(|b| b.num_rows()).sum()
}

fn report(name: &str, plain: Duration, ours: Duration) {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "{name:<24}{:>9.3} ms{:>9.3} ms{:>+9.3} ms",
        ms(plain),
        ms(ours),
        ms(ours) - ms(plain)
    );
}

/// Median time of each side. They take turns, and swap who goes first, so
/// that a busy moment on the machine or a warm cache favours neither.
async fn compare<A, B, FA, FB>(n: usize, mut plain: A, mut ours: B) -> (Duration, Duration)
where
    A: FnMut() -> FA,
    B: FnMut() -> FB,
    FA: Future<Output = usize>,
    FB: Future<Output = usize>,
{
    assert_eq!(
        plain().await,
        ours().await,
        "both sides must return the same rows"
    );
    let (mut p, mut o) = (Vec::new(), Vec::new());
    for i in 0..n {
        for side in [i % 2, (i + 1) % 2] {
            let start = Instant::now();
            if side == 0 {
                plain().await;
                p.push(start.elapsed());
            } else {
                ours().await;
                o.push(start.elapsed());
            }
        }
    }
    p.sort();
    o.sort();
    (p[n / 2], o[n / 2])
}

/// Repeatable pseudo-random numbers.
fn mix(i: u64) -> u64 {
    let x = (i ^ (i >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb) >> 20
}

fn write(path: &Path, rows: usize) {
    let mut writer = None;
    for start in (0..rows as u64).step_by(100_000) {
        let ids = start..(start + 100_000).min(rows as u64);
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(ids.clone().map(|i| i as i64))) as _,
            ),
            (
                "customer",
                Arc::new(Int64Array::from_iter_values(
                    ids.clone().map(|i| (mix(i) % (rows as u64 / 4)) as i64),
                )) as _,
            ),
            (
                "day",
                Arc::new(Int64Array::from_iter_values(
                    ids.clone().map(|i| (mix(i + 1) % 365) as i64),
                )) as _,
            ),
            (
                "city",
                Arc::new(StringArray::from_iter_values(
                    ids.clone().map(|i| format!("city_{}", mix(i + 2) % 50)),
                )) as _,
            ),
            (
                "amount",
                Arc::new(Float64Array::from_iter_values(
                    ids.map(|i| (mix(i + 3) % 100_000) as f64 / 7.0),
                )) as _,
            ),
        ])
        .unwrap();
        writer
            .get_or_insert_with(|| {
                let file = std::fs::File::create(path).unwrap();
                ArrowWriter::try_new(file, batch.schema(), None).unwrap()
            })
            .write(&batch)
            .unwrap();
    }
    writer.unwrap().close().unwrap();
}

fn vector(seed: u64) -> Vec<f32> {
    (0..64)
        .map(|i| (mix(seed * 64 + i) % 2000) as f32 / 1000.0 - 1.0)
        .collect()
}

fn memories(n: u64) -> MemoryStore {
    let store = MemoryStore::new(64);
    let color = ["blue", "red", "green"];
    let rows = (0..n)
        .map(|i| {
            (
                "a".into(),
                format!("note {i} {}", color[i as usize % 3]),
                vector(i),
            )
        })
        .collect();
    store.remember_batch(rows).unwrap();
    store
}
