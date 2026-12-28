//! Tables whose rows the host hands over.

mod common;

use common::*;
use duxx_analytics::arrow::array::{ArrayRef, AsArray, Int64Array, StringArray};
use duxx_analytics::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use duxx_analytics::arrow::record_batch::RecordBatch;
use duxx_analytics::{
    AllowAll, Comparison, Condition, Engine, Error, Limits, RowBatches, RowSource, RowsError,
    Session,
};
use futures::StreamExt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Scans = Arc<Mutex<Vec<(Vec<usize>, Vec<Condition>)>>>;
type Change = fn(usize, RecordBatch) -> Result<RecordBatch, RowsError>;

/// `id` counts from 0 to `rows`; `name` is null for each third row.
struct Source {
    rows: i64,
    batch: i64,
    scans: Scans,
    change: Change,
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("size", DataType::Int32, true),
    ]))
}

impl RowSource for Source {
    fn scan(&self, columns: &[usize], conditions: &[Condition]) -> Result<RowBatches, RowsError> {
        self.scans
            .lock()
            .unwrap()
            .push((columns.to_vec(), conditions.to_vec()));
        let (rows, batch, change) = (self.rows, self.batch, self.change);
        let columns = columns.to_vec();
        let starts = (0..rows).step_by(batch as usize).enumerate();
        Ok(Box::new(starts.map(move |(i, from)| {
            let ids = from..(from + batch).min(rows);
            let all: [ArrayRef; 3] = [
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(StringArray::from_iter(
                    ids.clone().map(|i| (i % 3 != 0).then(|| format!("n{i}"))),
                )),
                Arc::new(duxx_analytics::arrow::array::Int32Array::from_iter_values(
                    ids.map(|i| i as i32 % 10),
                )),
            ];
            let picked = columns.iter().map(|c| all[*c].clone()).collect();
            let schema = Arc::new(schema().project(&columns)?);
            change(i, RecordBatch::try_new(schema, picked)?)
        })))
    }
}

fn open(limits: Limits, rows: i64, batch: i64, change: Change) -> (Engine, Session, Scans) {
    let engine = Engine::new(limits).unwrap();
    let scans = Scans::default();
    let source = Source {
        rows,
        batch,
        change,
        scans: scans.clone(),
    };
    engine
        .register_rows("t", schema(), Arc::new(source))
        .unwrap();
    let session = engine.session(Arc::new(AllowAll));
    (engine, session, scans)
}

fn plain(rows: i64, batch: i64) -> (Engine, Session, Scans) {
    open(Limits::default(), rows, batch, |_, b| Ok(b))
}

#[tokio::test]
async fn rows_are_read_like_a_table() {
    let (_e, s, _) = plain(25_000, 1000);
    let sql = "SELECT count(*), count(name), sum(id), max(name) FROM t";
    assert_eq!(
        cells(&s, sql).await,
        [["25000", "16666", "312487500", "n9998"]]
    );
    let sql = "SELECT name, id FROM t WHERE id > 24996 ORDER BY id";
    assert_eq!(
        cells(&s, sql).await,
        [["n24997", "24997"], ["n24998", "24998"], ["", "24999"]]
    );
    assert_eq!(cells(&s, "SELECT count(*) FROM t").await, [["25000"]]);
    let sql = "SELECT count(*) FROM t a JOIN t b ON a.id = b.id + 1";
    assert_eq!(cells(&s, sql).await, [["24999"]]);
}

#[tokio::test]
async fn only_what_is_needed_is_asked_for() {
    use Comparison::*;
    let (_e, s, scans) = plain(100, 10);
    let c = |column, comparison, value| Condition {
        column,
        comparison,
        value,
    };
    for (sql, columns, conditions) in [
        ("SELECT name FROM t", vec![1], vec![]),
        ("SELECT count(*) FROM t", vec![0], vec![]),
        (
            "SELECT id FROM t WHERE id = 7",
            vec![0],
            vec![c(0, Equal, 7)],
        ),
        (
            "SELECT id FROM t WHERE 7 <= id AND size < 3",
            vec![0, 2],
            vec![c(0, GreaterOrEqual, 7), c(2, Less, 3)],
        ),
        (
            "SELECT id FROM t WHERE id BETWEEN 3 AND 5",
            vec![0],
            vec![c(0, GreaterOrEqual, 3), c(0, LessOrEqual, 5)],
        ),
        // Not a condition a source could use, so it hears nothing of it.
        ("SELECT id FROM t WHERE id = 7 OR id = 8", vec![0], vec![]),
        ("SELECT id FROM t WHERE id <> 7", vec![0], vec![]),
        ("SELECT id FROM t WHERE id > 2.5", vec![0], vec![]),
        ("SELECT name FROM t WHERE name = 'n1'", vec![1], vec![]),
        ("SELECT id FROM t WHERE id = NULL", vec![], vec![]),
    ] {
        scans.lock().unwrap().clear();
        cells(&s, sql).await;
        let mut got = scans.lock().unwrap().clone();
        let (mut asked, mut said) = got.pop().unwrap_or_default();
        asked.sort();
        said.sort_by_key(|c| (c.column, c.value));
        assert_eq!((asked, said), (columns, conditions), "{sql}");
        assert!(got.is_empty(), "{sql}");
    }
}

#[tokio::test]
async fn more_tables_than_threads_can_be_joined() {
    let limits = Limits {
        threads: 1,
        ..Limits::default()
    };
    let (_e, s, _) = open(limits, 30_000, 100, |_, b| Ok(b));
    let sql = "SELECT count(*) FROM t a JOIN t b ON a.id = b.id JOIN t c ON b.id = c.id
               JOIN t d ON c.id = d.id
               JOIN (SELECT id FROM t UNION ALL SELECT id FROM t) e ON d.id = e.id";
    assert_eq!(cells(&s, sql).await, [["60000"]]);
}

#[tokio::test]
async fn a_source_that_fails_or_lies_ends_the_query() {
    let changes: [(&str, Change); 5] = [
        ("fails", |i, b| {
            if i < 3 {
                Ok(b)
            } else {
                Err("password is hunter2".into())
            }
        }),
        ("panics", |i, b| {
            assert!(i < 3, "password is hunter2");
            Ok(b)
        }),
        ("gives other columns", |_, b| {
            let name = Field::new("other", DataType::Int64, false);
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![name])),
                vec![b.column(0).clone()],
            )?)
        }),
        ("gives other types", |_, b| {
            let id = Field::new("id", DataType::Utf8, false);
            let text = StringArray::from_iter_values((0..b.num_rows()).map(|i| i.to_string()));
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![id])),
                vec![Arc::new(text)],
            )?)
        }),
        ("gives null where none can be", |_, b| {
            let id = Field::new("id", DataType::Int64, true);
            let nulls = Int64Array::new_null(b.num_rows());
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![id])),
                vec![Arc::new(nulls)],
            )?)
        }),
    ];
    for (what, change) in changes {
        let (e, s, _) = open(Limits::default(), 100, 10, change);
        assert_eq!(
            error(&s, "SELECT sum(id) FROM t").await,
            Error::Storage,
            "{what}"
        );
        until_idle(&e).await;
    }
}

#[tokio::test]
async fn batches_are_small_and_counted() {
    let limits = Limits {
        memory_bytes: 1 << 20,
        ..Limits::default()
    };
    let (_e, s, _) = open(limits.clone(), 40_000, 40_000, |_, b| Ok(b));
    let mut q = s.query("SELECT id FROM t").await.unwrap();
    let mut next = 0;
    while let Some(b) = q.next().await {
        let b = b.unwrap();
        assert!(b.num_rows() <= 8192);
        for id in b.column(0).as_primitive::<Int64Type>().values() {
            assert_eq!(*id, next);
            next += 1;
        }
    }
    assert_eq!(next, 40_000);
    let (_e, s, _) = open(limits, 400_000, 400_000, |_, b| Ok(b));
    assert_eq!(error(&s, "SELECT max(id) FROM t").await, Error::MemoryLimit);
}

#[tokio::test]
async fn a_slow_source_does_not_hold_up_the_time_limit() {
    let limits = Limits {
        time: Some(Duration::from_millis(200)),
        ..Limits::default()
    };
    let (e, s, _) = open(limits, 1000, 10, |_, b| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(b)
    });
    assert_eq!(error(&s, "SELECT max(id) FROM t").await, Error::Timeout);
    until_idle(&e).await;
}

#[tokio::test]
async fn rows_and_views_and_files_together() {
    let f = fixture().await;
    let source = Source {
        rows: 10,
        batch: 4,
        scans: Scans::default(),
        change: |_, b| Ok(b),
    };
    f.engine
        .register_rows("live", schema(), Arc::new(source))
        .unwrap();
    f.engine
        .register_view(
            "v",
            "SELECT o.city, l.name FROM live l JOIN orders o ON o.id = l.id",
        )
        .await
        .unwrap();
    let sql = "SELECT count(*), count(name) FROM v";
    assert_eq!(cells(&f.open(), sql).await, [["9", "6"]]);
    assert!(f.engine.deregister_table("live").is_err());
    let taken = f.engine.register_rows(
        "Orders",
        schema(),
        Arc::new(Source {
            rows: 0,
            batch: 1,
            scans: Scans::default(),
            change: |_, b| Ok(b),
        }),
    );
    assert!(matches!(taken, Err(Error::Setup(_))));
}
