//! Registering tables, running queries, and what is refused.

mod common;

use common::*;
use duxx_analytics::{AllowAll, Engine, Error, Limits};
use futures::StreamExt;
use std::sync::Arc;

#[tokio::test]
async fn a_file_can_be_queried() {
    let f = fixture().await;
    let got = cells(
        &f.open(),
        "SELECT city, count(*) AS n, sum(amount) AS total FROM orders GROUP BY city ORDER BY city",
    )
    .await;
    assert_eq!(
        got,
        [
            ["Delhi", "20", "885.0"],
            ["Goa", "20", "915.0"],
            ["Pune", "20", "945.0"]
        ]
    );
}

#[tokio::test]
async fn a_folder_is_one_table_and_new_files_are_seen() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("my data #1 100%");
    write_orders(&data.join("a.parquet"), 0, 10);
    write_orders(&data.join("deeper/b.parquet"), 10, 30);
    std::fs::write(data.join("notes.txt"), "not a table").unwrap();
    let engine = Engine::new(Limits::default()).unwrap();
    engine
        .register_parquet("Sales.Orders", &data)
        .await
        .unwrap();
    let session = engine.session(Arc::new(AllowAll));
    let count = "SELECT count(*), max(id) FROM sales.orders";
    assert_eq!(cells(&session, count).await, [["30", "29"]]);
    write_orders(&data.join("c.parquet"), 30, 35);
    assert_eq!(cells(&session, count).await, [["35", "34"]]);
}

#[tokio::test]
async fn a_single_file_table_reads_only_that_file() {
    let dir = tempfile::tempdir().unwrap();
    write_orders(&dir.path().join("one [x] %41.pq"), 0, 5);
    write_orders(&dir.path().join("two.pq"), 0, 50);
    let engine = Engine::new(Limits::default()).unwrap();
    engine
        .register_parquet("one", dir.path().join("one [x] %41.pq"))
        .await
        .unwrap();
    let session = engine.session(Arc::new(AllowAll));
    assert_eq!(cells(&session, "SELECT count(*) FROM one").await, [["5"]]);
}

#[tokio::test]
async fn unusable_registrations_are_reported() {
    let f = fixture().await;
    let dir = f.dir.path();
    let register = |name: &'static str, path| {
        let engine = f.engine.clone();
        async move { engine.register_parquet(name, path).await }
    };
    let setup = |r| matches!(r, Err(Error::Setup(_)));
    assert!(setup(register("x", dir.join("missing.parquet")).await));
    std::fs::write(dir.join("bad.parquet"), "not parquet").unwrap();
    assert!(setup(register("x", dir.join("bad.parquet")).await));
    std::fs::create_dir(dir.join("empty")).unwrap();
    assert!(setup(register("x", dir.join("empty")).await));
    // Taken, whatever the case.
    assert!(setup(register("ORDERS", dir.join("orders.parquet")).await));
    assert!(setup(register("a b", dir.join("orders.parquet")).await));
    // None of the failures left anything behind.
    assert_eq!(f.open().tables().len(), 3);
}

#[tokio::test]
async fn names_ignore_case_and_can_be_dropped() {
    let f = fixture().await;
    let s = f.open();
    for name in [
        "orders",
        "ORDERS",
        "\"Orders\"",
        "public.orders",
        "duxx.public.orders",
    ] {
        let sql = format!("SELECT count(*) FROM {name}");
        assert_eq!(cells(&s, &sql).await, [["60"]], "{name}");
    }
    assert!(f.engine.deregister_table("Orders").unwrap());
    assert!(!f.engine.deregister_table("orders").unwrap());
    assert!(matches!(
        error(&s, "SELECT * FROM orders").await,
        Error::Sql(_)
    ));
}

#[tokio::test]
async fn rows_arrive_as_a_stream() {
    let f = fixture().await;
    let mut q = f
        .open()
        .query("SELECT value FROM generate_series(1, 100000)")
        .await
        .unwrap();
    assert_eq!(q.schema().field(0).name(), "value");
    let (mut batches, mut n) = (0, 0);
    while let Some(b) = q.next().await {
        batches += 1;
        n += b.unwrap().num_rows();
    }
    assert_eq!(n, 100_000);
    assert!(batches > 1, "expected several batches, got {batches}");
    assert!(q.next().await.is_none(), "an ended stream stays ended");
    drop(q);
    until_idle(&f.engine).await;
}

#[test]
fn it_works_without_a_tokio_runtime_and_outlives_its_engine() {
    let dir = tempfile::tempdir().unwrap();
    write_orders(&dir.path().join("o.parquet"), 0, 10);
    let query = futures::executor::block_on(async {
        let engine = Engine::new(Limits::default()).unwrap();
        engine.register_parquet("o", dir.path()).await.unwrap();
        let session = engine.session(Arc::new(AllowAll));
        session.query("SELECT * FROM o").await.unwrap()
    });
    let rows = futures::executor::block_on(query.collect()).unwrap();
    assert_eq!(rows.iter().map(|b| b.num_rows()).sum::<usize>(), 10);
}

#[tokio::test]
async fn a_failure_part_way_is_an_error_not_a_short_result() {
    let f = fixture().await;
    let e = error(&f.open(), "SELECT 1 / (id - 30) FROM orders").await;
    assert!(matches!(e, Error::Execution(_)), "{e:?}");
}

#[tokio::test]
async fn a_missing_file_is_reported_without_its_path() {
    let f = fixture().await;
    std::fs::remove_file(f.dir.path().join("orders.parquet")).unwrap();
    let e = error(&f.open(), "SELECT sum(amount) FROM orders WHERE id > 3").await;
    assert_eq!(e, Error::Storage);
    // EXPLAIN can put an error into its rows instead.
    let shown = match f.open().query("EXPLAIN VERBOSE SELECT * FROM orders").await {
        Ok(q) => format!("{:?}", q.collect().await),
        Err(e) => e.to_string(),
    };
    let folder = f.dir.path().file_name().unwrap().to_str().unwrap();
    assert!(!shown.contains(folder), "{shown}");
}

#[tokio::test]
async fn anything_but_reading_is_refused() {
    let f = fixture().await;
    let s = f.open();
    let out = f.dir.path().join("out");
    let file = f.dir.path().join("orders.parquet");
    let (out, file) = (out.display(), file.display());
    let refused = [
        format!("COPY orders TO '{out}.parquet'"),
        format!("COPY (SELECT * FROM orders) TO '{out}.csv' STORED AS CSV"),
        format!("CREATE EXTERNAL TABLE x STORED AS PARQUET LOCATION '{file}'"),
        "CREATE TABLE x AS SELECT * FROM orders".into(),
        "CREATE VIEW x AS SELECT * FROM orders".into(),
        "CREATE SCHEMA x".into(),
        "CREATE DATABASE x".into(),
        "CREATE FUNCTION f(int) RETURNS int RETURN $1 + 1".into(),
        "DROP TABLE orders".into(),
        "DROP VIEW orders".into(),
        "ALTER TABLE orders ADD COLUMN x INT".into(),
        "TRUNCATE TABLE orders".into(),
        "INSERT INTO orders SELECT * FROM orders".into(),
        "DELETE FROM orders".into(),
        "UPDATE orders SET amount = 0".into(),
        "SELECT * INTO x FROM orders".into(),
        "SET datafusion.execution.batch_size = 1".into(),
        "RESET datafusion.execution.batch_size".into(),
        "SHOW ALL".into(),
        "SHOW datafusion.runtime.temp_directory".into(),
        "SHOW CREATE TABLE orders".into(),
        "PREPARE p AS SELECT 1".into(),
        "EXECUTE p".into(),
        "BEGIN".into(),
        "COMMIT".into(),
        "USE other".into(),
        "EXPLAIN INSERT INTO orders SELECT * FROM orders".into(),
        "EXPLAIN ANALYZE DELETE FROM orders".into(),
        format!("EXPLAIN ANALYZE COPY orders TO '{out}.parquet'"),
        "EXPLAIN EXPLAIN CREATE VIEW x AS SELECT 1".into(),
        "SELECT 1; DROP TABLE orders".into(),
        "SELECT 1; SELECT 2".into(),
    ];
    for sql in refused {
        let e = error(&s, &sql).await;
        // A few are not valid SQL to the parser at all, which is as good.
        assert!(
            matches!(e, Error::Refused(_) | Error::Sql(_)),
            "{sql}: {e:?}"
        );
    }
    for sql in [
        "INSERT INTO orders SELECT * FROM orders",
        "SELECT * INTO x FROM orders",
        "SET datafusion.execution.batch_size = 1",
        "EXPLAIN ANALYZE DELETE FROM orders",
        "CREATE VIEW x AS SELECT 1",
    ] {
        let e = error(&s, sql).await;
        assert!(matches!(e, Error::Refused(_)), "{sql}: {e:?}");
    }
    // Nothing was written, and the data is as it was.
    assert_eq!(std::fs::read_dir(f.dir.path()).unwrap().count(), 3);
    assert_eq!(cells(&s, "SELECT count(*) FROM orders").await, [["60"]]);
}

#[tokio::test]
async fn files_cannot_be_named_in_sql() {
    let f = fixture().await;
    let s = f.open();
    let path = f.dir.path().join("orders.parquet");
    let path = path.display().to_string();
    let slashed = path.replace('\\', "/");
    for sql in [
        format!("SELECT * FROM '{path}'"),
        format!("SELECT * FROM \"{slashed}\""),
        format!("SELECT * FROM 'file:///{slashed}'"),
        "SELECT * FROM 'duxx://t1/orders.parquet'".into(),
        format!("SELECT * FROM read_parquet('{slashed}')"),
        format!("SELECT * FROM parquet_metadata('{slashed}')"),
        format!("SELECT * FROM read_csv('{slashed}')"),
        format!("SELECT * FROM search('{slashed}', 'x', 1)"),
    ] {
        let e = error(&s, &sql).await;
        assert!(matches!(e, Error::Sql(_)), "{sql}: {e:?}");
    }
}

#[tokio::test]
async fn oversized_and_deeply_nested_sql_is_survived() {
    let f = fixture().await;
    let s = f.open();
    let long = format!("SELECT '{}'", "x".repeat(300_000));
    assert!(matches!(error(&s, &long).await, Error::Refused(_)));
    let nested = format!("SELECT {}1{}", "(".repeat(5000), ")".repeat(5000));
    assert!(matches!(error(&s, &nested).await, Error::Sql(_)));
    // One level of tree per operator.
    let sum = format!("SELECT {}1", "1+".repeat(5000));
    assert!(matches!(error(&s, &sum).await, Error::Refused(_)));
    // Long but flat is fine.
    let list = format!(
        "SELECT count(*) FROM orders WHERE id IN ({}1)",
        "2,".repeat(20_000)
    );
    assert_eq!(cells(&s, &list).await, [["2"]]);
}

/// A stack overflow would end the test process, so reaching the end is the
/// result. Slow in a debug build: planning time grows with the square of the
/// depth.
#[tokio::test]
async fn the_deepest_sql_accepted_does_not_overflow_the_stack() {
    let deepest = [
        format!("SELECT {}1", "1+".repeat(1998)),
        format!("SELECT id{} FROM orders", "::int::bigint".repeat(499)),
        format!("SELECT id{} FROM orders", " IS NULL".repeat(998)),
        format!("SELECT 1{}", " EXCEPT SELECT 2".repeat(999)),
    ];
    let runs = deepest.map(|sql| async move {
        // An engine each, so that they do not share a time limit.
        let f = fixture_with(Limits {
            time: None,
            threads: 1,
            ..Limits::default()
        })
        .await;
        let session = f.open();
        let result = session.query(&sql).await.unwrap().collect().await;
        assert!(result.is_ok(), "{result:?}");
    });
    futures::future::join_all(runs).await;
}
