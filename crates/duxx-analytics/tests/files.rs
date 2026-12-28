//! Tables made of an exact list of files, as one version of a Delta Lake or
//! Iceberg table is.

mod common;

use common::*;
use duxx_analytics::arrow::array::{Float64Array, Int64Array};
use duxx_analytics::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use duxx_analytics::{AllowAll, AllowList, Engine, Error, Limits, Session};
use std::path::Path;
use std::sync::Arc;

fn orders() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("city", DataType::Utf8, true),
        Field::new("amount", DataType::Float64, true),
        // No file has this one.
        Field::new("note", DataType::Utf8, true),
    ]))
}

async fn open(root: &Path, files: &[&str]) -> (Engine, Session) {
    let engine = Engine::new(Limits::default()).unwrap();
    engine
        .register_parquet_files("o", root, files, orders())
        .await
        .unwrap();
    let session = engine.session(Arc::new(AllowAll));
    (engine, session)
}

#[tokio::test]
async fn only_the_named_files_are_read() {
    let dir = tempfile::tempdir().unwrap();
    write_orders(&dir.path().join("a [1] 100% #é.parquet"), 0, 10);
    write_orders(&dir.path().join("deeper/b.data"), 10, 30);
    write_orders(&dir.path().join("old.parquet"), 500, 900);
    let (_engine, s) = open(dir.path(), &["a [1] 100% #é.parquet", "deeper/b.data"]).await;
    let sql = "SELECT count(*), min(id), max(id), count(city), count(note) FROM o";
    let want = [["30", "0", "29", "30", "0"]];
    assert_eq!(cells(&s, sql).await, want);
    // A file that comes later is not part of this version.
    write_orders(&dir.path().join("deeper/c.data"), 900, 950);
    assert_eq!(cells(&s, sql).await, want);
    assert_eq!(
        cells(&s, "SELECT id FROM o WHERE city = 'Goa' AND id > 25").await,
        [["26"], ["29"]]
    );
}

#[tokio::test]
async fn columns_are_the_given_ones_in_the_given_order() {
    let dir = tempfile::tempdir().unwrap();
    write_orders(&dir.path().join("a.parquet"), 0, 1);
    let (_engine, s) = open(dir.path(), &["a.parquet"]).await;
    let query = s.query("SELECT * FROM o").await.unwrap();
    let schema = query.schema();
    let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, ["id", "city", "amount", "note"]);
    assert!(matches!(
        error(&s, "SELECT memory_id FROM o").await,
        Error::Sql(_)
    ));
}

#[tokio::test]
async fn no_files_is_a_table_without_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (_engine, s) = open(dir.path(), &[]).await;
    assert_eq!(
        cells(&s, "SELECT count(*), max(id) FROM o").await,
        [["0", ""]]
    );
}

#[tokio::test]
async fn a_missing_file_fails_and_is_not_left_out() {
    let dir = tempfile::tempdir().unwrap();
    write_orders(&dir.path().join("a.parquet"), 0, 10);
    let (_engine, s) = open(dir.path(), &["a.parquet", "gone.parquet"]).await;
    for sql in ["SELECT count(*) FROM o", "SELECT * FROM o LIMIT 1"] {
        assert_eq!(error(&s, sql).await, Error::Storage, "{sql}");
    }
}

#[tokio::test]
async fn names_that_lead_elsewhere_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("table");
    write_orders(&root.join("a.parquet"), 0, 10);
    write_orders(&dir.path().join("secret.parquet"), 0, 10);
    let engine = Engine::new(Limits::default()).unwrap();
    let mut bad: Vec<Vec<&str>> = vec![
        vec![""],
        vec!["."],
        vec!["../secret.parquet"],
        vec!["x/../../secret.parquet"],
        vec!["/secret.parquet"],
        vec!["a//b"],
        vec!["a\0b"],
        vec!["a.parquet", "a.parquet"],
    ];
    if cfg!(windows) {
        bad.push(vec!["..\\secret.parquet"]);
        bad.push(vec!["C:/secret.parquet"]);
    }
    for files in bad {
        let got = engine
            .register_parquet_files("o", &root, &files, orders())
            .await;
        assert!(matches!(got, Err(Error::Setup(_))), "{files:?}: {got:?}");
    }
    // Written as in an address, it is a plain name that no file has.
    engine
        .register_parquet_files("o", &root, &["%2e%2e%2fsecret.parquet"], orders())
        .await
        .unwrap();
    let all = engine.session(Arc::new(AllowAll));
    assert_eq!(error(&all, "SELECT * FROM o").await, Error::Storage);
    let none = engine.session(Arc::new(AllowList::new()));
    assert!(matches!(
        error(&none, "SELECT * FROM o").await,
        Error::Sql(_)
    ));
}

fn write_amounts(path: &Path, ids: Vec<i64>, amounts: Vec<f64>) {
    write(
        path,
        vec![
            ("id", Arc::new(Int64Array::from(ids)) as _),
            ("amount", Arc::new(Float64Array::from(amounts)) as _),
        ],
    );
}

/// The lowest and highest values that a file keeps leave out "not a number".
/// It counts as higher than any other number.
#[tokio::test]
async fn not_a_number_is_never_lost() {
    let dir = tempfile::tempdir().unwrap();
    let nan = f64::NAN;
    write_amounts(
        &dir.path().join("a.parquet"),
        vec![1, 2, 3],
        vec![1.5, nan, 1.5],
    );
    write_amounts(&dir.path().join("b.parquet"), vec![4, 5], vec![7.0, 8.0]);
    let (engine, s) = open(dir.path(), &["b.parquet", "a.parquet"]).await;
    engine.register_parquet("p", dir.path()).await.unwrap();
    for (sql, want) in [
        (
            "SELECT amount FROM t WHERE id < 4 ORDER BY id",
            "1.5 NaN 1.5",
        ),
        ("SELECT id FROM t WHERE amount = 'NaN'::double", "2"),
        ("SELECT id FROM t WHERE amount IN ('NaN'::double, 9)", "2"),
        ("SELECT id FROM t WHERE amount > 8", "2"),
        (
            "SELECT id FROM t WHERE amount * 1 > 8 OR id = 5 ORDER BY id",
            "2 5",
        ),
        ("SELECT id FROM t WHERE amount::float > 8", "2"),
        ("SELECT id FROM t WHERE NOT amount <= 8", "2"),
        ("SELECT id FROM t WHERE amount <> 1.5 AND id < 4", "2"),
        ("SELECT id FROM t ORDER BY amount DESC LIMIT 1", "2"),
        ("SELECT max(amount) FROM t", "NaN"),
        ("SELECT max(amount) FROM t WHERE id < 4", "NaN"),
        ("SELECT min(amount) FROM t", "1.5"),
        (
            "SELECT t.id FROM t JOIN (VALUES ('NaN'::double)) AS v(x) ON t.amount = v.x",
            "2",
        ),
    ] {
        for table in ["o", "p"] {
            let sql = sql.replace("FROM t", &format!("FROM {table} AS t"));
            let got = cells(&s, &sql).await.concat().join(" ");
            assert_eq!(got, want, "{sql}");
        }
    }
}
