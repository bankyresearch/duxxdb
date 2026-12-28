//! What a host needs to put this engine in the place of another: its own
//! default schema, plans as text, and joins larger than the memory.

mod common;

use common::*;
use duxx_analytics::arrow::datatypes::{DataType, Field, Schema};
use duxx_analytics::{
    AllowAll, AllowList, CancelHandle, Condition, Engine, Error, Limits, RowBatches, RowSource,
    RowsError, SearchSource, Session, Spill,
};
use futures::StreamExt;
use std::sync::Arc;

#[tokio::test]
async fn names_without_a_schema_are_in_the_one_of_the_engine() {
    let f = fixture().await;
    let e = Engine::with_schema(Limits::default(), "Main").unwrap();
    let file = f.dir.path().join("orders.parquet");
    e.register_parquet("orders", &file).await.unwrap();
    e.register_parquet("public.other", &file).await.unwrap();
    e.register_view(
        "v",
        "SELECT id FROM orders UNION ALL SELECT id FROM main.orders",
    )
    .await
    .unwrap();
    let source = SearchSource::new(f.store.clone(), |t: &str| Ok(embed(t)));
    e.register_search("memories", source).unwrap();
    assert_eq!(e.name("V").unwrap().to_string(), "main.v");
    assert!(matches!(
        e.register_parquet("main.orders", &file).await,
        Err(Error::Setup(_))
    ));

    let s = e.session(Arc::new(AllowAll)).with_agent_key("alice");
    for from in ["orders", "main.orders", "Main.Orders", "public.other"] {
        let sql = format!("SELECT count(*) FROM {from}");
        assert_eq!(cells(&s, &sql).await, [["60"]], "{from}");
    }
    assert_eq!(cells(&s, "SELECT count(*) FROM v").await, [["120"]]);
    let sql = "SELECT count(*) FROM search('memories', 'blue', 3)";
    assert_eq!(cells(&s, sql).await, [["3"]]);
    assert!(error(&s, "SELECT * FROM other")
        .await
        .to_string()
        .contains("not found"));
    let sql = "SELECT DISTINCT table_schema FROM information_schema.tables ORDER BY 1";
    let schemas = cells(&s, sql).await.concat();
    assert!(schemas.contains(&"main".into()) && schemas.contains(&"public".into()));

    // A list made without the engine's schema must refuse, not allow.
    let list = |name: &str| Arc::new(AllowList::new().table(name).unwrap());
    assert!(e.session(list("orders")).tables().is_empty());
    let named = e.name("orders").unwrap().to_string();
    assert_eq!(e.session(list(&named)).tables().len(), 1);

    assert!(e.deregister_table("v").unwrap());
    for bad in ["", "a.b", "a b", "information_schema"] {
        assert!(
            Engine::with_schema(Limits::default(), bad).is_err(),
            "{bad:?}"
        );
    }
}

/// Rows that must not be asked for.
struct Untouched;

impl RowSource for Untouched {
    fn scan(&self, _: &[usize], _: &[Condition]) -> Result<RowBatches, RowsError> {
        panic!("the query was run")
    }
}

async fn plan(s: &Session, sql: &str) -> Result<String, Error> {
    let batches = s
        .explain(sql, &CancelHandle::new())
        .await?
        .collect()
        .await?;
    assert_eq!(batches[0].schema().field(0).name(), "plan");
    Ok(
        duxx_analytics::arrow::util::pretty::pretty_format_batches(&batches)
            .unwrap()
            .to_string(),
    )
}

#[tokio::test]
async fn a_plan_can_be_read_without_running_the_query() {
    let f = fixture().await;
    let id = Field::new("id", DataType::Int64, false);
    let schema = Arc::new(Schema::new(vec![id]));
    f.engine
        .register_rows("live", schema, Arc::new(Untouched))
        .unwrap();
    let s = f.open();
    let text = plan(
        &s,
        "SELECT o.city FROM live l JOIN orders o USING (id) WHERE l.id > 1 + 1",
    )
    .await
    .unwrap();
    for part in ["TableScan", "live", "orders", "Int64(2)"] {
        assert!(text.contains(part), "{part} in {text}");
    }
    let path = f.dir.path().to_string_lossy().to_string();
    assert!(
        !text.contains(&path) && !text.contains(".parquet"),
        "{text}"
    );

    for sql in [
        "EXPLAIN SELECT 1",
        "SHOW TABLES",
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
    ] {
        assert!(
            matches!(plan(&s, sql).await, Err(Error::Refused(_))),
            "{sql}"
        );
    }
    let hidden = plan(&f.limited(), "SELECT * FROM secret")
        .await
        .unwrap_err();
    assert!(hidden.to_string().contains("not found"));
    // Planning computes constants, but not those that need much memory.
    let text = plan(&s, "SELECT repeat('x', 3000000000)").await.unwrap();
    assert!(text.len() < 1000);
    until_idle(&f.engine).await;
}

const ROWS: i64 = 300_000;

fn small(threads: usize, disk: Option<&std::path::Path>) -> Session {
    let engine = Engine::new(Limits {
        memory_bytes: 24 << 20,
        threads,
        time: Some(std::time::Duration::from_secs(120)),
        spill: disk.map(|d| Spill {
            directory: d.to_path_buf(),
            max_bytes: 1 << 30,
        }),
        ..Limits::default()
    })
    .unwrap();
    engine.session(Arc::new(AllowAll))
}

/// Both sides are larger than the memory.
fn wide_join(select: &str) -> String {
    let side = format!(
        "(SELECT value AS v, 'some text that is long enough to need room ' || value AS s
          FROM generate_series(1, {ROWS}))"
    );
    format!("SELECT {select} FROM {side} a JOIN {side} b ON a.v = b.v")
}

#[tokio::test]
async fn a_join_too_large_for_the_memory_uses_the_disk() {
    let sql = wide_join("count(*), sum(a.v), min(a.s || b.s) IS NOT NULL, count(DISTINCT b.v % 7)");
    let without = small(2, None);
    assert_eq!(error(&without, &sql).await, Error::MemoryLimit);
    for threads in [1, 2, 4] {
        let dir = tempfile::tempdir().unwrap();
        let s = small(threads, Some(dir.path()));
        let total = ROWS * (ROWS + 1) / 2;
        let expected = [[
            ROWS.to_string(),
            total.to_string(),
            "true".into(),
            "7".into(),
        ]];
        assert_eq!(cells(&s, &sql).await, expected, "{threads} threads");
    }
}

/// Rows that were handed out cannot be taken back, so such a query is not
/// begun again.
#[tokio::test]
async fn no_row_comes_twice() {
    let dir = tempfile::tempdir().unwrap();
    let s = small(1, Some(dir.path()));
    let sql = format!(
        "SELECT value AS v, '' AS s FROM generate_series(1, 100000) UNION ALL {}",
        wide_join("a.v + 1000000, a.s || b.s")
    );
    let mut q = s.query(&sql).await.unwrap();
    let mut seen = std::collections::HashSet::new();
    let mut end = Ok(());
    while let Some(batch) = q.next().await {
        match batch {
            Ok(b) => {
                use duxx_analytics::arrow::{array::AsArray, datatypes::Int64Type};
                for v in b.column(0).as_primitive::<Int64Type>().values() {
                    assert!(seen.insert(*v), "{v} came twice");
                }
            }
            Err(e) => end = Err(e),
        }
    }
    match end {
        Ok(()) => assert_eq!(seen.len() as i64, 100_000 + ROWS),
        Err(e) => assert_eq!(e, Error::MemoryLimit),
    }
}
