//! Named queries, and that they open nothing to anybody.

mod common;

use common::*;
use duxx_analytics::{AllowAll, AllowList, Engine, Error, Limits, Session};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn only(engine: &Engine, tables: &[&str]) -> Session {
    let allowed = tables
        .iter()
        .fold(AllowList::new(), |list, t| list.table(t).unwrap());
    engine.session(Arc::new(allowed)).with_agent_key("alice")
}

#[tokio::test]
async fn a_view_reads_like_a_table() {
    let f = fixture().await;
    let e = &f.engine;
    e.register_view(
        "by_city",
        "WITH o AS (SELECT * FROM orders) SELECT city, count(*) AS n, sum(amount) AS total
         FROM o GROUP BY city",
    )
    .await
    .unwrap();
    e.register_view("Reports.Best", "SELECT * FROM By_City WHERE total > 900")
        .await
        .unwrap();
    let s = f.open();
    let sql = "SELECT b.city, b.n FROM reports.best b JOIN by_city c USING (city) ORDER BY b.total";
    assert_eq!(cells(&s, sql).await, [["Goa", "20"], ["Pune", "20"]]);
    let sql = "SELECT column_name FROM information_schema.columns WHERE table_name = 'best'
               ORDER BY ordinal_position";
    assert_eq!(cells(&s, sql).await, [["city"], ["n"], ["total"]]);
}

/// The time in a view is that of the query, not of the registration.
#[tokio::test]
async fn a_view_is_worked_out_anew_each_time() {
    let f = fixture().await;
    let sql = "SELECT now() AS t, random() AS r";
    f.engine.register_view("v", sql).await.unwrap();
    let first = cells(&f.open(), "SELECT * FROM v").await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let second = cells(&f.open(), "SELECT * FROM v").await;
    assert_ne!(first[0][0], second[0][0]);
    assert_ne!(first[0][1], second[0][1]);
}

#[tokio::test]
async fn a_view_opens_nothing() {
    let f = fixture().await;
    let e = &f.engine;
    e.register_view("v", "SELECT id FROM orders").await.unwrap();
    e.register_view("w", "SELECT id FROM v WHERE id IN (SELECT id FROM orders)")
        .await
        .unwrap();
    for allowed in [&["v", "w"][..], &["w", "orders"], &["v"], &[]] {
        let s = only(e, allowed);
        let hidden = error(&s, "SELECT * FROM w").await.to_string();
        let missing = error(&s, "SELECT * FROM nosuch").await.to_string();
        assert_eq!(hidden.replace(".w'", ".nosuch'"), missing, "{allowed:?}");
        assert!(!s.tables().iter().any(|t| t.name() == "w"), "{allowed:?}");
    }
    let s = only(e, &["v", "w", "orders"]);
    assert_eq!(cells(&s, "SELECT count(*) FROM w").await, [["60"]]);
    assert_eq!(only(e, &["v", "orders"]).tables().len(), 2);
}

#[tokio::test]
async fn what_a_view_cannot_be() {
    let f = fixture().await;
    let e = &f.engine;
    e.register_view("v", "SELECT 1 AS x").await.unwrap();
    for (name, sql) in [
        ("a", "SELECT * FROM nosuch"),
        ("a", "SELECT * FROM a"),
        ("a", "SELECT table_name FROM information_schema.tables"),
        ("a", "SELECT * FROM search('memories', 'blue', 3)"),
        ("a", "SHOW TABLES"),
        ("a", "EXPLAIN SELECT 1"),
        ("a", "DROP TABLE orders"),
        ("a", "SELECT 1 AS x INTO b"),
        ("a", "SELECT 1; SELECT 2"),
        ("a", "SELECT * FROM '/etc/passwd'"),
        ("a b", "SELECT 1"),
        ("v", "SELECT 1"),
        ("orders", "SELECT 1"),
    ] {
        assert!(e.register_view(name, sql).await.is_err(), "{name}: {sql}");
    }
    assert!(matches!(
        e.register_parquet("V", f.dir.path().join("orders.parquet"))
            .await,
        Err(Error::Setup(_))
    ));
}

#[tokio::test]
async fn what_a_view_reads_stays() {
    let f = fixture().await;
    let e = &f.engine;
    e.register_view("v", "SELECT id FROM orders").await.unwrap();
    e.register_view("w", "SELECT id FROM v").await.unwrap();
    for name in ["orders", "v"] {
        assert!(
            matches!(e.deregister_table(name), Err(Error::Setup(_))),
            "{name}"
        );
    }
    for name in ["w", "v", "orders"] {
        assert!(e.deregister_table(name).unwrap(), "{name}");
    }
}

/// Values can pass through a chain of views and grow into one deep expression,
/// and views used twice at each level double the plan.
#[tokio::test]
async fn views_on_views_have_an_end() {
    let engine = Engine::new(Limits::default()).unwrap();
    let step = format!("SELECT x{} AS x FROM v", "+1".repeat(180));
    engine.register_view("v0", "SELECT 1 AS x").await.unwrap();
    let mut last = 0;
    while engine
        .register_view(&format!("v{}", last + 1), &format!("{step}{last}"))
        .await
        .is_ok()
    {
        last += 1;
        assert!(last < 30, "no end to the depth");
    }
    let s = engine.session(Arc::new(AllowAll));
    let got = cells(&s, &format!("SELECT x FROM v{last}")).await;
    assert_eq!(got, [[(1 + 180 * last).to_string()]]);
    let more = format!("SELECT x{} FROM v{last}", "+1".repeat(900));
    assert!(matches!(error(&s, &more).await, Error::Refused(_)));

    engine.register_view("d0", "SELECT 1 AS x").await.unwrap();
    let mut last = 0;
    while engine
        .register_view(
            &format!("d{}", last + 1),
            &format!("SELECT x FROM d{last} UNION ALL SELECT x FROM d{last}"),
        )
        .await
        .is_ok()
    {
        last += 1;
        assert!(last < 20, "no end to the size");
    }
    let count = format!("SELECT sum(x) FROM d{last}");
    assert_eq!(cells(&s, &count).await, [[(1 << last).to_string()]]);
    // Many of a large one, the same without views, and that inside a view.
    let many = vec![format!("SELECT x FROM public.D{last}"); 100].join(" UNION ALL ");
    let mut parts = "WITH \"C0\" AS (SELECT 1 AS x)".to_string();
    for i in 1..60 {
        parts += &format!(
            ", \"C{i}\" AS (WITH n AS (SELECT x FROM \"C{0}\" UNION ALL SELECT x FROM \"C{0}\")
               SELECT x FROM n)",
            i - 1
        );
    }
    let parts = format!("{parts} SELECT sum(x) FROM \"C59\"");
    let explained = format!("EXPLAIN {parts}");
    let start = Instant::now();
    for sql in [&many, &parts, &explained] {
        let e = error(&s, sql).await;
        assert!(matches!(e, Error::Refused(_)), "{e:?}: {sql}");
    }
    assert!(engine.register_view("e", &parts).await.is_err());
    assert!(start.elapsed() < Duration::from_secs(10));
    until_idle(&engine).await;
}

#[tokio::test]
async fn the_memory_limit_holds_inside_views() {
    let engine = Engine::new(Limits {
        memory_bytes: 16 << 20,
        ..Limits::default()
    })
    .unwrap();
    engine
        .register_view(
            "v",
            "SELECT repeat('x', value * 0 + 300000000) AS x FROM generate_series(1, 2)",
        )
        .await
        .unwrap();
    let s = engine.session(Arc::new(AllowAll));
    assert_eq!(
        error(&s, "SELECT max(length(x)) FROM v").await,
        Error::MemoryLimit
    );
}
