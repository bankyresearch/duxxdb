//! The access policy, and attempts to get round it.

mod common;

use common::*;
use duxx_analytics::{AccessPolicy, DenyAll, Error, PolicyError, Resource};
use std::sync::Arc;

/// The error for `real` and for a name that was never registered must be the
/// same apart from the name itself.
async fn looks_missing(s: &duxx_analytics::Session, template: &str, real: &str, fake: &str) {
    let real_error = error(s, &template.replace("{}", real)).await;
    let fake_error = error(s, &template.replace("{}", fake)).await;
    assert!(
        matches!(real_error, Error::Sql(_)),
        "{template}: {real_error:?}"
    );
    assert_eq!(
        real_error.to_string().replace(real, fake),
        fake_error.to_string(),
        "{template}"
    );
}

#[tokio::test]
async fn denied_tables_look_like_missing_ones_everywhere() {
    let f = fixture().await;
    let s = f.limited();
    assert_eq!(cells(&s, "SELECT count(*) FROM orders").await, [["60"]]);
    for template in [
        "SELECT * FROM {}",
        "SELECT * FROM public.{}",
        "SELECT * FROM duxx.public.{}",
        "SELECT * FROM \"{}\"",
        "SELECT {}.id FROM {}",
        "EXPLAIN SELECT * FROM {}",
        "EXPLAIN VERBOSE SELECT * FROM {}",
        "EXPLAIN ANALYZE SELECT * FROM {}",
        "EXPLAIN FORMAT TREE SELECT * FROM {}",
        "DESCRIBE {}",
        "SHOW COLUMNS FROM {}",
        "WITH x AS (SELECT * FROM {}) SELECT * FROM x",
        "SELECT * FROM orders WHERE id IN (SELECT id FROM {})",
        "SELECT (SELECT max(id) FROM {}) FROM orders",
        "SELECT * FROM orders WHERE EXISTS (SELECT 1 FROM {} x WHERE x.id = orders.id)",
        "SELECT * FROM orders o JOIN {} x ON o.id = x.id",
        "SELECT * FROM orders, LATERAL (SELECT * FROM {} x WHERE x.id = orders.id) y",
        "SELECT id FROM orders UNION ALL SELECT id FROM {}",
        "SELECT id FROM orders EXCEPT SELECT id FROM {}",
        "WITH RECURSIVE r AS (SELECT 1 AS id UNION ALL SELECT r.id + 1 FROM r JOIN {} x ON x.id = r.id) SELECT * FROM r",
    ] {
        // It works for someone who may, so it is the policy that stops it.
        rows(&f.open(), &template.replace("{}", "secret")).await;
        looks_missing(&s, template, "secret", "absent").await;
    }
    looks_missing(&s, "SELECT * FROM {}.pay", "private", "nowhere").await;
    looks_missing(&s, "SELECT * FROM {}.other", "private", "nowhere").await;
}

#[tokio::test]
async fn a_cte_named_like_a_denied_table_does_not_open_it() {
    let f = fixture().await;
    let s = f.limited();
    // The inner reference is to the real table, not to the CTE itself.
    let e = error(
        &s,
        "WITH secret AS (SELECT * FROM secret) SELECT * FROM secret",
    )
    .await;
    assert!(matches!(e, Error::Sql(_)), "{e:?}");
    let e = error(
        &s,
        "WITH secret AS (SELECT 1 AS id) SELECT * FROM public.secret",
    )
    .await;
    assert!(matches!(e, Error::Sql(_)), "{e:?}");
}

#[tokio::test]
async fn listings_show_only_what_is_allowed() {
    let f = fixture().await;
    let s = f.limited();
    for sql in [
        "SHOW TABLES",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM information_schema.columns",
        "SELECT * FROM information_schema.schemata",
        "SELECT * FROM INFORMATION_SCHEMA.TABLES",
        "EXPLAIN VERBOSE SELECT * FROM information_schema.tables",
        "EXPLAIN ANALYZE VERBOSE SELECT * FROM orders",
        "EXPLAIN VERBOSE SELECT * FROM search('memories', 'x', 3)",
        "EXPLAIN ANALYZE VERBOSE SELECT * FROM search('memories', 'x', 3)",
    ] {
        let shown = text(&s, sql).await;
        for hidden in ["secret", "private", "pay", "hidden", "alice"] {
            assert!(!shown.contains(hidden), "{sql} shows {hidden}:\n{shown}");
        }
        // No host paths either.
        let folder = f.dir.path().file_name().unwrap().to_str().unwrap();
        assert!(!shown.contains(folder), "{sql} shows a path:\n{shown}");
    }
    let tables = "SELECT table_schema, table_name FROM information_schema.tables";
    assert_eq!(cells(&s, tables).await, [["public", "orders"]]);
    assert_eq!(cells(&f.open(), tables).await.len(), 3);
    let schemas = "SELECT schema_name FROM information_schema.schemata";
    assert_eq!(cells(&s, schemas).await, [["public"]]);

    for table in ["df_settings", "views", "routines", "parameters", "nothing"] {
        let e = error(&s, &format!("SELECT * FROM information_schema.{table}")).await;
        assert!(matches!(e, Error::Sql(_)), "{table}: {e:?}");
    }
    let names = |v: Vec<duxx_analytics::Name>| v.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    assert_eq!(names(s.tables()), ["public.orders"]);
    assert_eq!(names(s.search_sources()), ["public.memories"]);
}

#[tokio::test]
async fn denied_search_sources_look_missing() {
    let f = fixture().await;
    let s = f.limited();
    looks_missing(&s, "SELECT * FROM search('{}', 'x', 3)", "hidden", "absent").await;
    looks_missing(
        &s,
        "EXPLAIN SELECT * FROM search('{}', 'x', 3)",
        "hidden",
        "absent",
    )
    .await;
    // Permission for a table is not permission for a search source, or back.
    looks_missing(&s, "SELECT * FROM search('{}', 'x', 3)", "orders", "absent").await;
    looks_missing(&s, "SELECT * FROM {}", "memories", "absent").await;
}

#[tokio::test]
async fn sql_cannot_leave_its_agent_key() {
    let f = fixture().await;
    let s = f.limited();
    for sql in [
        "SELECT key FROM search('memories', 'bob', 60)",
        "SELECT key FROM search('memories', 'bob wallet', 60) WHERE key = 'bob' OR true",
        "SELECT key FROM search('memories', 'key:bob', 60)",
        "SELECT key FROM search('memories', '* OR bob', 60)",
        "SELECT key FROM search('MEMORIES', 'alice'' OR key=''bob', 60)",
    ] {
        let got = cells(&s, sql).await;
        assert_eq!(got.len(), 30, "{sql}");
        assert!(got.iter().all(|r| r[0] == "alice"), "{sql}");
    }
    let none = "SELECT * FROM search('memories', 'bob', 60) WHERE key = 'bob'";
    assert!(cells(&s, none).await.is_empty());
}

#[tokio::test]
async fn without_an_agent_key_nothing_can_be_searched() {
    let f = fixture().await;
    let s = f.engine.session(Arc::new(duxx_analytics::AllowAll));
    let e = error(&s, "SELECT * FROM search('memories', 'x', 3)").await;
    assert!(e.to_string().contains("agent key"), "{e}");
}

struct Failing;
impl AccessPolicy for Failing {
    fn allows(&self, _: Resource<'_>) -> Result<bool, PolicyError> {
        Err("permission service is down".into())
    }
}

struct Panicking;
impl AccessPolicy for Panicking {
    fn allows(&self, _: Resource<'_>) -> Result<bool, PolicyError> {
        panic!("bug in the policy")
    }
}

#[tokio::test]
async fn a_policy_that_denies_or_breaks_lets_nothing_through() {
    let f = fixture().await;
    let policies: [Arc<dyn AccessPolicy>; 3] =
        [Arc::new(DenyAll), Arc::new(Failing), Arc::new(Panicking)];
    for policy in policies {
        let s = f.engine.session(policy).with_agent_key("alice");
        for sql in [
            "SELECT * FROM orders",
            "SELECT * FROM search('memories', 'x', 3)",
        ] {
            let e = error(&s, sql).await;
            assert!(matches!(e, Error::Sql(_) | Error::Internal), "{sql}: {e:?}");
            assert!(!e.to_string().contains("permission service"), "{e}");
        }
    }
    let denied = f.engine.session(Arc::new(DenyAll));
    assert!(cells(&denied, "SHOW TABLES").await.is_empty());
    // One broken session does not hurt the next.
    assert_eq!(cells(&f.open(), "SELECT 1").await, [["1"]]);
}

#[tokio::test]
async fn sessions_on_one_engine_stay_apart() {
    let f = fixture().await;
    let (open, limited) = (f.open(), f.limited());
    let sql = "SELECT count(*) FROM secret";
    for _ in 0..3 {
        assert_eq!(cells(&open, sql).await, [["60"]]);
        assert!(matches!(error(&limited, sql).await, Error::Sql(_)));
    }
}
