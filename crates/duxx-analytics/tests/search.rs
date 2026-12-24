//! `search()` against what the store returns directly.

mod common;

use common::*;
use duxx_analytics::arrow::array::AsArray;
use duxx_analytics::arrow::datatypes::{Float32Type, Int64Type, UInt64Type};
use duxx_analytics::{AllowAll, Engine, Error, Limits, SearchSource};
use std::sync::Arc;

/// `(id, score)` in rank order, as SQL returns them.
async fn sql_hits(s: &duxx_analytics::Session, call: &str) -> Vec<(u64, f32)> {
    let sql = format!("SELECT rank, id, score FROM {call} ORDER BY rank");
    let mut out = Vec::new();
    for b in rows(s, &sql).await {
        let rank = b.column(0).as_primitive::<Int64Type>();
        let id = b.column(1).as_primitive::<UInt64Type>();
        let score = b.column(2).as_primitive::<Float32Type>();
        for i in 0..b.num_rows() {
            assert_eq!(rank.value(i) as usize, out.len() + 1);
            out.push((id.value(i), score.value(i)));
        }
    }
    out
}

#[tokio::test]
async fn ids_scores_and_order_match_the_store_exactly() {
    let f = fixture().await;
    let queries = [
        "refund",
        "late refund",
        "wallet blue",
        "nothing matches",
        "",
        "a: (b",
    ];
    for key in ["alice", "bob", "nobody"] {
        let s = f.engine.session(Arc::new(AllowAll)).with_agent_key(key);
        for q in queries {
            for k in [1, 3, 10, 50] {
                let direct: Vec<(u64, f32)> = f
                    .store
                    .recall(key, q, &embed(q), k)
                    .unwrap()
                    .iter()
                    .map(|h| (h.memory.id, h.score))
                    .collect();
                let call = format!("search('memories', '{q}', {k})");
                assert_eq!(sql_hits(&s, &call).await, direct, "{key} {call}");
            }
        }
    }
}

#[tokio::test]
async fn a_vector_can_be_given_in_sql() {
    let f = fixture().await;
    let s = f.open();
    // Whole numbers survive the trip through SQL text exactly.
    let v = [3.0f32, -1.0, 0.0, 2.0, 5.0, -4.0, 1.0, 1.0];
    let direct: Vec<(u64, f32)> = f
        .store
        .recall("alice", "wallet", &v, 7)
        .unwrap()
        .iter()
        .map(|h| (h.memory.id, h.score))
        .collect();
    for list in [
        "[3, -1, 0, 2, 5, -4, 1, 1]",
        "[3.0, -1.0, 0.0, 2.0, 5.0, -4.0, 1.0, 1.0]",
    ] {
        let call = format!("search('memories', 'wallet', 7, {list})");
        assert_eq!(sql_hits(&s, &call).await, direct);
    }
}

#[tokio::test]
async fn text_and_metadata_come_through() {
    let f = fixture().await;
    let before = f.store.all_memories();
    let got = cells(
        &f.open(),
        "SELECT id, text, key, kind, array_to_string(tags, '+'), provenance, importance,
                access_count, last_recalled_at IS NULL, created_at > now() - INTERVAL '1 hour'
         FROM search('memories', 'refund', 30)",
    )
    .await;
    assert_eq!(got.len(), 30);
    for row in got {
        let m = before.iter().find(|m| m.id.to_string() == row[0]).unwrap();
        let expected = [
            m.id.to_string(),
            m.text.clone(),
            "alice".into(),
            m.kind.clone().unwrap_or_default(),
            m.tags.join("+"),
            m.provenance.clone().unwrap_or_default(),
            format!("{:.1}", m.importance),
            "0".into(),
            "true".into(),
            "true".into(),
        ];
        assert_eq!(row, expected);
    }
}

#[tokio::test]
async fn searching_from_sql_changes_nothing_in_the_store() {
    let f = fixture().await;
    rows(&f.open(), "SELECT * FROM search('memories', 'refund', 10)").await;
    assert!(f.store.all_memories().iter().all(|m| m.access_count == 0));
}

#[tokio::test]
async fn search_joins_and_filters_like_a_table() {
    let f = fixture().await;
    let s = f.open();
    let direct = f
        .store
        .recall("alice", "refund", &embed("refund"), 20)
        .unwrap();
    let expected: Vec<Vec<String>> = direct
        .iter()
        .filter(|h| h.memory.kind.is_some())
        .map(|h| {
            let id = h.memory.id;
            vec![
                id.to_string(),
                ["Pune", "Delhi", "Goa"][id as usize % 3].into(),
                h.memory.text.clone(),
            ]
        })
        .collect();
    assert!(!expected.is_empty());
    let got = cells(
        &s,
        "SELECT o.id, o.city, m.text
         FROM search('memories', 'refund', 20) AS m
         JOIN orders o ON o.memory_id = m.id
         WHERE m.kind = 'episodic'
         ORDER BY m.rank",
    )
    .await;
    assert_eq!(got, expected);

    let sum = "SELECT o.city, count(*), max(m.score) FROM search('memories', 'refund', 20) m
               JOIN orders o ON o.memory_id = m.id GROUP BY o.city ORDER BY 1";
    assert!(!cells(&s, sum).await.is_empty());
    // In a subquery, and with no column read at all.
    let n = "SELECT count(*) FROM orders WHERE memory_id IN (SELECT id FROM search('memories', 'refund', 20))";
    assert_eq!(cells(&s, n).await, [["20"]]);
    let n = "SELECT count(*) FROM search('memories', 'refund', 20)";
    assert_eq!(cells(&s, n).await, [["20"]]);
}

#[tokio::test]
async fn bad_arguments_are_explained() {
    let f = fixture().await;
    let s = f.open();
    for args in [
        "",
        "'memories'",
        "'memories', 'x'",
        "'memories', 'x', 0",
        "'memories', 'x', -1",
        "'memories', 'x', 1001",
        "'memories', 'x', 18446744073709551615",
        "'memories', 'x', 99999999999999999999",
        "'memories', 'x', 1.5",
        "'memories', 'x', '5'",
        "'memories', 'x', NULL",
        "'memories', NULL, 5",
        "'memories', 5, 5",
        "NULL, 'x', 5",
        "'memories', random(), 5",
        "'memories', 'x', 5, [1, 2]",
        "'memories', 'x', 5, []",
        "'memories', 'x', 5, 'abc'",
        "'memories', 'x', 5, NULL",
        "'memories', 'x', 5, [1, 2, 3, 4, 5, 6, 7, NULL]",
        "'memories', 'x', 5, [1, 2, 3, 4, 5, 6, 7, 1e300]",
        "'memories', 'x', 5, [1, 2, 3, 4, 5, 6, 7, 8], 9",
    ] {
        let sql = format!("SELECT * FROM search({args})");
        let e = error(&s, &sql).await;
        assert!(matches!(e, Error::Sql(_)), "{sql}: {e:?}");
    }
}

#[tokio::test]
async fn embedding_problems_fail_the_query_without_details() {
    let engine = Engine::new(Limits::default()).unwrap();
    let broken = SearchSource::new(store(), |_: &str| Err("key sk-123 rejected".into()));
    let short = SearchSource::new(store(), |_: &str| Ok(vec![1.0]));
    let nan = SearchSource::new(store(), |_: &str| Ok(vec![f32::NAN; DIM]));
    let panics = SearchSource::new(store(), |_: &str| panic!("bug in the embedder"));
    let s = engine.session(Arc::new(AllowAll)).with_agent_key("alice");
    for (name, source) in [("broken", broken), ("short", short), ("nan", nan)] {
        engine.register_search(name, source).unwrap();
        let e = error(&s, &format!("SELECT * FROM search('{name}', 'x', 5)")).await;
        assert_eq!(e, Error::Search, "{name}");
    }
    engine.register_search("panics", panics).unwrap();
    let e = error(&s, "SELECT * FROM search('panics', 'x', 5)").await;
    assert_eq!(e, Error::Search);
    // The engine is still usable.
    assert_eq!(cells(&s, "SELECT 1").await, [["1"]]);
}

#[tokio::test]
async fn text_is_embedded_only_when_a_search_really_needs_it() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let engine = Engine::new(Limits::default()).unwrap();
    let source = SearchSource::new(store(), move |t: &str| {
        seen.fetch_add(1, Ordering::SeqCst);
        Ok(embed(t))
    });
    engine.register_search("m", source).unwrap();
    let s = engine.session(Arc::new(AllowAll)).with_agent_key("alice");
    rows(&s, "EXPLAIN SELECT * FROM search('m', 'x', 5)").await;
    rows(&s, "SELECT * FROM search('m', 'x', 5, [1,2,3,4,5,6,7,8])").await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    rows(&s, "SELECT * FROM search('m', 'x', 5)").await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
