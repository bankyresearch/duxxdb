//! The memory limit, checked against what the process really allocates.
//!
//! This file has one test on purpose: anything else running at the same time
//! would be measured with it.

mod common;

use common::*;
use duxx_analytics::{Error, Limits};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Measured;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Measured {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), SeqCst) + layout.size();
        PEAK.fetch_max(now, SeqCst);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), SeqCst);
        System.dealloc(p, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Measured = Measured;

const LIMIT: usize = 16 << 20;
/// On top of the limit: plans, the 64 KiB buffers of the result, and results
/// too small to count.
const SPARE: usize = 16 << 20;

/// Each needs from 60 MB to several GB if it is allowed to run.
fn greedy() -> Vec<(&'static str, String)> {
    let wide = "x".repeat(40_000);
    let rows = "generate_series(1, 8192)";
    let q = |name, sql: &str| (name, sql.replace("$wide", &wide).replace("$rows", rows));
    vec![
        q("repeat", "SELECT length(repeat('x', 300000000))"),
        q("repeat, returned", "SELECT repeat('x', 300000000)"),
        q("repeat per row", "SELECT max(length(repeat('x', value * 0 + 5000000))) FROM $rows"),
        q("lpad", "SELECT length(lpad('x', 300000000, 'y'))"),
        q("rpad", "SELECT length(rpad('x', 300000000))"),
        q("replace", "SELECT length(replace(repeat('a', 20000), 'a', repeat('b', 15000)))"),
        q("replace nothing", "SELECT length(replace(repeat('a', 20000), '', repeat('b', 15000)))"),
        q("regexp_replace", "SELECT length(regexp_replace(repeat('a', 20000), 'a', repeat('b', 15000), 'g'))"),
        q("regexp_replace groups", "SELECT length(regexp_replace(repeat('a', 200000), '.*', repeat('$0', 2000)))"),
        q("range", "SELECT cardinality(range(1, 40000000))"),
        q("range down", "SELECT cardinality(range(40000000, 1, -1))"),
        q("range of times", "SELECT cardinality(range(TIMESTAMP '2020-01-01', TIMESTAMP '2030-01-01', INTERVAL '1 second'))"),
        q("range in a table function", "SELECT count(*) FROM generate_series(1, cardinality(range(1, 40000000)))"),
        q("array_repeat", "SELECT cardinality(array_repeat(1, 40000000))"),
        q("array_resize", "SELECT cardinality(array_resize([1], 40000000, 1))"),
        q("array_to_string", "SELECT length(array_to_string(range(1, 20000), repeat('b', 15000)))"),
        q("array_replace_all", "SELECT cardinality(array_replace_all(array_repeat('a', 20000), 'a', repeat('b', 15000)))"),
        q("string_to_array", "SELECT cardinality(string_to_array(repeat('a,', 4000000), ','))"),
        q("concat_ws", "SELECT length(concat_ws(repeat('x', 8000000), 'a', 'b', 'c', 'd', 'e', 'f'))"),
        q("|| again and again", "WITH a AS (SELECT repeat('x', 1000000) s), b AS (SELECT s||s||s||s||s||s||s s FROM a),
           c AS (SELECT s||s||s||s||s||s||s s FROM b) SELECT length(s||s||s||s||s||s) FROM c"),
        q("concat again and again", "WITH a AS (SELECT repeat('x', 1000000) s), b AS (SELECT concat(s,s,s,s,s,s,s) s FROM a)
           SELECT length(concat(s,s,s,s,s,s,s)) FROM b"),
        q("many at once", "SELECT repeat('a', 4000000), repeat('b', 4000000), repeat('c', 4000000),
           repeat('d', 4000000), repeat('e', 4000000), repeat('f', 4000000)"),
        q("wide literal", "SELECT max(length(s)) FROM (SELECT '$wide' AS s, value FROM $rows) WHERE value > random()"),
        q("wide literal in CASE", "SELECT max(length(CASE WHEN value % 2 = 0 THEN '$wide' ELSE 'y' END)) FROM $rows"),
        q("wide separator", "SELECT length(string_agg(value::varchar, '$wide')) FROM $rows"),
        q("wide constant", "SELECT max(length(s)) FROM (SELECT repeat('x', 40000) AS s, value FROM $rows) WHERE value > random()"),
        q("cross join", "SELECT max(length(a.s) + b.value) FROM
           (SELECT repeat('x', 40000 + max(value)) s FROM generate_series(1, 2)) a CROSS JOIN $rows b"),
        q("hash join", "SELECT a.s FROM (SELECT repeat('x', 40000 + value) s, value v FROM generate_series(1, 2)) a
           JOIN $rows b ON a.v = b.value % 3"),
        q("window", "SELECT max(length(s)) FROM (SELECT first_value(w) OVER (ORDER BY n) s FROM
           (SELECT value AS n, repeat('x', CASE WHEN value = 1 THEN 40000 ELSE 1 END) w FROM $rows) t) u"),
        q("scalar subquery", "SELECT s, value FROM (SELECT (SELECT max(repeat('x', 40000 + value)) FROM generate_series(1, 2)) s,
           value FROM $rows)"),
        q("unnest", "SELECT s, unnest(range(1, 10000)) FROM (SELECT repeat('x', 40000 + max(value)) s FROM generate_series(1, 2))"),
        q("fixed size type", "SELECT arrow_cast(NULL, 'FixedSizeBinary(300000000)')"),
        q("fixed size type, tried", "SELECT arrow_try_cast(NULL, 'FixedSizeBinary(300000000)')"),
        q("fixed size array", "SELECT CAST(NULL AS INT[300000000])"),
    ]
}

/// Ordinary work, some of it on values that are large but fit.
fn modest() -> Vec<(&'static str, &'static str, &'static str)> {
    vec![
        ("one large value", "SELECT length(repeat('x', 2000000))", "2000000"),
        ("small values, many rows", "SELECT sum(length(repeat('x', value % 50))) FROM generate_series(1, 200000)", "4900000"),
        ("large batches in parts", "SELECT sum(length(repeat('x', 500 + value % 2))) FROM generate_series(1, 20000)", "10010000"),
        ("|| in parts", "SELECT sum(length(repeat('x', 200 + value % 2) || 'yz')) FROM generate_series(1, 20000)", "4050000"),
        ("replace in parts", "SELECT sum(length(replace(repeat('ab', 500 + value % 1), 'b', 'cd'))) FROM generate_series(1, 20000)", "30000000"),
        ("nulls", "SELECT count(repeat(CASE WHEN value % 2 = 0 THEN 'x' END, 600)) FROM generate_series(1, 20000)", "10000"),
        ("join", "SELECT count(*) FROM orders a JOIN orders b ON a.id = b.id WHERE a.city || b.city LIKE 'Goa%'", "20"),
        ("unnest", "SELECT count(*) FROM (SELECT unnest(range(0, 50)), value FROM generate_series(1, 10000))", "500000"),
        ("dates", "SELECT cardinality(range(DATE '2020-01-01', DATE '2021-01-01', INTERVAL '1 month'))", "12"),
    ]
}

#[tokio::test]
async fn the_limit_holds_for_the_whole_process() {
    let f = fixture_with(Limits {
        threads: 2,
        memory_bytes: LIMIT,
        ..Limits::default()
    })
    .await;
    let mut wrong = Vec::new();
    for (name, sql, expected) in modest() {
        let got = match f.open().query(sql).await {
            Ok(q) => q.collect().await.map(|_| ()),
            Err(e) => Err(e),
        };
        match got {
            Ok(()) => {
                let got = cells(&f.open(), sql).await;
                if got != [[expected]] {
                    wrong.push(format!("{name}: {got:?}, not {expected}"));
                }
            }
            Err(e) => wrong.push(format!("{name}: {e:?}")),
        }
    }
    for (name, sql) in greedy() {
        until_idle(&f.engine).await;
        let before = NOW.load(SeqCst);
        PEAK.store(before, SeqCst);
        let result = match f.open().query(&sql).await {
            Ok(q) => q.collect().await.map(|_| ()),
            Err(e) => Err(e),
        };
        let used = PEAK.load(SeqCst) - before;
        println!("{name:28} {:5} KiB  {result:?}", used >> 10);
        if used > LIMIT + SPARE {
            wrong.push(format!("{name}: {} MiB at its peak", used >> 20));
        }
        // Table functions only take constants, and this is too large for one.
        let not_constant = name == "range in a table function";
        if result != Err(Error::MemoryLimit) && !(not_constant && result.is_err()) {
            wrong.push(format!("{name}: {result:?}"));
        }
    }
    until_idle(&f.engine).await;
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
