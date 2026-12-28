//! Function calls run through a guard that may split a batch of rows. The
//! answers must be those of plain DataFusion.

mod common;

use common::*;
use datafusion::prelude::{SessionConfig, SessionContext};
use duxx_analytics::arrow::util::pretty::pretty_format_batches;
use duxx_analytics::Limits;

/// `n` counts rows; `t` is text of up to about 100 bytes, sometimes null or
/// not ASCII; `a` is an array of it.
const EXPRESSIONS: &[&str] = &[
    "repeat(t, n % 30)",
    "repeat('ab', n % 300)",
    "lpad(t, n % 400, 'é')",
    "rpad(t, n % 400, '–x')",
    "lpad(t, n % 200)",
    "replace(t, 'a', 'bcd')",
    "replace(t, '', '-')",
    "regexp_replace(t, '[aeiou]', '<$0$0>', 'g')",
    "regexp_match(t, '([a-z]+) (.)')",
    "translate(t, 'abc', '€é')",
    "upper(t || 'ŉß')",
    "initcap(t)",
    "reverse(t)",
    "overlay(t placing 'zz' from 3)",
    "split_part(t, ' ', 2)",
    "t || '-' || n || t",
    "concat(t, NULL, n, t)",
    "concat_ws('--', t, n, NULL, t, t)",
    "string_to_array(t, ' ')",
    "string_to_array(t, NULL)",
    "encode(t::bytea, 'hex')",
    "encode(t::bytea, 'base64')",
    "to_hex(n)",
    "md5(t)",
    "sha224(t)",
    "sha512(t)",
    "sha512(n % 10 || '')",
    "digest(t, 'blake2b')",
    "digest(t, 'blake3')",
    "coalesce(t, 'none', t)",
    "nullif(t, 'x')",
    "struct(t, n, t)",
    "named_struct('p', t, 'q', n)",
    "named_struct('p', t, 'q', n)['p']",
    "make_array(t, 'x', t)",
    "range(n % 100)",
    "range(n, n + 50, 3)",
    "generate_series(n, n - 20, -2)",
    "range(DATE '2020-01-30', DATE '2020-01-30' + (n % 400)::int, INTERVAL '1 month')",
    "generate_series(TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-03', INTERVAL '5 hours')",
    "array_repeat(t, n % 20)",
    "array_repeat(a, 2)",
    "array_resize(a, n % 30, t)",
    "array_to_string(a, '<->', '?')",
    "array_to_string(range(n % 50), ',')",
    "array_replace_all(a, 'x', 'yyyyyyyyyyyyyyyyyyyy')",
    "array_concat(a, a, a)",
    "array_append(a, t)",
    "array_sort(a)",
    "array_distinct(a)",
    "array_union(a, make_array('p', t))",
    "array_slice(a, 1, 2)",
    "arrays_zip(a, range(n % 7))",
    "flatten(make_array(a, a))",
    "a[2]",
    "map(make_array('k', 'l'), make_array(t, 'v'))",
    "map_entries(map(make_array('k'), make_array(t)))",
    "to_char(TIMESTAMP '2024-03-05 01:02:03', '%c %+ %A %B')",
    "to_char(to_timestamp(n * 100000), '%c%c%c%c')",
    "arrow_typeof(a)",
    "arrow_cast(n, 'Utf8')",
    "length(t)",
    "strpos(t, 'e')",
    "CASE WHEN n % 2 = 0 THEN t || 'x' ELSE repeat(t, 2) END",
    "greatest(t, 'm')",
];

#[tokio::test(flavor = "multi_thread")]
async fn guarded_functions_give_the_answers_of_plain_datafusion() {
    // Small enough that whole batches of these do not fit at once.
    let f = fixture_with(Limits {
        threads: 1,
        memory_bytes: 12 << 20,
        ..Limits::default()
    })
    .await;
    // `min` of structs with nulls depends on how rows are split up.
    let config = SessionConfig::new().with_target_partitions(1);
    let plain = SessionContext::new_with_config(config);
    let (mut wrong, mut refused) = (Vec::new(), Vec::new());
    for e in EXPRESSIONS {
        // Hashing and slicing keep the printed result short; the first rows
        // are printed in full.
        let input = "(SELECT value AS n,
                CASE WHEN value % 11 = 0 THEN NULL
                     ELSE repeat('some ünicode text ', value % 6) || value END AS t,
                make_array('x', value::varchar, NULL, 'long enough not to be inline') AS a
             FROM generate_series(1, 2500))";
        // The planner knows that these columns are never null.
        let full = "(SELECT value AS n, 'some ünicode text ' || value AS t,
                make_array('x', value::varchar) AS a FROM generate_series(1, 500))";
        for sql in [
            format!("SELECT {e} AS r FROM {input} ORDER BY n LIMIT 40"),
            format!("SELECT count(r), count(DISTINCT r), min(r), max(r) FROM (SELECT {e} AS r FROM {input})"),
            format!("SELECT count(r), min(r), max(r) FROM (SELECT {e} AS r FROM {full})"),
        ] {
            let expected = match plain.sql(&sql).await {
                Ok(d) => d.collect().await,
                Err(e) => Err(e),
            };
            let got = match f.open().query(&sql).await {
                Ok(q) => q.collect().await,
                Err(e) => Err(e),
            };
            match (expected, got) {
                (Ok(a), Ok(b)) => {
                    let show = |b: &[_]| pretty_format_batches(b).unwrap().to_string();
                    if show(&a) != show(&b) {
                        wrong.push(format!("{e}: {sql}\n{}\n{}", show(&a), show(&b)));
                    }
                }
                (Err(_), Err(_)) => refused.push(*e),
                (a, b) => wrong.push(format!(
                    "{e}: plain {:?}, engine {:?}",
                    a.err().map(|e| e.to_string()),
                    b.err()
                )),
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    println!("refused by both: {refused:#?}");
}
