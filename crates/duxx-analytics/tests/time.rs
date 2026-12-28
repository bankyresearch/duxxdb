//! Functions for data with a time in it, each checked against a simple
//! reference on random rows.

mod common;

use common::*;
use duxx_analytics::arrow::array::{
    Array, ArrayRef, AsArray, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
};
use duxx_analytics::arrow::datatypes::{Float64Type, Int64Type, SchemaRef};
use duxx_analytics::arrow::record_batch::RecordBatch;
use duxx_analytics::{
    AllowAll, AllowList, CancelHandle, Condition, Engine, Error, Limits, RowBatches, RowSource,
    RowsError, Session, Spill,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const SECOND: i64 = 1_000_000;
const MINUTE: i64 = 60 * SECOND;
/// 2 January 2024, 09:00 UTC.
const NINE: i64 = 1_704_186_000 * SECOND;

struct Random(u64);

impl Random {
    fn below(&mut self, n: i64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as i64) % n
    }
    /// Null once in `n` times.
    fn sometimes<T>(&mut self, n: i64, value: T) -> Option<T> {
        (self.below(n) != 0).then_some(value)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Tick {
    symbol: &'static str,
    time: Option<i64>,
    price: Option<f64>,
    size: Option<i64>,
}

/// Prices are quarters, so that sums are exact in any order.
fn ticks(random: &mut Random, count: i64, seconds: i64) -> Vec<Tick> {
    (0..count)
        .map(|_| Tick {
            symbol: ["INFY", "TCS", "WIPRO"][random.below(3) as usize],
            time: {
                let time = NINE + random.below(seconds) * SECOND;
                random.sometimes(40, time)
            },
            price: {
                let price = random.below(400) as f64 / 4.0 - 5.0;
                random.sometimes(15, price)
            },
            size: {
                let size = random.below(50);
                random.sometimes(15, size)
            },
        })
        .collect()
}

fn batch(ticks: &[Tick]) -> RecordBatch {
    let times = TimestampMicrosecondArray::from_iter(ticks.iter().map(|t| t.time));
    RecordBatch::try_from_iter_with_nullable([
        (
            "symbol",
            Arc::new(StringArray::from_iter_values(
                ticks.iter().map(|t| t.symbol),
            )) as ArrayRef,
            false,
        ),
        ("time", Arc::new(times) as _, true),
        (
            "price",
            Arc::new(Float64Array::from_iter(ticks.iter().map(|t| t.price))) as _,
            true,
        ),
        (
            "size",
            Arc::new(Int64Array::from_iter(ticks.iter().map(|t| t.size))) as _,
            true,
        ),
    ])
    .unwrap()
}

struct Rows(Vec<RecordBatch>);

impl RowSource for Rows {
    fn scan(&self, columns: &[usize], _: &[Condition]) -> Result<RowBatches, RowsError> {
        let picked: Vec<_> = self
            .0
            .iter()
            .map(|b| Ok(b.project(columns)?))
            .collect::<Vec<_>>();
        Ok(Box::new(picked.into_iter()))
    }
}

fn add(engine: &Engine, name: &str, ticks: &[Tick]) {
    let parts: Vec<_> = ticks.chunks(97).map(batch).collect();
    let schema: SchemaRef = batch(&[]).schema();
    engine
        .register_rows(name, schema, Arc::new(Rows(parts)))
        .unwrap();
}

fn open(ticks: &[Tick]) -> (Engine, Session) {
    let engine = Engine::new(Limits::default()).unwrap();
    add(&engine, "ticks", ticks);
    let session = engine.session(Arc::new(AllowAll));
    (engine, session)
}

/// A row of text, times and numbers. All numbers become `f64`.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    symbol: String,
    time: Option<i64>,
    values: Vec<Option<f64>>,
}

/// Results with the columns symbol, time and then numbers.
async fn read(session: &Session, sql: &str) -> Vec<Row> {
    let mut out = vec![];
    for b in rows(session, sql).await {
        let float = duxx_analytics::arrow::datatypes::DataType::Float64;
        let cast = |i: usize, t: &_| duxx_analytics::arrow::compute::cast(b.column(i), t).unwrap();
        let symbols = cast(0, &duxx_analytics::arrow::datatypes::DataType::Utf8);
        let times = cast(1, &duxx_analytics::arrow::datatypes::DataType::Int64);
        let numbers: Vec<_> = (2..b.num_columns()).map(|i| cast(i, &float)).collect();
        let time = times.as_primitive::<Int64Type>();
        for r in 0..b.num_rows() {
            out.push(Row {
                symbol: symbols.as_string::<i32>().value(r).to_string(),
                time: time.is_valid(r).then(|| time.value(r)),
                values: numbers
                    .iter()
                    .map(|n| n.as_primitive::<Float64Type>())
                    .map(|n| n.is_valid(r).then(|| n.value(r)))
                    .collect(),
            });
        }
    }
    out
}

fn assert_close(found: &[Row], expected: &[Row], what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}: number of rows");
    for (f, e) in found.iter().zip(expected) {
        assert_eq!((&f.symbol, f.time), (&e.symbol, e.time), "{what}");
        for (a, b) in f.values.iter().zip(&e.values) {
            let same = match (a, b) {
                (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0),
                (a, b) => a == b,
            };
            assert!(same, "{what}: {f:?} instead of {e:?}");
        }
    }
}

// ----------------------------------------------------------- time_bucket

#[tokio::test]
async fn buckets_of_a_fixed_width_match_date_bin() {
    let (_e, s) = open(&ticks(&mut Random(1), 5000, 40 * 86_400));
    for (width, origin) in [
        ("5 minutes", None),
        ("7 seconds", None),
        ("1 hour", None),
        ("1 day", None),
        ("2 weeks", None),
        ("90 minutes", Some("2024-02-01 00:17:00")),
    ] {
        let mine = match origin {
            None => format!("time_bucket('{width}', time)"),
            Some(o) => format!("time_bucket('{width}', time, TIMESTAMP '{o}')"),
        };
        let origin = origin.unwrap_or("2000-01-03");
        let sql = format!(
            "SELECT count(*), count(DISTINCT {mine}) > 3 FROM ticks
             WHERE {mine} IS DISTINCT FROM date_bin(INTERVAL '{width}', time, TIMESTAMP '{origin}')"
        );
        assert_eq!(cells(&s, &sql).await[0][0], "0", "{width}");
    }
}

#[tokio::test]
async fn calendar_buckets_follow_the_zone() {
    let (_e, s) = open(&[]);
    for (call, expected) in [
        // 18:30 UTC is midnight in India.
        ("'1 day', TIMESTAMP '2024-03-10 18:29:59', 'Asia/Kolkata'", "2024-03-09T18:30:00"),
        ("'1 day', TIMESTAMP '2024-03-10 18:30:00', 'Asia/Kolkata'", "2024-03-10T18:30:00"),
        ("'1 month', TIMESTAMP '2024-03-31 18:30:00', 'Asia/Kolkata'", "2024-03-31T18:30:00"),
        ("'1 hour', TIMESTAMP '2024-03-10 10:10:00', 'Asia/Kolkata'", "2024-03-10T09:30:00"),
        // New York: 23 hours on 10 March, 25 hours on 3 November.
        ("'1 day', TIMESTAMP '2024-03-11 03:59:00', 'America/New_York'", "2024-03-10T05:00:00"),
        ("'1 day', TIMESTAMP '2024-03-11 04:00:00', 'America/New_York'", "2024-03-11T04:00:00"),
        ("'1 day', TIMESTAMP '2024-11-04 04:59:00', 'America/New_York'", "2024-11-03T04:00:00"),
        ("'1 day', TIMESTAMP '2024-11-04 05:00:00', 'America/New_York'", "2024-11-04T05:00:00"),
        // The hour that comes twice is two buckets.
        ("'1 hour', TIMESTAMP '2024-11-03 05:30:00', 'America/New_York'", "2024-11-03T05:00:00"),
        ("'1 hour', TIMESTAMP '2024-11-03 06:30:00', 'America/New_York'", "2024-11-03T06:00:00"),
        ("'1 week', TIMESTAMP '2024-05-19 23:00:00'", "2024-05-13T00:00:00"),
        ("'1 quarter', TIMESTAMP '2024-05-19 23:00:00'", "2024-04-01T00:00:00"),
        ("'2 quarters', TIMESTAMP '1999-05-19 23:00:00'", "1999-01-01T00:00:00"),
        ("INTERVAL '1 year', DATE '2024-05-19'", "2024-01-01T00:00:00"),
        // A financial year, and a trading day.
        ("'1 year', DATE '2024-03-31', TIMESTAMP '2000-04-01'", "2023-04-01T00:00:00"),
        ("'1 day', TIMESTAMP '2024-03-11 03:44:59', 'Asia/Kolkata', TIMESTAMP '2000-01-01 09:15:00'", "2024-03-10T03:45:00"),
        ("'1 day', CAST(NULL AS TIMESTAMP)", ""),
    ] {
        let sql = format!("SELECT time_bucket({call})");
        assert_eq!(cells(&s, &sql).await, [[expected]], "{call}");
    }
    // A column with a zone uses that zone.
    let sql = "SELECT CAST(time_bucket('1 day', arrow_cast(TIMESTAMP '2024-03-10 18:30:00',
               'Timestamp(Second, Some(\"Asia/Kolkata\"))')) AS TEXT)";
    assert_eq!(cells(&s, sql).await, [["2024-03-10T00:00:00+05:30"]]);
}

#[tokio::test]
async fn wrong_buckets_are_explained() {
    let (_e, s) = open(&ticks(&mut Random(2), 10, 100));
    for (call, words) in [
        ("time_bucket('0 seconds', time)", "greater than zero"),
        ("time_bucket('-1 month', time)", "greater than zero"),
        ("time_bucket('1 month 1 day', time)", "cannot mix"),
        ("time_bucket('1 nanosecond', time)", "finer than"),
        ("time_bucket('soon', time)", "not the width"),
        (
            "time_bucket('1 day', time, 'Asia/Nowhere')",
            "unknown time zone",
        ),
        (
            "time_bucket('1 month', time, TIMESTAMP '2024-01-30')",
            "after day 28",
        ),
        ("time_bucket('1 day', price)", "needs a timestamp"),
        ("time_bucket('1 day')", "use time_bucket("),
        ("time_bucket(symbol, time)", "the same for all rows"),
        ("time_bucket_gapfill('1 day', time)", "GROUP BY"),
        ("locf(price)", "time_bucket_gapfill"),
        ("interpolate(price)", "time_bucket_gapfill"),
        ("returns(price) OVER ()", "ORDER BY"),
        ("open(price)", "candlestick_agg"),
    ] {
        match error(&s, &format!("SELECT {call} FROM ticks")).await {
            Error::Sql(m) | Error::Execution(m) => assert!(m.contains(words), "{call}: {m}"),
            e => panic!("{call}: {e:?}"),
        }
    }
}

// ----------------------------------------------------------- gap filling

/// Reference for a gap filled average, `locf` and `interpolate`.
fn fill(ticks: &[Tick], width: i64, from: Option<i64>, to: Option<i64>) -> Vec<Row> {
    let mut series: BTreeMap<&str, BTreeMap<i64, Vec<f64>>> = BTreeMap::new();
    for t in ticks {
        let Some(time) = t.time else { continue };
        if from.is_some_and(|f| time < f) || to.is_some_and(|e| time >= e) {
            continue;
        }
        let bucket = series.entry(t.symbol).or_default();
        let prices = bucket.entry(time.div_euclid(width) * width).or_default();
        prices.extend(t.price);
    }
    let mut out = vec![];
    for (symbol, buckets) in series {
        let (first, last) = (
            *buckets.keys().next().unwrap(),
            *buckets.keys().last().unwrap(),
        );
        let mut at = from.map_or(first, |f| f.div_euclid(width) * width);
        let end = to.unwrap_or(last + 1);
        let known: BTreeMap<i64, f64> = buckets
            .iter()
            .filter(|(_, p)| !p.is_empty())
            .map(|(t, p)| (*t, p.iter().sum::<f64>() / p.len() as f64))
            .collect();
        while at < end {
            let before = known.range(..=at).next_back();
            let after = known.range(at..).next();
            let line = match (before, after) {
                (Some((t0, a)), Some((t1, b))) if t0 != t1 => {
                    Some(a + (b - a) * (at - t0) as f64 / (t1 - t0) as f64)
                }
                (Some((_, a)), Some(_)) => Some(*a),
                _ => None,
            };
            out.push(Row {
                symbol: symbol.to_string(),
                time: Some(at),
                values: vec![known.get(&at).copied(), before.map(|b| *b.1), line],
            });
            at += width;
        }
    }
    out
}

const FILLED: &str = "avg(price), locf(avg(price)), interpolate(avg(price))";

#[tokio::test]
async fn gaps_are_filled_like_in_the_reference() {
    for seed in 0..12 {
        let random = &mut Random(100 + seed);
        let count = 1 + random.below(120);
        let data = ticks(random, count, 5 * 3600);
        let (_e, s) = open(&data);
        let from = NINE - random.below(100) * MINUTE + random.below(50) * SECOND;
        let to = NINE + (300 + random.below(100)) * MINUTE + random.below(2) * SECOND;
        let stamp = |t: i64| format!("to_timestamp_micros({t})");
        let (start, end) = (stamp(from), stamp(to));
        for (minutes, width) in [(1, "1 minute"), (10, "10 minutes"), (60, "1 hour")] {
            let width_us = minutes * MINUTE;
            // No range: from the first to the last bucket of each series.
            let sql = format!(
                "SELECT symbol, time_bucket_gapfill('{width}', time) b, {FILLED}
                 FROM ticks GROUP BY symbol, b ORDER BY symbol, b"
            );
            assert_close(
                &read(&s, &sql).await,
                &fill(&data, width_us, None, None),
                &sql,
            );
            // A range in WHERE, and the same as arguments.
            let expected = fill(&data, width_us, Some(from), Some(to));
            for sql in [
                format!(
                    "SELECT symbol, time_bucket_gapfill('{width}', time) b, {FILLED} FROM ticks
                     WHERE time >= {start} AND {end} > time AND size IS DISTINCT FROM -1
                     GROUP BY 1, 2 ORDER BY 1, 2"
                ),
                format!(
                    "SELECT t.symbol, time_bucket_gapfill('{width}', t.time, 'UTC', {start}, {end}) b,
                     {FILLED} FROM ticks t GROUP BY 1, 2 ORDER BY 1, 2"
                ),
            ] {
                assert_close(&read(&s, &sql).await, &expected, &sql);
            }
        }
    }
}

#[tokio::test]
async fn gap_filling_fits_into_larger_queries() {
    let tick = |minute: i64, price: f64| Tick {
        symbol: "A",
        time: Some(NINE + minute * MINUTE),
        price: Some(price),
        size: Some(1),
    };
    let (engine, s) = open(&[tick(0, 10.0), tick(1, 20.0), tick(1, 40.0), tick(4, 60.0)]);
    let grid = "time_bucket_gapfill('1 minute', time)";
    for (sql, expected) in [
        // Without a series, with counts, which become null and not zero.
        (
            format!("SELECT count(*), coalesce(count(*), 0) FROM ticks GROUP BY {grid} ORDER BY {grid}"),
            "1 1/2 2/ 0/ 0/1 1",
        ),
        (
            format!("SELECT x IS NULL FROM (SELECT {grid} b, count(*) x FROM ticks GROUP BY b) ORDER BY b"),
            "false/false/true/true/false",
        ),
        // HAVING decides before the gaps are filled.
        (
            format!("SELECT locf(max(price)) FROM ticks GROUP BY {grid} HAVING count(*) < 2 ORDER BY {grid}"),
            "10.0/10.0/10.0/10.0/60.0",
        ),
        (
            format!("SELECT round(interpolate(avg(price)) * 2) FROM ticks GROUP BY {grid} ORDER BY {grid} DESC"),
            "120.0/100.0/80.0/60.0/20.0",
        ),
        // Below and above other window functions.
        (
            format!("SELECT returns(locf(max(price))) OVER (ORDER BY {grid}) FROM ticks GROUP BY {grid} ORDER BY {grid}"),
            "/3.0/0.0/0.0/0.5",
        ),
        (
            format!("SELECT row_number() OVER (ORDER BY {grid}), locf(sum(size)) FROM ticks GROUP BY {grid} ORDER BY {grid}"),
            "1 1/2 2/3 2/4 2/5 1",
        ),
        (
            format!("WITH x AS (SELECT {grid} b, locf(min(price)) p FROM ticks GROUP BY b)
                     SELECT count(*), sum(x.p + y.p) FROM x JOIN x y ON x.b = y.b"),
            "5 260.0",
        ),
        (
            format!("SELECT count(*) FROM (SELECT {grid} FROM ticks WHERE time >= (SELECT min(time) - INTERVAL '2 minutes' FROM ticks)
                     AND time <= TIMESTAMP '2024-01-02 09:06:00' GROUP BY 1)"),
            "9",
        ),
        (
            format!("SELECT count(*) FROM (SELECT {grid} FROM ticks WHERE time BETWEEN TIMESTAMP '2024-01-02 09:00:00'
                     AND '2024-01-02 09:06:59' GROUP BY 1)"),
            "7",
        ),
        // There is no series to fill.
        (format!("SELECT count(*) FROM (SELECT {grid} FROM ticks WHERE price > 1000 GROUP BY 1)"), "0"),
    ] {
        let found = cells(&s, &sql).await;
        let found: Vec<_> = found.iter().map(|r| r.join(" ")).collect();
        assert_eq!(found.join("/"), expected, "{sql}");
    }
    // Days that are 23 and 25 hours long.
    let sql = "SELECT count(DISTINCT b), count(*) FROM (
        SELECT time_bucket_gapfill('1 day', time, 'America/New_York', TIMESTAMP '2024-01-01', TIMESTAMP '2025-01-01') b
        FROM ticks GROUP BY 1)";
    assert_eq!(cells(&s, sql).await, [["367", "367"]]);

    let view = format!("SELECT {grid} b, locf(max(price)) p, count(*) n FROM ticks GROUP BY 1");
    engine.register_view("filled", &view).await.unwrap();
    let sql = "SELECT sum(p), count(n), count(*) FROM filled WHERE p < 50";
    assert_eq!(cells(&s, sql).await, [["130.0", "2", "4"]]);
    for refused in [
        format!("SELECT count(*) FROM ticks GROUP BY ROLLUP ({grid})"),
        format!("SELECT count(*) FROM ticks GROUP BY ROLLUP ({grid}, symbol)"),
        format!("SELECT count(*) FROM ticks GROUP BY {grid}, time_bucket_gapfill('1 day', time)"),
        format!("SELECT count(*) FROM ticks GROUP BY date_trunc('hour', {grid})"),
        format!("SELECT locf(p) FROM (SELECT max(price) p FROM ticks GROUP BY {grid})"),
    ] {
        let e = error(&s, &refused).await;
        assert!(matches!(e, Error::Sql(_)), "{refused}: {e:?}");
    }
}

#[tokio::test]
async fn a_grid_cannot_be_enormous() {
    let (engine, s) = open(&ticks(&mut Random(3), 200, 3600));
    for sql in [
        "SELECT time_bucket_gapfill('1 microsecond', time) b, count(*) FROM ticks GROUP BY b",
        "SELECT time_bucket_gapfill('1 second', time, TIMESTAMP '1900-01-01', TIMESTAMP '2200-01-01') b
         FROM ticks GROUP BY b",
        // Small for each series, too much together.
        "SELECT count(*) FROM (SELECT size, price, time_bucket_gapfill('1 second', time,
         TIMESTAMP '2024-01-02', TIMESTAMP '2024-01-03') b FROM ticks GROUP BY 1, 2, 3)",
    ] {
        match error(&s, sql).await {
            Error::Execution(m) => assert!(m.contains("more than 1000000 rows"), "{m}"),
            e => panic!("{sql}: {e:?}"),
        }
    }
    until_idle(&engine).await;
    // The limit counts for each query.
    for _ in 0..3 {
        let sql = "SELECT count(*) FROM (SELECT time_bucket_gapfill('1 second', time,
            TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-09') b FROM ticks GROUP BY b)";
        assert_eq!(cells(&s, sql).await, [["691200"]]);
    }
}

// ----------------------------------------------------- matching by time

#[tokio::test]
async fn matching_by_time_equals_a_search_through_all_rows() {
    for seed in 0..10 {
        let random = &mut Random(200 + seed);
        // Few moments, so that many are equal; one quote for each of them.
        let trades = ticks(random, 150, 120);
        let mut taken = BTreeSet::new();
        let mut quotes = ticks(random, 150, 120);
        quotes.retain(|q| taken.insert((q.symbol, q.time)));
        let (engine, s) = open(&trades);
        add(&engine, "quotes", &quotes);

        let key = |t: &Tick| format!("{t:?}");
        let mut sorted = trades.clone();
        sorted.sort_by_key(key);
        for (name, sql) in [
            ("backward", "SELECT t.*, q.time FROM ticks t ASOF JOIN quotes q MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol"),
            ("before", "SELECT t.*, q.time FROM ticks t ASOF JOIN quotes q MATCH_CONDITION (t.time > q.time) USING (symbol)"),
            ("forward", "SELECT t.*, q.time FROM ticks t ASOF JOIN quotes q MATCH_CONDITION (t.time <= q.time) ON t.symbol = q.symbol"),
            ("two keys", "SELECT t.*, q.time FROM ticks t ASOF JOIN quotes q MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol AND t.size = q.size"),
            ("tolerance", "SELECT t.*, CASE WHEN t.time - q.time <= INTERVAL '3 seconds' THEN q.time END
                FROM ticks t ASOF JOIN quotes q MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol"),
            ("nearest", "SELECT t.symbol, t.time, t.price, t.size,
                CASE WHEN a.time IS NULL OR t.time - b.time <= a.time - t.time THEN b.time ELSE a.time END
                FROM ticks t ASOF JOIN quotes b MATCH_CONDITION (t.time >= b.time) ON t.symbol = b.symbol
                ASOF JOIN quotes a MATCH_CONDITION (t.time <= a.time) ON t.symbol = a.symbol"),
        ] {
            let mut expected: Vec<String> = sorted
                .iter()
                .map(|t| {
                    let same = |q: &&Tick| q.symbol == t.symbol
                        && (name != "two keys" || (t.size.is_some() && q.size == t.size));
                    let times = quotes.iter().filter(same).filter_map(|q| q.time);
                    let found = t.time.and_then(|at| match name {
                        "before" => times.filter(|q| *q < at).max(),
                        "forward" => times.filter(|q| *q >= at).min(),
                        "tolerance" => times.filter(|q| *q <= at).max().filter(|q| at - q <= 3 * SECOND),
                        "nearest" => times.min_by_key(|q| ((q - at).abs(), *q)),
                        _ => times.filter(|q| *q <= at).max(),
                    });
                    format!("{} {:?}", key(t), found)
                })
                .collect();
            let mut found = vec![];
            for b in rows(&s, sql).await {
                let text = duxx_analytics::arrow::compute::cast(
                    b.column(0), &duxx_analytics::arrow::datatypes::DataType::Utf8).unwrap();
                let whole = |i: usize| {
                    let c = duxx_analytics::arrow::compute::cast(
                        b.column(i), &duxx_analytics::arrow::datatypes::DataType::Int64).unwrap();
                    c.as_primitive::<Int64Type>().iter().collect::<Vec<_>>()
                };
                let (times, sizes, matched) = (whole(1), whole(3), whole(4));
                let prices = b.column(2).as_primitive::<Float64Type>();
                for r in 0..b.num_rows() {
                    let symbol = ["INFY", "TCS", "WIPRO"].into_iter()
                        .find(|s| *s == text.as_string::<i32>().value(r)).unwrap();
                    let tick = Tick {
                        symbol,
                        time: times[r],
                        price: prices.is_valid(r).then(|| prices.value(r)),
                        size: sizes[r],
                    };
                    found.push(format!("{} {:?}", key(&tick), matched[r]));
                }
            }
            found.sort();
            expected.sort();
            assert_eq!(found, expected, "{name}, seed {seed}");
        }
    }
}

// ------------------------------------------------------------ price bars

/// open, high, low, close, volume, vwap, first(size), last(size)
fn bars(ticks: &[Tick], width: i64) -> Vec<Row> {
    let mut groups: BTreeMap<(&str, Option<i64>), Vec<&Tick>> = BTreeMap::new();
    for t in ticks {
        let bucket = t.time.map(|t| t.div_euclid(width) * width);
        groups.entry((t.symbol, bucket)).or_default().push(t);
    }
    let mut out = vec![];
    for ((symbol, time), group) in groups {
        let mut trades: Vec<_> = group
            .iter()
            .filter_map(|t| Some((t.time?, t.price?, t.size)))
            .collect();
        trades.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut sizes: Vec<_> = group
            .iter()
            .filter_map(|t| Some((t.time?, t.size?)))
            .collect();
        sizes.sort();
        let prices = || trades.iter().map(|t| t.1);
        let sized: Vec<_> = trades
            .iter()
            .filter_map(|t| Some((t.1, t.2? as f64)))
            .collect();
        let volume: f64 = sized.iter().map(|s| s.1).sum();
        let turnover: f64 = sized.iter().map(|s| s.0 * s.1).sum();
        out.push(Row {
            symbol: symbol.to_string(),
            time,
            values: vec![
                trades.first().map(|t| t.1),
                prices().reduce(f64::max),
                prices().reduce(f64::min),
                trades.last().map(|t| t.1),
                (!sized.is_empty()).then_some(volume),
                (volume != 0.0).then_some(turnover / volume),
                sizes.first().map(|s| s.1 as f64),
                sizes.last().map(|s| s.1 as f64),
            ],
        });
    }
    out.sort_by_key(|r| (r.symbol.clone(), r.time));
    out
}

const BARS: &str = "SELECT symbol, b, open(c), high(c), low(c), close(c), volume(c), vwap(c), f, l
    FROM (SELECT symbol, time_bucket('5 minutes', time) b, candlestick_agg(time, price, size) c,
          first(size, time) f, last(size, time) l FROM ticks GROUP BY symbol, b)
    ORDER BY symbol, b NULLS FIRST";

#[tokio::test]
async fn bars_do_not_depend_on_the_order_of_the_rows() {
    for seed in 0..10 {
        let random = &mut Random(300 + seed);
        // About ten trades for each second.
        let mut data = ticks(random, 6000, 600);
        let expected = bars(&data, 5 * MINUTE);
        for _ in 0..3 {
            for i in (1..data.len()).rev() {
                data.swap(i, random.below(i as i64 + 1) as usize);
            }
            let (_e, s) = open(&data);
            assert_eq!(read(&s, BARS).await, expected);
        }
    }
    // Many small groups, which are merged between threads, and no group.
    let data = ticks(&mut Random(4), 60_000, 90 * 86_400);
    let (_e, s) = open(&data);
    assert_eq!(read(&s, BARS).await, bars(&data, 5 * MINUTE));
    let one = "SELECT 'x', max(time), open(candlestick_agg(time, price, size)),
        first(price, time) FILTER (WHERE symbol = 'TCS') FROM ticks";
    let found = &read(&s, one).await[0].values;
    let open = |only: &str| {
        let known = data
            .iter()
            .filter_map(|t| Some((t.time?, t.price?, t.symbol)));
        known
            .filter(|t| t.2.contains(only))
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .map(|t| t.1)
    };
    assert_eq!(found, &[open(""), open("TCS")]);
    let none = "SELECT 'x', max(time), open(candlestick_agg(time, price, size)), first(price, time)
        FROM ticks WHERE price > 1000";
    assert_eq!(read(&s, none).await[0].values, [None, None]);
}

// ----------------------------------------------------- returns, drawdown

#[tokio::test]
async fn returns_and_drawdown_match_the_reference() {
    for seed in 0..10 {
        let random = &mut Random(400 + seed);
        let mut taken = BTreeSet::new();
        let mut data = ticks(random, 400, 100_000);
        data.retain(|t| t.time.is_some() && taken.insert((t.symbol, t.time)));
        let (_e, s) = open(&data);
        data.sort_by_key(|t| (t.symbol, t.time));
        let mut expected = vec![];
        for symbol in ["INFY", "TCS", "WIPRO"] {
            let mut known: Vec<f64> = vec![];
            for t in data.iter().filter(|t| t.symbol == symbol) {
                let before = known.last().copied().filter(|b| *b > 0.0);
                known.extend(t.price);
                let peak = known.iter().copied().reduce(f64::max);
                expected.push(Row {
                    symbol: symbol.to_string(),
                    time: t.time,
                    values: vec![
                        t.price.zip(before).map(|(p, b)| p / b - 1.0),
                        t.price
                            .zip(before)
                            .filter(|(p, _)| *p > 0.0)
                            .map(|(p, b)| (p / b).ln()),
                        t.price
                            .zip(peak)
                            .filter(|(_, k)| *k > 0.0)
                            .map(|(p, k)| p / k - 1.0),
                    ],
                });
            }
        }
        for frame in [
            "",
            "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
        ] {
            let sql = format!(
                "SELECT symbol, time, returns(price) OVER w, log_returns(price) OVER w,
                 drawdown(price) OVER w FROM ticks
                 WINDOW w AS (PARTITION BY symbol ORDER BY time {frame}) ORDER BY symbol, time"
            );
            assert_close(&read(&s, &sql).await, &expected, &sql);
        }
    }
}

// ------------------------------------------------------ tables and limits

const EVERYTHING: &str = "
    SELECT symbol, b, returns(c) OVER w, drawdown(c) OVER w, v, l
    FROM (SELECT symbol, time_bucket_gapfill('10 minutes', time) b,
                 locf(close(candlestick_agg(time, price, size))) c,
                 volume(candlestick_agg(time, price, size)) v,
                 interpolate(last(price, time)) l
          FROM ticks GROUP BY symbol, b)
    WINDOW w AS (PARTITION BY symbol ORDER BY b) ORDER BY symbol, b";

#[tokio::test]
async fn every_kind_of_table_works() {
    let data = ticks(&mut Random(5), 300, 86_400);
    let (_e, s) = open(&data);
    let expected = read(&s, EVERYTHING).await;
    assert!(expected.len() > 400);

    let dir = tempfile::tempdir().unwrap();
    let whole = batch(&data);
    let schema = whole.schema();
    let names = ["a.parquet", "b.parquet"];
    for (name, part) in names
        .iter()
        .zip([whole.slice(0, 150), whole.slice(150, 150)])
    {
        let columns = schema.fields().iter().map(|f| f.name().as_str());
        write(
            &dir.path().join(name),
            columns.zip(part.columns().to_vec()).collect(),
        );
    }
    let engine = Engine::new(Limits::default()).unwrap();
    engine.register_parquet("folder", dir.path()).await.unwrap();
    engine
        .register_parquet_files("list", dir.path(), &names, schema)
        .await
        .unwrap();
    engine
        .register_view("seen", "SELECT * FROM folder WHERE symbol <> 'x'")
        .await
        .unwrap();
    let s = engine.session(Arc::new(AllowAll));
    for table in ["folder", "list", "seen"] {
        let sql = EVERYTHING.replace("FROM ticks", &format!("FROM {table}"));
        assert_close(&read(&s, &sql).await, &expected, table);
    }

    // Tables that a session may not see stay hidden.
    let policy = AllowList::new().table("list").unwrap();
    let s = engine.session(Arc::new(policy));
    for table in ["folder", "seen"] {
        let sql = EVERYTHING.replace("FROM ticks", &format!("FROM {table}"));
        assert!(matches!(error(&s, &sql).await, Error::Sql(m) if m.contains("not found")));
    }
}

#[tokio::test]
async fn memory_and_time_limits_hold() {
    let limits = Limits {
        memory_bytes: 8 << 20,
        time: Some(std::time::Duration::from_secs(4)),
        ..Limits::default()
    };
    let engine = Engine::new(limits.clone()).unwrap();
    let s = engine.session(Arc::new(AllowAll));
    let from = "(SELECT value v, to_timestamp_micros(value * 1000000) t FROM generate_series(1, 90000000)) x";
    for sql in [
        format!("SELECT v, candlestick_agg(t, v, v) FROM {from} GROUP BY v"),
        format!("SELECT v, time_bucket_gapfill('1 day', t) b, locf(max(v)) FROM {from} GROUP BY v, b"),
        format!("SELECT max(r) FROM (SELECT returns(v) OVER (PARTITION BY v % 7 ORDER BY t) r FROM {from})"),
    ] {
        let e = error(&s, &sql).await;
        assert!(matches!(e, Error::MemoryLimit), "{sql}: {e:?}");
        until_idle(&engine).await;
    }
    // With several threads, rows wait in memory for a thread that gets too
    // little processor time, and may fill it before the time is up.
    let engine = Engine::new(Limits {
        threads: 1,
        ..limits
    })
    .unwrap();
    let s = engine.session(Arc::new(AllowAll));
    let sql = format!("SELECT max(time_bucket('45 minutes', t, 'Asia/Kolkata')) FROM {from}");
    let e = error(&s, &sql).await;
    assert!(matches!(e, Error::Timeout), "{e:?}");
    until_idle(&engine).await;
}

#[tokio::test]
async fn plans_and_large_joins_know_these_functions() {
    let dir = tempfile::tempdir().unwrap();
    let limits = Limits {
        memory_bytes: 64 << 20,
        threads: 2,
        spill: Some(Spill {
            directory: dir.path().into(),
            max_bytes: 1 << 30,
        }),
        ..Limits::default()
    };
    let engine = Engine::new(limits).unwrap();
    let s = engine.session(Arc::new(AllowAll));
    let side = "(SELECT value v, to_timestamp_micros(value * 1000000) t,
        'some text that is long enough to need room ' || value x FROM generate_series(1, 900000))";
    let filled = "SELECT count(*), count(n), sum(n), max(l) FROM (
        SELECT time_bucket_gapfill('1 minute', a.t, TIMESTAMP '1970-01-01', TIMESTAMP '1970-01-15') b,
               count(*) n, locf(max(length(a.x || b.x))) l";
    let sql = format!("{filled} FROM {side} a JOIN {side} b ON a.v = b.v GROUP BY 1)");
    // Without the disk the join does not fit, so this is the second try.
    assert_eq!(cells(&s, &sql).await, [["20160", "15001", "900000", "98"]]);
    let small = Engine::new(Limits {
        spill: None,
        ..engine.limits().clone()
    });
    let small = small.unwrap().session(Arc::new(AllowAll));
    assert!(matches!(error(&small, &sql).await, Error::MemoryLimit));

    let cancel = CancelHandle::new();
    let plan = s.explain(&sql, &cancel).await.unwrap().collect().await;
    assert!(plan.unwrap()[0].num_rows() > 5);
    let wrong = "SELECT returns(v) OVER () FROM generate_series(1, 2) AS g(v)";
    assert!(matches!(
        s.explain(wrong, &cancel).await,
        Err(Error::Sql(_))
    ));
}
