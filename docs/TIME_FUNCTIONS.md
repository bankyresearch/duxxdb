# SQL functions for time series (experimental)

Part of the [analytics engine](ANALYTICS_ENGINE.md). They are SQL functions, so
they work on every table the engine reads: Parquet files and folders, exact lists
of files, views, and rows from the host. Access rules, the time limit and the
memory limit apply as for any other query.

The examples use a table `ticks` with the columns `symbol`, `time`, `price` and
`size`, and a table `quotes` with `symbol`, `time`, `bid` and `seq`. The Python
tests run every SQL block on this page.

## Buckets: `time_bucket`

```text
time_bucket(width, time)
time_bucket(width, time, zone)
time_bucket(width, time, origin)
time_bucket(width, time, zone, origin)
```

Gives the first moment of the bucket that `time` is in, with the type of `time`. A
date counts as midnight and gives a timestamp.

```sql
SELECT time_bucket('5 minutes', time) AS bucket, symbol, avg(price) AS price
FROM ticks GROUP BY bucket, symbol ORDER BY bucket, symbol
```

```sql
-- Trading days in India, which start at 09:15 there.
SELECT time_bucket('1 day', time, 'Asia/Kolkata', TIMESTAMP '2000-01-01 09:15:00') AS day,
       sum(size) AS volume
FROM ticks GROUP BY day ORDER BY day
```

- **Width**: text or an `INTERVAL`, from the finest unit of the column up to years.
  Text also takes `quarter`. Months cannot be mixed with days or hours. Width,
  zone and origin must be the same for all rows.
- **Zone**: a name such as `America/New_York`, or a distance such as `+05:30`.
  Without one, the zone of the column is used, or UTC if it has none. Times
  without a zone count as UTC, also in the result: midnight in India comes back as
  `18:30` of the day before.
- **Clock changes**: a bucket starts when the clock on the wall reaches a multiple
  of the width, or jumps over it. So days, weeks and months start at local
  midnight, and a day can have 23 or 25 hours. When an hour comes twice, buckets
  shorter than a day start again, so `1 hour` gives two buckets.
- **Origin**: a moment at which some bucket starts, before or after the data.
  Without a zone of its own it is a time on the clock of the bucket's zone. The
  default is Monday, 3 January 2000, and 1 January 2000 for months and years.
  Buckets of months cannot start after day 28.
- **Speed**: filter on the time column itself (`time >= ...`), not on the bucket.
  Only that lets the engine skip parts of files.

Measured with `SELECT max(<function>)` over 10 million microsecond times of one year
in a Parquet file, 4 threads, Windows 11, a laptop with other programs running; the
median of 5 runs, in milliseconds, reading the file included:

| | Rows in order of time | Rows in random order |
|---|---|---|
| `date_bin`, 5 minutes | 64 | 50 |
| `time_bucket`, 5 minutes | 56 | 42 |
| `time_bucket`, 1 day in `Asia/Kolkata` | 51 | 430 |
| `date_trunc`, month | 116 | 100 |
| `time_bucket`, 1 month | 51 | 246 |

Named zones and months are fast when neighbouring rows are in the same bucket, and
several times slower when they are not.

## Empty buckets: `time_bucket_gapfill`

```text
time_bucket_gapfill(width, time)
time_bucket_gapfill(width, time, zone)
time_bucket_gapfill(width, time, start, finish)
time_bucket_gapfill(width, time, zone, start, finish)
```

Used in `GROUP BY`, it also gives the buckets that have no rows. Each combination
of the other `GROUP BY` columns is a series and gets its own dense grid.

```sql
SELECT time_bucket_gapfill('1 minute', time) AS minute,
       symbol,
       avg(price)              AS price,
       locf(avg(price))        AS carried,
       interpolate(avg(price)) AS line
FROM ticks
WHERE time >= TIMESTAMP '2024-01-02 09:00:00' AND time < TIMESTAMP '2024-01-02 09:10:00'
GROUP BY minute, symbol ORDER BY symbol, minute
```

- **Edges**: the grid goes from `start` up to, but not including, `finish`. When
  they are not given, they come from `WHERE`, if it compares the same time with
  values that do not depend on the row, joined by `AND`. This only looks at the
  `WHERE` of the same `SELECT`. At an edge that is not set, each series begins at
  its own first bucket, or ends at its own last one.
- **Values** in an added bucket are null, counts too: use `coalesce(count(*), 0)`.
- **`locf(value)`** carries the last known value forward. It is null before the
  first known value. A bucket with rows but a null value is filled as well.
- **`interpolate(value)`** takes the straight line between the known values on both
  sides, by time. It is null before the first and after the last known value, and
  gives a `DOUBLE`.
- Both see only rows that pass `WHERE`, not the last value before the range.
- `HAVING` is applied before the gaps are filled.
- A series without any row in the range does not appear. Rows without a time are
  left out.
- **Limit**: one query may add at most 1,000,000 rows this way. After that it fails
  with an error that says so.
- It must stand alone in `GROUP BY`, once, without `ROLLUP`, `CUBE` or
  `GROUPING SETS`. `locf` and `interpolate` work only in the same `SELECT`. There
  is no origin for these buckets.

## Matching by time: `ASOF JOIN`

DataFusion has this join; nothing is added to it here. It keeps every row on the
left, and adds the closest row on the right, or nulls if there is none.

```sql
-- Each trade with the quote that was valid at that moment.
SELECT t.symbol, t.time, t.price, q.bid
FROM ticks t
ASOF JOIN quotes q MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol
ORDER BY t.symbol, t.time
```

| Wanted | How |
|---|---|
| Last one before, or at the same time | `t.time >= q.time` |
| Strictly before | `t.time > q.time` |
| Next one after | `t.time <= q.time`, or `<` |
| Several keys | `ON t.a = q.a AND t.b = q.b`, or `USING (a, b)` |
| Only pairs | add `WHERE q.time IS NOT NULL` |
| Tolerance | not built in: see below |
| Nearest on either side | not built in: see below |

```sql
-- Not older than one second.
SELECT t.symbol, t.time,
       CASE WHEN t.time - q.time <= INTERVAL '1 second' THEN q.bid END AS bid
FROM ticks t
ASOF JOIN quotes q MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol
ORDER BY t.symbol, t.time
```

```sql
-- The nearest one; the earlier one if both are as far away.
SELECT t.symbol, t.time,
       CASE WHEN a.time IS NULL OR t.time - b.time <= a.time - t.time
            THEN b.bid ELSE a.bid END AS bid
FROM ticks t
ASOF JOIN quotes b MATCH_CONDITION (t.time >= b.time) ON t.symbol = b.symbol
ASOF JOIN quotes a MATCH_CONDITION (t.time <= a.time) ON t.symbol = a.symbol
ORDER BY t.symbol, t.time
```

**Equal times on the right**: which of several rows with the same key and time is
taken is not defined, and can differ between runs. Leave one for each moment first:

```sql
SELECT t.symbol, t.time, q.bid
FROM ticks t
ASOF JOIN (SELECT symbol, time, last(bid, seq) AS bid FROM quotes GROUP BY symbol, time) q
     MATCH_CONDITION (t.time >= q.time) ON t.symbol = q.symbol
ORDER BY t.symbol, t.time
```

A null key or time matches nothing. The whole right side must fit in memory, so
filter it by time.

## Price bars

```sql
SELECT symbol, bucket, open(bar), high(bar), low(bar), close(bar), volume(bar), vwap(bar)
FROM (SELECT symbol, time_bucket('5 minutes', time) AS bucket,
             candlestick_agg(time, price, size) AS bar
      FROM ticks GROUP BY symbol, bucket)
ORDER BY symbol, bucket
```

```sql
SELECT symbol, first(price, time) AS open, last(price, time) AS close
FROM ticks GROUP BY symbol ORDER BY symbol
```

- **`candlestick_agg(time, price, volume)`** gives one value with six parts, all
  `DOUBLE`. `vwap` is the sum of price times volume, divided by the volume.
- **`first(value, time)`** and **`last(value, time)`** keep the type of the value,
  which suits decimal prices.
- **Equal times**: of several trades at the first moment, the lowest price is the
  open; at the last moment, the highest is the close. So the order in which rows
  are read makes no difference. `first` and `last` do the same. If the data has a
  sequence number, use `first_value(price ORDER BY time, seq)`.
- Rows with a null time or price, or a price that is NaN, are left out. A null
  volume leaves only `volume` and `vwap` without that row. `vwap` is null when the
  volume is 0. A bucket without any trade gives nulls.
- Negative prices are allowed.
- `volume` and `vwap` add up fractions, so their last digits can differ between
  runs, as with `sum` over `DOUBLE`.
- Bars cannot be joined into longer ones. Compute those from the trades.

## Returns and drawdown

```sql
SELECT symbol, time, price,
       returns(price)     OVER w AS change,
       log_returns(price) OVER w AS log_change,
       drawdown(price)    OVER w AS below_peak
FROM ticks
WINDOW w AS (PARTITION BY symbol ORDER BY time)
ORDER BY symbol, time
```

With `before` as the last price of an earlier row that is not null, and `peak` as
the highest price up to and including this row:

| | Value | Null when |
|---|---|---|
| `returns` | `price / before - 1` | `price` is null, there is no `before`, or `before <= 0` |
| `log_returns` | `ln(price / before)` | the same, and when `price <= 0` |
| `drawdown` | `price / peak - 1` | `price` is null, or `peak <= 0` |

- A null price gives null and is passed over; the next change is measured from the
  price before it. NaN counts as null.
- A zero or negative price is a price: the return to it is -1 or less, and the
  return after it is null.
- They need `ORDER BY`. A window frame makes no difference. If several rows have
  the same time, add a column to `ORDER BY` that decides.
