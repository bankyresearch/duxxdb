# duxxdb-analytics

Read-only SQL over Parquet files and Python rows, inside a Python process. This is the Python
package for `duxx-analytics`, the analytics engine of
[DuxxDB](https://github.com/bankyresearch/duxxdb).

**Experimental, and not on PyPI.** The API may change in any release. It is
separate from the `duxxdb` package, which does not contain this engine.

```python
import pyarrow as pa
from duxxdb_analytics import Engine

engine = Engine(memory_bytes=512 * 1024**2, seconds=30)
engine.register_parquet("orders", "data/orders")

session = engine.session(["orders"])  # the only table this caller can read
rows = session.query("SELECT city, sum(amount) AS total FROM orders GROUP BY city")
print(pa.table(rows))
```

`rows` works with every library that knows the Arrow PyCapsule interface, such
as pyarrow, Polars and arro3. This package needs none of them. In a loop, `rows`
gives one batch at a time and raises the errors below; an Arrow library that
reads `rows` itself raises its own error with the same text.

## One version of a Delta Lake table

```python
from deltalake import DeltaTable

table = DeltaTable("data/orders_delta", version=12)
files = pa.table(table.get_add_actions(flatten=True))["path"].to_pylist()
engine.register_files("orders", "data/orders_delta", files, table.schema().to_arrow())
```

Only for tables without partitions and deletion vectors: the engine reads the
files as they are.

## Views

```python
engine.register_view("big_orders", "SELECT * FROM orders WHERE amount > 1000")
session = engine.session(["orders", "big_orders"])
```

A view opens nothing: a session can read it only if it can also read
everything the view reads.

## Rows that are not in files

```python
import sqlite3

schema = pa.schema([("id", pa.int64()), ("status", pa.string())])

def open_tickets(columns, conditions):
    db = sqlite3.connect("file:app.db?mode=ro", uri=True, check_same_thread=False)
    wanted = pa.schema([schema.field(name) for name in columns])
    cursor = db.execute(f"SELECT {', '.join(columns)} FROM tickets")

    def batches():
        while rows := cursor.fetchmany(10_000):
            arrays = [pa.array(values, f.type) for f, values in zip(wanted, zip(*rows))]
            yield pa.record_batch(arrays, schema=wanted)

    return pa.RecordBatchReader.from_batches(wanted, batches())

engine.register_rows("tickets", schema, open_tickets)
```

The function is called for each scan, on a thread of the engine, and perhaps
twice at the same time. It must give exactly the `columns` it is asked for.
`conditions`, such as `[("id", ">=", 100)]`, may be used to read less, for
example with an index; the engine checks them again, so ignoring them is
always right. Errors in the function go to the `duxxdb_analytics` logger; the
query raises `StorageError` without their text.

## Default schema and plans

`Engine(schema="main")` puts names without a schema in `main` instead of
`public`. `session.explain(sql)` gives rows with one text column, `plan`: how the
engine understands the query, without running it.

With `spill_dir` and `spill_bytes`, sorts, groupings and joins that do not fit in
memory use the disk.

## Time series

```python
bars = pa.table(session.query("""
    SELECT symbol, bucket, open(bar), high(bar), low(bar), close(bar), volume(bar)
    FROM (SELECT symbol, time_bucket('5 minutes', time) AS bucket,
                 candlestick_agg(time, price, size) AS bar
          FROM ticks GROUP BY symbol, bucket)
    ORDER BY symbol, bucket"""))
```

There are also `time_bucket_gapfill` with `locf` and `interpolate`, `ASOF JOIN`,
`first`, `last`, `returns`, `log_returns` and `drawdown`. See
[the description of all of them](../../docs/TIME_FUNCTIONS.md).

## Errors

All are subclasses of `AnalyticsError`: `SetupError`, `RefusedError` (not a
read-only statement), `SqlError`, `ExecutionError`, `StorageError`,
`MemoryLimitError`, `DiskLimitError`, `TimeLimitError` and `CancelledError`. Except for
`SetupError`, their texts hold no paths of the host.

## Build

Needs Rust 1.95 or later.

```bash
cd bindings/python-analytics
maturin build --release
pip install ../../target/wheels/duxxdb_analytics-*.whl
```

What the engine does and where its limits are:
[ANALYTICS_ENGINE.md](https://github.com/bankyresearch/duxxdb/blob/master/docs/ANALYTICS_ENGINE.md).
Searching memories from SQL is not in this package yet.
