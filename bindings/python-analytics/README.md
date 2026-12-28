# duxxdb-analytics

Read-only SQL over Parquet files, inside a Python process. This is the Python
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

## Errors

All are subclasses of `AnalyticsError`: `SetupError`, `RefusedError` (not a
read-only statement), `SqlError`, `ExecutionError`, `StorageError`,
`MemoryLimitError`, `TimeLimitError` and `CancelledError`. Except for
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
