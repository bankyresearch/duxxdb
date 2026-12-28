"""Read-only SQL over Parquet files and Python rows, inside this process. Experimental.

    from duxxdb_analytics import Engine
    import pyarrow as pa

    engine = Engine()
    engine.register_parquet("orders", "data/orders")
    rows = engine.session(["orders"]).query("SELECT city, sum(amount) FROM orders GROUP BY city")
    print(pa.table(rows))
"""

from ._native import (
    AnalyticsError,
    Batch,
    CancelHandle,
    CancelledError,
    DiskLimitError,
    Engine,
    ExecutionError,
    MemoryLimitError,
    RefusedError,
    Rows,
    Session,
    SetupError,
    SqlError,
    StorageError,
    TimeLimitError,
)

__all__ = [
    "AnalyticsError",
    "Batch",
    "CancelHandle",
    "CancelledError",
    "DiskLimitError",
    "Engine",
    "ExecutionError",
    "MemoryLimitError",
    "RefusedError",
    "Rows",
    "Session",
    "SetupError",
    "SqlError",
    "StorageError",
    "TimeLimitError",
]
