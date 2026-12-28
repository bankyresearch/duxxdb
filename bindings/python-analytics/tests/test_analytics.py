"""The package as a Python program sees it. The engine itself is tested in Rust,
in crates/duxx-analytics/tests."""

import ctypes
import gc
import logging
import math
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import duxxdb_analytics as da
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SLOW = "SELECT count(*) FROM generate_series(1, 200000) a, generate_series(1, 200000) b"


def orders(first, last):
    ids = range(first, last)
    return pa.table({
        "id": pa.array(ids, pa.int64()),
        "city": pa.array(["Pune", "Delhi", None][i % 3] for i in ids),
        "amount": pa.array([i * 1.5 for i in ids], pa.float64()),
    })


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "orders"
    folder.mkdir()
    pq.write_table(orders(0, 10), folder / "a.parquet")
    pq.write_table(orders(10, 30), folder / "b.parquet")
    pq.write_table(orders(0, 5), tmp_path / "secret.parquet")
    return tmp_path


@pytest.fixture
def engine(data):
    engine = da.Engine(threads=2)
    engine.register_parquet("orders", data / "orders")
    engine.register_parquet("secret", str(data / "secret.parquet"))
    return engine


def until_idle(engine):
    end = time.monotonic() + 20
    while engine.active_queries:
        assert time.monotonic() < end, "a query is still running"
        time.sleep(0.01)


def test_rows_go_to_an_arrow_library(engine):
    rows = engine.session(["orders"]).query(
        "SELECT city, count(*) AS n FROM orders GROUP BY city ORDER BY city NULLS LAST")
    assert pa.schema(rows).names == ["city", "n"]
    assert pa.table(rows).to_pylist() == [
        {"city": "Delhi", "n": 10}, {"city": "Pune", "n": 10}, {"city": None, "n": 10}]
    with pytest.raises(ValueError, match="already read"):
        pa.table(rows)


def test_rows_can_be_read_in_a_loop(engine):
    rows = engine.session(["orders"]).query("SELECT * FROM generate_series(1, 50000)")
    sizes, total = [], 0
    for batch in rows:
        sizes.append(len(batch))
        total += sum(pa.record_batch(batch).column(0).to_pylist())
    assert sum(sizes) == 50000 and len(sizes) > 1
    assert total == 50000 * 50001 // 2
    assert list(rows) == []


def test_types_and_empty_results_arrive_whole(engine):
    session = engine.session([])
    row = pa.table(session.query(
        "SELECT md5('a') m, 1::bigint i, 1.25::decimal(10, 2) d, DATE '2026-02-03' day, 'नमस्ते' t,"
        " TIMESTAMP '2026-02-03 04:05:06' at, [1, NULL] l, 'NaN'::double n, NULL::int z"
    )).to_pylist()[0]
    assert math.isnan(row.pop("n"))
    assert {k: str(v) for k, v in row.items()} == {
        "m": "0cc175b9c0f1b6a831c399e269772661", "i": "1", "d": "1.25", "day": "2026-02-03", "t": "नमस्ते",
        "at": "2026-02-03 04:05:06", "l": "[1, None]", "z": "None"}
    empty = pa.table(session.query("SELECT 1 AS x WHERE false"))
    assert (empty.num_rows, empty.column_names) == (0, ["x"])


def test_a_session_sees_only_its_tables(engine):
    assert engine.tables == ["public.orders", "public.secret"]
    session = engine.session(["Orders"])
    assert session.tables == ["public.orders"]
    with pytest.raises(da.SqlError) as hidden:
        session.query("SELECT * FROM secret")
    with pytest.raises(da.SqlError) as missing:
        session.query("SELECT * FROM nosuch")
    assert str(hidden.value).replace("secret", "nosuch") == str(missing.value)
    shown = pa.table(session.query("SELECT table_name FROM information_schema.tables"))
    assert "secret" not in shown["table_name"].to_pylist()
    with pytest.raises(da.SqlError):
        engine.session([]).query("SELECT * FROM orders")


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders", "CREATE TABLE x AS SELECT 1", "SET a = 1",
    "COPY orders TO 'x.parquet'", "INSERT INTO orders VALUES (1, 'x', 2)",
])
def test_only_reading_is_allowed(engine, sql):
    with pytest.raises(da.RefusedError):
        engine.session(["orders"]).query(sql)


def test_errors_have_their_own_kinds(engine, data):
    session = engine.session(["orders"])
    with pytest.raises(da.SqlError):
        session.query("SELEC 1")
    with pytest.raises(da.ExecutionError):
        list(session.query("SELECT 1 / (id - 20) FROM orders"))
    # Read by an Arrow library, the error is of that library, with the same text.
    with pytest.raises(Exception, match="(?i)divide by zero"):
        pa.table(session.query("SELECT 1 / (id - 20) FROM orders"))
    with pytest.raises(da.SetupError):
        engine.register_parquet("x", data / "missing.parquet")
    with pytest.raises(da.SetupError):
        engine.session(["not a name"])
    (data / "orders" / "a.parquet").write_bytes(b"broken")
    with pytest.raises(da.StorageError) as failed:
        list(session.query("SELECT sum(amount) FROM orders"))
    assert str(data) not in str(failed.value)
    for kind in ("SetupError", "RefusedError", "StorageError", "CancelledError"):
        assert issubclass(getattr(da, kind), da.AnalyticsError)


def test_files_are_named_exactly(data):
    engine = da.Engine()
    schema = pa.schema([("id", pa.int64()), ("city", pa.string()), ("later", pa.int32())])
    engine.register_files("one", data / "orders", ["b.parquet"], schema)
    engine.register_files("none", data / "orders", [], schema)
    session = engine.session(engine.tables)
    got = pa.table(session.query("SELECT count(*) n, min(id) low, count(later) l FROM one"))
    assert got.to_pylist() == [{"n": 20, "low": 10, "l": 0}]
    assert pa.table(session.query("SELECT * FROM none")).num_rows == 0
    with pytest.raises(da.SetupError):
        engine.register_files("x", data / "orders", ["../secret.parquet"], schema)
    with pytest.raises(AttributeError):
        engine.register_files("x", data / "orders", [], object())
    assert engine.deregister("one") and not engine.deregister("one")


def test_one_version_of_a_delta_table(tmp_path):
    deltalake = pytest.importorskip("deltalake")
    path = str(tmp_path / "t")
    deltalake.write_deltalake(path, orders(0, 10))
    deltalake.write_deltalake(path, orders(10, 30), mode="append")
    deltalake.write_deltalake(path, orders(0, 3), mode="overwrite")
    engine = da.Engine()
    for version in range(3):
        table = deltalake.DeltaTable(path, version=version)
        files = pa.table(table.get_add_actions(flatten=True))["path"].to_pylist()
        engine.register_files(f"v{version}", path, files, table.schema().to_arrow())
    session = engine.session(engine.tables)
    got = [pa.table(session.query(f"SELECT count(*) n FROM v{v}"))["n"][0].as_py()
           for v in range(3)]
    assert got == [10, 30, 3]


def test_the_time_limit_ends_a_query():
    session = da.Engine(threads=2, seconds=0.3).session([])
    start = time.monotonic()
    with pytest.raises(da.TimeLimitError):
        list(session.query(SLOW))
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("seconds", [-1, math.nan, math.inf])
def test_limits_must_make_sense(seconds, tmp_path):
    with pytest.raises(ValueError):
        da.Engine(seconds=seconds)
    with pytest.raises(ValueError):
        da.Engine(spill_dir=tmp_path)
    with pytest.raises(da.SetupError):
        da.Engine(threads=0)


def test_the_memory_limit_and_the_disk(tmp_path):
    sql = ("SELECT count(*) n FROM (SELECT DISTINCT value * 7919 % 1000003 AS x, 'some text ' || value"
           " FROM generate_series(1, 1000000))")
    small = {"memory_bytes": 32 * 1024**2, "threads": 2}
    with pytest.raises(da.MemoryLimitError):
        list(da.Engine(**small).session([]).query(sql))
    roomy = da.Engine(**small, spill_dir=tmp_path, spill_bytes=1024**3)
    assert pa.table(roomy.session([]).query(sql))["n"].to_pylist() == [1000000]


def test_a_query_can_be_cancelled_while_other_threads_run(engine):
    cancel = da.CancelHandle()
    failed = []

    def run():
        try:
            list(engine.session([]).query(SLOW, cancel=cancel))
        except da.AnalyticsError as e:
            failed.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    # This thread keeps running, so the wait does not hold Python's lock.
    end = time.monotonic() + 20
    while not engine.active_queries and time.monotonic() < end:
        time.sleep(0.01)
    cancel.cancel()
    thread.join(20)
    assert not thread.is_alive() and isinstance(failed[0], da.CancelledError)


def test_dropped_rows_stop_their_query(engine):
    session = engine.session([])
    rows = session.query("SELECT * FROM generate_series(1, 1000000000)")
    next(rows)
    rows.close()
    until_idle(engine)
    rows = session.query("SELECT * FROM generate_series(1, 1000000000)")
    stream = pa.RecordBatchReader.from_stream(rows)
    stream.read_next_batch()
    del rows, stream
    gc.collect()
    until_idle(engine)


def test_many_threads_at_once(engine):
    wrong = []

    def ask(n):
        session = engine.session(["orders"])
        for _ in range(25):
            got = pa.table(session.query(f"SELECT count(*) c FROM orders WHERE id < {n}"))
            if got["c"].to_pylist() != [n]:
                wrong.append(got)

    threads = [threading.Thread(target=ask, args=(n,)) for n in range(1, 13)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not wrong and not any(t.is_alive() for t in threads)
    until_idle(engine)


def test_data_outlives_the_engine(data):
    engine = da.Engine()
    engine.register_parquet("orders", data / "orders")
    rows = engine.session(["orders"]).query("SELECT id FROM orders ORDER BY id")
    del engine
    gc.collect()
    assert pa.table(rows)["id"].to_pylist() == list(range(30))


def test_views_open_nothing(engine):
    engine.register_view("cities", "SELECT city, count(*) AS n FROM orders GROUP BY city")
    engine.register_view("top", "SELECT city FROM cities WHERE city = 'Pune'")
    everything = engine.session(["orders", "cities", "top"])
    assert pa.table(everything.query("SELECT * FROM top")).to_pylist() == [{"city": "Pune"}]
    for tables in ["top"], ["top", "cities"], ["top", "orders"]:
        with pytest.raises(da.SqlError, match="not found"):
            engine.session(tables).query("SELECT * FROM top")
    with pytest.raises(da.RefusedError):
        engine.register_view("x", "DROP TABLE orders")
    with pytest.raises(da.SetupError, match="reads"):
        engine.deregister("orders")
    assert engine.deregister("top") and engine.deregister("cities") and engine.deregister("orders")


LIVE = pa.schema([("id", pa.int64()), ("city", pa.string()), ("amount", pa.float64())])


def live(engine, asked, rows=30, name="live"):
    def open_rows(columns, conditions):
        asked.append((columns, conditions))
        batches = (orders(i, min(i + 7, rows)).select(columns).combine_chunks().to_batches()[0]
                   for i in range(0, rows, 7))
        schema = pa.schema([LIVE.field(c) for c in columns])
        return pa.RecordBatchReader.from_batches(schema, batches)

    engine.register_rows(name, LIVE, open_rows)


def test_rows_from_python(engine):
    asked = []
    live(engine, asked)
    session = engine.session(["live", "orders"])
    got = pa.table(session.query("SELECT city, sum(id) s FROM live WHERE 3 <= id AND id < 20"
                                 " GROUP BY city ORDER BY city NULLS LAST"))
    assert got["s"].to_pylist() == [69, 63, 55]
    [(columns, conditions)] = asked
    assert sorted(columns) == ["city", "id"]
    assert sorted(conditions) == [("id", "<", 20), ("id", ">=", 3)]
    both = session.query("SELECT count(*) n FROM live JOIN orders USING (id, amount) JOIN live l USING (id)")
    assert pa.table(both)["n"].to_pylist() == [30]
    with pytest.raises(da.SqlError):
        engine.session(["orders"]).query("SELECT * FROM live")
    with pytest.raises(TypeError):
        engine.register_rows("x", LIVE, 1)


def test_rows_from_python_that_fail(engine, caplog):
    def refuses(columns, conditions):
        raise RuntimeError("hunter2")

    def breaks(columns, conditions):
        def batches():
            yield orders(0, 5).select(columns).to_batches()[0]
            raise RuntimeError("hunter2")
        return pa.RecordBatchReader.from_batches(
            pa.schema([LIVE.field(c) for c in columns]), batches())

    engine.register_rows("a", LIVE, refuses)
    engine.register_rows("b", LIVE, breaks)
    engine.register_rows("c", LIVE, lambda columns, conditions: None)
    engine.register_rows("d", LIVE, lambda columns, conditions: orders(0, 5).select(["city"]))
    for name in "abcd":
        caplog.clear()
        with caplog.at_level(logging.ERROR), pytest.raises(da.StorageError) as e:
            list(engine.session([name]).query(f"SELECT id FROM {name}"))
        assert "hunter2" not in str(e.value)
        if name in "ab":
            assert "hunter2" in caplog.text
    until_idle(engine)


def test_a_reader_that_keeps_pythons_lock_gets_python_rows(engine):
    """Such a reader would wait for the engine, and the engine for the lock."""
    live(engine, [], rows=100_000)
    capsule = engine.session(["live"]).query("SELECT id FROM live").__arrow_c_stream__()
    pointer = ctypes.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    stream = pointer(capsule, b"arrow_array_stream")
    # The second of the functions at the start of the C struct is get_next.
    get_next = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(
        ctypes.cast(stream, ctypes.POINTER(ctypes.c_void_p))[1])
    array = (ctypes.c_int64 * 10)()
    assert get_next(stream, array) == 0
    assert array[0] > 0  # rows in the first batch
    release = ctypes.PYFUNCTYPE(None, ctypes.c_void_p)(
        ctypes.cast(array, ctypes.POINTER(ctypes.c_void_p))[8])
    release(ctypes.addressof(array))


def test_python_rows_with_many_threads(engine):
    live(engine, [], rows=5000)
    engine.register_view("v", "SELECT a.id FROM live a JOIN live b USING (id)")
    wrong = []

    def ask():
        session = engine.session(["live", "v"])
        for _ in range(10):
            if pa.table(session.query("SELECT count(*) n FROM v"))["n"].to_pylist() != [5000]:
                wrong.append(1)

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not wrong and not any(t.is_alive() for t in threads)
    # Rows that were not read to the end are let go.
    rows = engine.session(["live"]).query("SELECT * FROM live")
    next(rows)
    del rows
    until_idle(engine)


def test_another_default_schema(data):
    engine = da.Engine(schema="main")
    engine.register_parquet("orders", data / "orders")
    engine.register_parquet("other.orders", data / "secret.parquet")
    assert engine.tables == ["main.orders", "other.orders"]
    session = engine.session(["orders"])
    assert session.tables == ["main.orders"]
    got = session.query("SELECT (SELECT count(*) FROM orders) a, (SELECT count(*) FROM main.orders) b")
    assert pa.table(got).to_pylist() == [{"a": 30, "b": 30}]
    with pytest.raises(da.SetupError):
        da.Engine(schema="a.b")


def test_a_plan_as_text(engine):
    plan = pa.table(engine.session(["orders"]).explain("SELECT id FROM orders WHERE id > 1 + 1"))
    assert plan.schema.names == ["plan"]
    assert "TableScan" in plan["plan"][-1].as_py()
    with pytest.raises(da.RefusedError):
        engine.session(["orders"]).explain("EXPLAIN SELECT 1")
    with pytest.raises(da.SqlError):
        engine.session(["orders"]).explain("SELECT * FROM secret")


def test_a_join_larger_than_the_memory(tmp_path):
    side = "(SELECT value v, 'some text that is long enough to need room ' || value s FROM generate_series(1, 300000))"
    sql = f"SELECT count(*) n, count(DISTINCT length(a.s || b.s)) l FROM {side} a JOIN {side} b ON a.v = b.v"
    small = {"memory_bytes": 24 * 1024**2, "threads": 2}
    with pytest.raises(da.MemoryLimitError):
        list(da.Engine(**small).session([]).query(sql))
    little = da.Engine(**small, spill_dir=tmp_path, spill_bytes=1024**2)
    with pytest.raises(da.DiskLimitError):
        list(little.session([]).query(sql))
    roomy = da.Engine(**small, spill_dir=tmp_path, spill_bytes=1024**3)
    assert pa.table(roomy.session([]).query(sql)).to_pylist() == [{"n": 300000, "l": 6}]


# ------------------------------------------------------------ time series

GUIDE = Path(__file__).parents[3] / "docs" / "TIME_FUNCTIONS.md"
EXAMPLES = re.findall(r"```sql\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)


@pytest.fixture
def market():
    def at(second):
        return datetime(2024, 1, 2, 9) + timedelta(seconds=second)

    ticks = pa.table({
        "symbol": ["INFY", "INFY", "INFY", "INFY", "TCS"],
        "time": pa.array([at(0), at(30), at(30), at(200), at(70)], pa.timestamp("us")),
        "price": [100.0, 104.0, 102.0, 98.0, 50.0],
        "size": [10, 20, 10, 40, 5],
    })
    quotes = pa.table({
        "symbol": ["INFY", "INFY", "INFY", "TCS"],
        "time": pa.array([at(29), at(29), at(201), at(71)], pa.timestamp("us")),
        "bid": [101.0, 101.5, 97.0, 49.0],
        "seq": [2, 1, 3, 4],
    })
    engine = da.Engine(threads=2)
    for name, table in (("ticks", ticks), ("quotes", quotes)):
        engine.register_rows(
            name, table.schema, lambda columns, _, t=table: t.select(columns).to_reader())
    return engine.session(["ticks", "quotes"])


def test_the_examples_of_the_guide_run(market):
    found = [pa.table(market.query(sql)).to_pylist() for sql in EXAMPLES]
    assert len(found) == 10 and all(found)

    def column(name, rows):
        return [row[name] for row in rows]

    buckets, _, filled, asof, second, nearest, one_each, bars, ends, changes = found
    assert column("price", buckets) == [101.0, 50.0]
    infy = [row for row in filled if row["symbol"] == "INFY"]
    assert len(filled) == 20 and len(infy) == 10
    assert column("price", infy)[:5] == [102.0, None, None, 98.0, None]
    assert column("carried", infy)[:5] == [102.0, 102.0, 102.0, 98.0, 98.0]
    assert column("line", infy)[1] == pytest.approx(102 - 4 / 3)
    assert column("line", infy)[4] is None
    assert column("bid", asof)[0] is None and column("bid", asof)[4] is None
    assert column("bid", second)[3:] == [None, None]
    assert column("bid", nearest)[3:] == [97.0, 49.0]
    assert column("bid", one_each) == [None, 101.0, 101.0, 101.0, None]
    assert list(bars[0].values())[2:] == [100.0, 104.0, 98.0, 98.0, 80.0, 100.25]
    assert column("open", ends) == [100.0, 50.0] and column("close", ends) == [98.0, 50.0]
    assert column("change", changes)[0] is None and column("below_peak", changes)[0] == 0


def test_too_many_empty_buckets_are_refused(market):
    sql = """SELECT time_bucket_gapfill('1 second', time, TIMESTAMP '1990-01-01',
             TIMESTAMP '2030-01-01') AS b, count(*) FROM ticks GROUP BY b"""
    with pytest.raises(pa.ArrowInvalid, match="more than 1000000 rows"):
        pa.table(market.query(sql))
