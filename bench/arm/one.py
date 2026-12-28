"""One engine, one question, in a process of its own: python one.py ENGINE QUESTION ROWS"""
import json, sys, time, statistics
name, what, rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = f"SELECT md5(cast(value AS text)) AS k FROM generate_series(1, {rows})"
SQL = {"texts": f"SELECT max(length(k)) FROM ({T}) AS t",
       "group": f"SELECT count(*) FROM (SELECT k, count(*) n FROM ({T}) AS t GROUP BY 1) AS g",
       "distinct": f"SELECT count(*) FROM (SELECT DISTINCT k FROM ({T}) AS t) AS g",
       "short": f"SELECT count(*) FROM (SELECT k, count(*) n FROM (SELECT cast(value AS text) k FROM generate_series(1, {rows})) AS t GROUP BY 1) AS g",
       "numbers": f"SELECT count(*) FROM (SELECT k, count(*) n FROM (SELECT value * 7 k FROM generate_series(1, {rows})) AS t GROUP BY 1) AS g",
       "half": f"SELECT count(*) FROM (SELECT k, count(*) n FROM (SELECT md5(cast(value / 2 AS text)) k FROM generate_series(1, {rows})) AS t GROUP BY 1) AS g"}[what]
if name == "duxxdb":
    import duxxdb_analytics as d, pyarrow as pa
    e = d.Engine(schema="main", threads=4, memory_bytes=1 << 30, seconds=None, spill_dir="/tmp", spill_bytes=8 << 30)
    ask = lambda: pa.table(e.session([]).query(SQL))
else:
    from datafusion import SessionContext, SessionConfig, RuntimeEnvBuilder
    ask = lambda: SessionContext(SessionConfig().with_target_partitions(4), RuntimeEnvBuilder().with_fair_spill_pool(1 << 30)).sql(SQL).to_arrow_table()
ask(); took = []
c, a = time.process_time(), time.perf_counter()
while time.perf_counter() - a < 4 or len(took) < 5:
    t = time.perf_counter(); ask(); took.append(time.perf_counter() - t)
cores = (time.process_time() - c) / (time.perf_counter() - a)
import resource
r = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps({"q": what, "ms": round(statistics.median(took) * 1000), "cores": round(cores, 1), "sys_share": round(r.ru_stime / (r.ru_stime + r.ru_utime), 2), "faults_per_run": r.ru_minflt // (len(took) + 1), "peak_mb": r.ru_maxrss // 1024}))
