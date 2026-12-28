"""Old and new wheel, turn about, same machine: python pairs.py ROUNDS OLD_PYTHON NEW_PYTHON"""
import json, os, statistics, subprocess, sys
T = lambda n, o="": f"(SELECT md5(cast(value{o} AS text)) AS k, value AS v FROM generate_series(1,{n}))"
G = lambda n, o="": f"SELECT k, count(*) n FROM {T(n, o)} t GROUP BY 1"
Q = {
    "group 1M texts": (f"SELECT count(*) FROM ({G(1000000)}) g", 1024),
    "group 2M texts": (f"SELECT count(*) FROM ({G(2000000)}) g", 1024),
    "group 3M texts": (f"SELECT count(*) FROM ({G(3000000)}) g", 1024),
    "group 4M texts": (f"SELECT count(*) FROM ({G(4000000)}) g", 1024),
    "group 8M texts": (f"SELECT count(*) FROM ({G(8000000)}) g", 1024),
    "group 4M numbers": ("SELECT count(*) FROM (SELECT v*7 k, count(*) n FROM (SELECT value v FROM generate_series(1,4000000)) t GROUP BY 1) g", 1024),
    "group then sort": (f"SELECT max(r) FROM (SELECT k, row_number() OVER (ORDER BY n,k) r FROM ({G(2000000)}) g) h", 512),
    "group twice": (f"SELECT count(*) FROM (SELECT n, substr(k,1,6) s, count(*) FROM ({G(2000000)}) g GROUP BY 1,2) h", 512),
    "two groups joined": (f"SELECT count(*) FROM ({G(1500000)}) a JOIN ({G(1500000, '+5')}) b ON a.k = b.k", 512),
    "sort 3M texts": (f"SELECT count(*) FROM (SELECT k, row_number() OVER (ORDER BY k) r FROM {T(3000000)} t) q WHERE r%2=0", 512),
    "three groups at once": (" UNION ALL ".join(f"SELECT count(*) FROM ({G(1000000, '+' + str(i))}) g{i}" for i in range(3)), 512),
}
if sys.argv[1] == "one":
    import resource, threading, time, tempfile, pyarrow as pa, duxxdb_analytics as d
    sql, mb = Q[sys.argv[2]]
    e = d.Engine(schema="main", threads=4, memory_bytes=mb << 20, seconds=60, spill_dir=tempfile.mkdtemp(), spill_bytes=8 << 30)
    ask = lambda: sorted(map(str, pa.table(e.session([]).query(sql)).to_pylist()))
    a = ask(); took = []
    while len(took) < 4 or sum(took) < 2:
        t = time.perf_counter(); assert ask() == a; took.append(time.perf_counter() - t)
    r = resource.getrusage(resource.RUSAGE_SELF)
    print(json.dumps([statistics.median(took) * 1000, r.ru_maxrss // 1024, r.ru_oublock // 2048 // (len(took) + 1), a])); sys.exit()
rounds, old, new = int(sys.argv[1]), sys.argv[2], sys.argv[3]
for q in Q:
    got = {"old": [], "new": []}
    for n in range(rounds):
        for name, py in [("old", old), ("new", new)][:: 1 if n % 2 else -1]:
            p = subprocess.run([py, __file__, "one", q], capture_output=True, text=True)
            got[name].append(json.loads(p.stdout) if p.returncode == 0 else p.stderr[-200:])
    bad = [x for v in got.values() for x in v if isinstance(x, str)]
    if bad: print(q, "FAILED", bad); continue
    m = {k: statistics.median(x[0] for x in v) for k, v in got.items()}
    same = len({str(x[3]) for v in got.values() for x in v}) == 1
    print(f"RESULT {q:21} old {m['old']:6.0f} new {m['new']:6.0f} ms ({(m['new'] / m['old'] - 1) * 100:+4.0f}%)  peak {max(x[1] for x in got['old']):4} {max(x[1] for x in got['new']):4} MB of {Q[q][1]}  written {got['old'][0][2]:4} {got['new'][0][2]:4} MB  same {same}", flush=True)
