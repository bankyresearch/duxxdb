"""How often each query with little memory fails: python repeat.py TIMES"""
import re, sys, tempfile, time
from collections import Counter
src = open(__file__.replace("repeat.py", "pairs.py")).read()
ns = {}
exec(src[src.index("T = lambda"):src.index("if sys.argv[1]")], ns)
import duxxdb_analytics as d, pyarrow as pa
for name, (sql, mb) in ns["Q"].items():
    if mb != 512: continue
    seen, answers, start = Counter(), set(), time.time()
    for limit in (512, 384):
        for i in range(int(sys.argv[1])):
            # A new engine each time, as a first query is the one that failed.
            e = d.Engine(schema="main", threads=4, memory_bytes=limit << 20, seconds=60, spill_dir=tempfile.mkdtemp(), spill_bytes=8 << 30)
            try:
                answers.add(str(sorted(map(str, pa.table(e.session([]).query(sql)).to_pylist()))))
                seen[limit, "ok"] += 1
            except Exception as x:
                seen[limit, str(x)[:90]] += 1
    print(f"REPEAT {name:21} {dict(seen)} different answers {len(answers)} {time.time() - start:.0f} s", flush=True)
