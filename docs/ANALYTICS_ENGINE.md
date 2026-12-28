# Analytics engine (experimental)

`duxx-analytics` is a read-only SQL engine that a Rust program can embed. It
queries Parquet files and rows that the program hands over, and its SQL can call DuxxDB's hybrid search and join the
result with those files:

```sql
SELECT o.city, count(*) AS complaints, sum(o.amount) AS value
FROM search('memories', 'refund for a late parcel', 100) AS m
JOIN orders AS o ON o.memory_id = m.id
GROUP BY o.city
ORDER BY value DESC;
```

The memory store does not change. RESP, gRPC, MCP and the `duxxdb`
packages have no SQL command, and the servers do not contain it.
The API may change in any release.

## Try it

```bash
cargo run -p duxx-analytics --example query
cargo run -p duxx-analytics --example query -- "SELECT count(*) FROM data" my.parquet
```

The [crate documentation](../crates/duxx-analytics/src/lib.rs) shows the Rust API.

There is a [Python package](../bindings/python-analytics/README.md) too. It is not
on PyPI, and cannot search memories yet.

## What comes from DataFusion and what is ours

[Apache DataFusion](https://datafusion.apache.org) 56 does the SQL parsing,
planning, optimising, Parquet reading, sorting, grouping and joining, on Apache
Arrow 60, the version DuxxDB already used. Writing those from zero would take
years and gain nothing at the start.

This crate adds:

| Part | What it does |
|---|---|
| `Engine`, `Session`, `Query` | The API. Queries run on the engine's own threads and arrive as a stream of Arrow record batches. |
| `search(source, text, k [, vector])` | Runs `MemoryStore` recall inside a query. |
| `AccessPolicy` | The host decides, per session, which names exist. |
| Statement check | Lets reading through and refuses the rest. |
| Table stores | Give a query access to registered files and to no others. |
| Exact file lists | Read one version of a Delta Lake or Iceberg table, from the list of files its format gives. |
| Views | Named queries that open nothing to a session that could not read their tables. |
| Rows not in files | Read from the host during the query, only the columns that are needed. |
| Floating point columns | Keep "not a number" where DataFusion loses it. See below. |
| Limits | Memory, threads, queries at once, time, search size, disk use, and cancelling. |

No DataFusion type appears in the public API, so parts below it can be replaced
without breaking callers. Arrow types do appear.

## Search

`search` returns one row per hit:

| Column | Type | |
|---|---|---|
| `rank` | `Int64` | 1 for the best hit |
| `id` | `UInt64` | |
| `score` | `Float32` | The score `MemoryStore::recall` gives |
| `key`, `text` | `Utf8` | |
| `kind`, `provenance` | `Utf8` | May be null |
| `tags` | `List<Utf8>` | |
| `importance` | `Float32` | As stored, not decayed |
| `created_at`, `last_recalled_at` | `Timestamp`, UTC | Null when not known or never |
| `access_count` | `UInt64` | |

- Ids, scores and order are those of `MemoryStore::recall` for the same key,
  text, vector and `k`. SQL results have no order of their own, so use
  `ORDER BY rank`.
- A `WHERE` on the result filters the `k` hits. It does not look for more.
- All arguments must be constants. Without a vector, the function the host
  registered with the source embeds the text.
- Searching from SQL does not count as a use of the memory, so it does not
  change what the store keeps.

## Tables

`Engine::register_parquet` takes a file or a folder. For a folder, files that
come later are read too. `Engine::register_parquet_files` takes a folder, the
names of files in it and the columns. It reads those files and no others, and
fails when one is missing. That is enough to read one version of a Delta Lake or
Iceberg table, unless the table has partitions or marks deleted rows outside its
data files. The engine cannot see that, so the caller must check.

**Not a number.** Parquet files keep the lowest and highest value of each column,
and for floating point columns these leave out NaN. DataFusion 56 trusts them:
a file with 1.5, NaN and 1.5 comes back as 1.5 three times, and `x > 1.5` skips
it although NaN counts as higher than every number. This engine does not use
those values for floating point columns (`src/parquet.rs`). The price is that a
condition on such a column no longer skips parts of files.

**Rows that are not in files**, such as those of an operational database, come
from the host: `Engine::register_rows` takes the columns and a `RowSource`. For
each scan, the engine calls it on a thread where blocking is fine and reads one
batch at a time.

- The source is told which columns are needed, and those conditions that compare
  a whole-number column with a constant, so that it can use an index. The engine
  checks the conditions again, so a source may ignore them.
- A batch counts towards the memory limit while it is worked on. A batch with
  other columns or types than announced ends the query.
- A query that names the table twice reads it twice. If both must see the same
  moment, the source has to see to it.
- The engine knows nothing about the size of such a table, so it may pick a worse
  order for joins.

**Views.** `Engine::register_view` gives a query a name. The query is planned at
once, over the tables that exist at that moment, and becomes part of each query
that uses it.

- A session can read a view only if its policy allows the view **and** every
  table and view below it. Otherwise the view does not exist for it.
- What a view reads cannot be removed before the view.
- A view cannot use `search` or `information_schema`, whose answers depend on
  who asks.
- `now()` and `random()` in a view are worked out for each query. In the
  arguments of a table function, such as `generate_series`, they are worked out
  once, when the view is registered.

**Names without a schema** are in `public`, or in the schema given to
`Engine::with_schema`. Access policies always see the full name. `AllowList` does
not know the engine, so it puts names without a schema in `public`;
`Engine::name` gives the full one.

**Plans.** `Session::explain` returns how the engine understands a query, as rows
of text, without running it. It shows tables and columns but no files. SQL's own
`EXPLAIN` also shows how the work is split up.

## Time series

There are functions for time buckets, empty buckets, price bars, returns and
drawdown, and `ASOF JOIN` matches rows by time. They are described in
[TIME_FUNCTIONS.md](TIME_FUNCTIONS.md).

## Access

A session has an `AccessPolicy` and an agent key. The host sets both; SQL has no
way to change them.

- Every table and search source is looked up through the policy. Only
  `Ok(true)` lets a name through. An error counts as a refusal, and a session
  without an agent key cannot search.
- A refused name behaves as if it were never registered. It gives the same
  "not found" error and does not appear in `information_schema`, `SHOW` or
  `EXPLAIN`.
- Names ignore case, and two names that differ only in case cannot both be
  registered.
- Search is always scoped to the agent key. There is no way to ask for all
  keys. A Parquet table that holds memories, such as a `duxx-export` file, is an
  ordinary table: the agent key does **not** filter it.
- Rules cover whole tables. There are none for rows or columns.
- `information_schema` has `tables`, `columns` and `schemata` only. The tables
  about settings and functions are left out.

## What SQL cannot do

Allowed: queries, `EXPLAIN`, `DESCRIBE`, `SHOW TABLES` and `SHOW COLUMNS`. One
statement per call. Everything else is refused, by several independent steps:

1. The parsed statement must be on a list of allowed kinds.
2. Each node of the plan must be too. This catches `SELECT ... INTO`. The list
   has no default case, so a DataFusion upgrade that adds a node does not
   compile until someone decides about it.
3. The DataFusion entry points that carry out `CREATE` or `SET` are never called.
4. There is no store for the local disk. Each table has its own, which reads
   that table's file or folder and refuses writes.

Errors shown to the caller hold no host paths and no text from the storage or
embedding layers. Those details go to the `tracing` log.

## Limits

| Limit | Default | Notes |
|---|---|---|
| Memory | 1 GiB | Shared by all queries of an engine. |
| Threads | up to 4 | For computing. The same number again waits on files and searches. |
| Queries at once | 16 | More wait their turn, first come, first served. Waiting counts towards the time limit. |
| Time | 30 s | From the call to the last row read. |
| `k` in `search` | 1000 | |
| SQL text | 256 KiB, 2,000 words and operators | Fixed. Values in lists do not count. Deeper statements could overflow the stack and end the process. |
| Views | count with the statement | Their words and operators count towards the 2,000. A query may have 5,000 steps once every view and `WITH` is written out where it is used. |
| Disk for temporary files | none | Large sorts and groupings fail unless the host names a folder and a size. A query that needs more than that size ends with an error of its own. |

What these do not cover:

- **The memory limit is close, not exact.** It leaves out file buffers, the
  cache of file footers, rows already handed to the caller, and results under
  256 KiB. The test below allows 16 MiB on top of a 16 MiB limit. If untrusted
  people write the SQL, also run the engine in a process with a memory limit set
  by the operating system.
- Cancelling and the time limit answer the caller at once. The work behind them
  ends at its next pause, normally soon after. Some things have no pause and run
  to their end, with the result dropped: a search or embedding call that has
  started, fetching one batch from a host's own rows, and planning. Planning is short for ordinary SQL, but a statement
  close to the size limit can keep one thread busy for seconds.
- The limits belong to the engine, not to a session. One caller can take every
  place, or all the memory. A host with callers that must not affect each other
  should give each its own engine or limit them itself.
- A query keeps its place until its rows are read or it is dropped. A caller that
  holds as many unfinished results as the limit allows, and then asks for
  another, waits for itself until the time limit ends it.
- The number of queries that may wait is not limited.

### How memory is shared

With a disk, sorts and groupings get equal shares of at most three quarters of
the memory, and move the rest to the disk. One quarter is always left for steps
that cannot do that, such as functions (`src/pool.rs`). Merging sorted files gets
half at most. Without a disk, whoever asks first gets it.

A grouping that needs more than its share may borrow what idle steps are not
using, if each of those would still find its share. This comes out of the quarter
that is left for others, so nobody borrows while a query runs with a large sort,
a join or a window.

### How memory is counted

DataFusion counts what sorting, grouping and joining hold, but not what an
expression builds: on its own, it runs `repeat('x', 1000000000)` under any
limit. The engine adds three checks (`src/memory.rs`):

1. **Functions and `||`.** The most memory a call can need is worked out before
   it runs. If that is a lot, the call runs on fewer rows at a time. If one row
   alone does not fit, the query fails. Results over 256 KiB count towards the
   limit until they are freed.
2. **Literals** must fit when repeated for a batch of 8,192 rows.
3. **Values that a step can copy into many rows**, as joins, windows, `unnest`
   and scalar subqueries do, must fit in the same way.

`tests/memory.rs` runs 34 greedy queries under a 16 MiB limit and measures what
the process really allocates. In debug builds every function result is also
compared with its estimate, and a unit test fails when a DataFusion upgrade adds
a function that nobody has looked at.

This has a price:

- With the default limit, a literal over 128 KiB is refused, and so is a value
  over 128 KiB that enters a join, even if few rows come out. Text read from
  Parquet is shared instead of copied, so it is exempt. A higher memory limit
  raises this in proportion.
- Estimates assume the worst, so a call on a very large value can be refused
  although its result would have fitted. For example, `replace` allows for a
  match at every byte.
- A large function result that is then sorted or grouped counts twice.

Other limits of this version:

- Files must be local Parquet. Columns are fixed when a table is registered.
- A join first keeps one side in memory. When that does not fit and the disk may
  be used, the query begins again and joins by sorting, on fewer threads if the
  memory is small. That is slower, and both tries count towards the time limit.
  It does not happen once rows were handed out, for joins without an equality,
  or for some forms of `NOT IN`: those fail with `MemoryLimit`.
- Folder names like `year=2026` do not become columns.
- Links inside a registered folder are followed.
- The crate needs Rust 1.95, because DataFusion 56 does. The rest of the workspace is unaffected.

## What our layer costs

`cargo bench -p duxx-analytics --bench overhead` runs the same SQL through this
engine and through plain DataFusion, in turns, with the same number of threads,
and prints medians.

Measured on 2026-12-25 on a laptop with an Intel Core i7-1360P and 16 GB of
memory, Windows 11, Rust 1.99.1 (GNU), 4 threads. Data: one Parquet file of
3,000,000 rows and 5 columns, 64 MB, read from the disk cache. The build had
link-time optimisation off and 16 codegen units, to save memory, for both sides.
Other programs were open, and the laptop slowed down at times, so some runs
were repeated: these are the first two in which plain DataFusion took under
100 ms for the join and under 115 ms for the text functions. "Added" is given
for both:

| Query | Plain DataFusion | This engine | Added, run 1 | Added, run 2 |
|---|---|---|---|---|
| `SELECT 1` (fixed cost) | 0.170 ms | 0.299 ms | +0.129 ms | +0.065 ms |
| `count(*)`, answered from metadata | 0.656 ms | 0.724 ms | +0.068 ms | +0.078 ms |
| Filter and sum | 21.576 ms | 21.446 ms | -0.130 ms | -1.098 ms |
| Group into 50 | 22.589 ms | 23.169 ms | +0.580 ms | +0.916 ms |
| Group into many, top 10 | 87.999 ms | 86.679 ms | -1.320 ms | -2.902 ms |
| Join with itself | 90.166 ms | 98.046 ms | +7.879 ms | +5.460 ms |
| Text functions on each row | 113.359 ms | 119.446 ms | +6.086 ms | -2.865 ms |
| Return about 490,000 rows | 24.691 ms | 24.391 ms | -0.300 ms | -0.369 ms |

(The two time columns are from run 1.) So the layer adds about 0.1 ms to each
query, and 6 to 9% to the join. In the six runs that were too slow to use, the
join ranged from 1% faster to 9% slower. The query made of text functions was 5%
slower and 3% faster in the two runs shown, and up to 8% slower in the others.
On the remaining queries the difference is within the noise.

The same benchmark compares `search('m', 'note 42 blue', 10)` over 20,000
memories of 64 dimensions with calling the store from Rust: 0.522 ms directly
and 1.359 ms through SQL. SQL adds 0.8 ms, for planning the statement and moving
the rows.

## Next steps

Roughly in this order. Each should come with tests and measurements.

1. **Tables with history**: Delta Lake or Iceberg. The `deltalake` crate
   currently works with DataFusion 55, so for now the caller reads the list of
   files and passes it on.
2. **Object storage** (S3 and compatible), through the same per-table stores.
3. **Filters inside search**: pass `WHERE kind = ...` to the store's own filter
   so that `k` counts matching rows.
4. **Writes**: only together with a table format that makes them atomic.
5. **Our own operators**, one at a time, where a benchmark shows DataFusion's is
   the bottleneck and ours is faster.
6. **Several computers**: last. One machine goes a long way, and this needs the
   table format first.
