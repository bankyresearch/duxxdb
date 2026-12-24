# Analytics engine (experimental)

`duxx-analytics` is a read-only SQL engine that a Rust program can embed. It
queries Parquet files, and its SQL can call DuxxDB's hybrid search and join the
result with those files:

```sql
SELECT o.city, count(*) AS complaints, sum(o.amount) AS value
FROM search('memories', 'refund for a late parcel', 100) AS m
JOIN orders AS o ON o.memory_id = m.id
GROUP BY o.city
ORDER BY value DESC;
```

The memory store does not change. RESP, gRPC, MCP and the bindings have no SQL
command, no other crate depends on this one, and the servers do not contain it.
The API may change in any release.

## Try it

```bash
cargo run -p duxx-analytics --example query
cargo run -p duxx-analytics --example query -- "SELECT count(*) FROM data" my.parquet
```

The [crate documentation](../crates/duxx-analytics/src/lib.rs) shows the Rust API.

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
| Limits | Memory, threads, time, search size, disk use, and cancelling. |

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
| Time | 30 s | From the call to the last row read. |
| `k` in `search` | 1000 | |
| SQL text | 256 KiB, 2,000 words and operators | Fixed. Values in lists do not count. Deeper statements could overflow the stack and end the process. |
| Disk for temporary files | none | Large sorts and groupings fail unless the host names a folder and a size. |

What these do not cover:

- **Memory is not a hard wall.** DataFusion counts what sorting, grouping and
  joining hold. It does not count file buffers, its cache of file footers, or
  the output of one expression, so `repeat('x', 1000000000)` is not stopped. If
  untrusted people write the SQL, run the engine in a process with a memory
  limit set by the operating system.
- Cancelling and the time limit answer the caller at once. The work behind them
  ends at its next pause, normally soon after. Two things have no pause and run
  to their end, with the result dropped: a search or embedding call that has
  started, and planning. Planning is short for ordinary SQL, but a statement
  close to the size limit can keep one thread busy for seconds.
- There is no limit on the number of queries running at once.

Other limits of this version:

- Local Parquet only. Columns are fixed when a table is registered.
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
Other programs were open. "Added" is given for two separate runs:

| Query | Plain DataFusion | This engine | Added, run 1 | Added, run 2 |
|---|---|---|---|---|
| `SELECT 1` (fixed cost) | 0.161 ms | 0.214 ms | +0.052 ms | +0.060 ms |
| `count(*)`, answered from metadata | 0.545 ms | 0.629 ms | +0.083 ms | +0.052 ms |
| Filter and sum | 20.784 ms | 20.789 ms | +0.005 ms | +1.855 ms |
| Group into 50 | 19.151 ms | 18.935 ms | -0.216 ms | -0.321 ms |
| Group into many, top 10 | 77.287 ms | 79.386 ms | +2.099 ms | -0.294 ms |
| Join with itself | 95.498 ms | 94.845 ms | -0.653 ms | -1.069 ms |
| Return about 490,000 rows | 25.659 ms | 25.407 ms | -0.252 ms | -0.081 ms |

(The two time columns are from run 1.) So the layer adds less than 0.1 ms to each
query. On the larger queries the difference is within the noise.

The same benchmark compares `search('m', 'note 42 blue', 10)` over 20,000
memories of 64 dimensions with calling the store from Rust: 0.630 ms directly
and 1.440 ms through SQL in run 1. SQL added 0.8 ms in run 1 and 1.3 ms in run 2,
for planning the statement and moving the rows.

## Next steps

Roughly in this order. Each should come with tests and measurements.

1. **Firmer limits**: a bound on functions that build huge values, and on
   queries running at once.
2. **Tables with history**: Delta Lake or Iceberg. The `deltalake` crate
   currently works with DataFusion 55, so this waits for a matching release or
   starts with Iceberg.
3. **A Python package**, separate from the existing one, which should not grow.
4. **Object storage** (S3 and compatible), through the same per-table stores.
5. **Filters inside search**: pass `WHERE kind = ...` to the store's own filter
   so that `k` counts matching rows.
6. **Writes**: only together with a table format that makes them atomic.
7. **Our own operators**, one at a time, where a benchmark shows DataFusion's is
   the bottleneck and ours is faster.
8. **Several computers**: last. One machine goes a long way, and this needs the
   table format first.
