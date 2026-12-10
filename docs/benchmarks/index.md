# Benchmarks

This page explains what DuxxDB's benchmarks measure, how to run them, and
how far the published numbers can be trusted. There are two suites:

- **Criterion micro-benchmarks** in `crates/duxx-bench`, for tracking
  regressions in single components on one machine.
- **A comparative harness** in `bench/comparative`, for retrieval quality,
  latency and concurrent throughput against Redis Stack, Qdrant and
  pgvector.

The project does not publish a headline speed-up claim. A number is only
meaningful together with its hardware, dataset, configuration and the
configuration of anything it is compared against. Run the suites on your
own hardware before you rely on any figure.

## Published numbers

### Micro-benchmark: hybrid recall latency (indicative)

The README lists these results for the `recall` Criterion group:

| Corpus | Median recall latency | Implied single-thread rate |
|---:|---:|---:|
| 100 memories | 123 µs | about 8,100 per second |
| 1,000 memories | 166 µs | about 6,000 per second |
| 10,000 memories | 373 µs | about 2,700 per second |

What these numbers are:

| Item | Value |
|---|---|
| What was measured | Wall-clock time of one `MemoryStore::recall` call: hybrid recall (HNSW vector search plus BM25 text search, fused), `k = 10`, query `"refund delivery issue"` |
| Dataset | Synthetic memories generated from a fixed list of topic phrases, 100 / 1,000 / 10,000 rows |
| Embedder | `hash:32`, a deterministic 32-dimension test embedder; embedding time is not part of the measurement |
| Storage | In-memory `MemoryStore` (no disk, no network, no RESP parsing) |
| Concurrency | One thread |
| Source | `crates/duxx-bench/benches/recall.rs`, first added to the README in May 2026 |

Limits:

- **No hardware is recorded** for these numbers, so they are indicative
  only. Do not compare them with numbers from other systems.
- They exclude network round trips, protocol parsing, authentication,
  persistence and embedding, all of which a real request pays.
- 32-dimension vectors are much cheaper than the 768 to 3072 dimensions
  of production embedding models.
- The "throughput" is `1 / median latency` on one thread, not a measured
  concurrent throughput.

### Comparative results

No comparative results are published in the repository yet. The harness
is ready to run (see below); publish results together with the JSON report
it writes, which records the machine.

## Running the micro-benchmarks

```bash
cargo bench -p duxx-bench
```

Criterion writes HTML reports under `target/criterion/`. The bench file
contains these groups:

| Group | What it measures |
|---|---|
| `recall` | Hybrid recall, `k = 10`, on 100 / 1,000 / 10,000 memories |
| `insert` | One `remember` into an empty store (text-index commit plus HNSW insert) |
| `bulk_insert` | Ingesting 100 and 1,000 memories, one `remember` at a time compared with the batch API |
| `recall_after_churn` | Recall on a 10,000-memory store after about half the rows are deleted, before and after compaction |
| `recall_filtered` | Recall on 5,000 memories, unfiltered and with a structured filter |

Use these for before-and-after comparisons on the same machine. The
contribution guide asks that changes do not regress them by more than
5 percent.

To run one group: `cargo bench -p duxx-bench -- recall`.

Some APIs these groups use, such as batch insert and metadata filters,
are new in 0.5.0, so run them from v0.5.0 or later.

To compare the two vector indexes (see
[Vector index](../concepts/hybrid-recall.md#vector-index)) on your own
text, run the `vector_compare` example once per kind:

```bash
cargo run --release -p duxx-index --example vector_compare -- <corpus> <hnsw|compact> [dim]
```

`<corpus>.docs` and `<corpus>.queries` hold length-prefixed UTF-8
strings (a little-endian `u32` length, then the bytes). It embeds every
text with the `hash` embedder and reports build speed, recall against
exact `f32` cosine, search latency and, on Linux, the resident memory
the index adds.

## The comparative harness

`bench/comparative/bench.py` compares DuxxDB with other systems on the same
data. It is driven by `run.sh` (Linux, macOS) or `run.ps1` (Windows).

### What it measures

| Axis | Metric | How |
|---|---|---|
| Quality | `recall@k`, `nDCG@k` | Against an exact cosine top-100 computed by brute force |
| Single-client latency | insert and recall p50 / p95 / p99, in microseconds | Per-operation wall clock |
| Throughput under load | achieved QPS, recall p95 / p99 | N concurrent clients for a fixed duration; network backends only |
| Load | inserts per second, total load time | Full-corpus ingest |

### Dataset

The corpus is synthetic: a Gaussian mixture with `max(8, N/500)` centroids,
points scattered around them (noise 0.35) and normalised to unit length.
Queries are corpus points perturbed by noise 0.15. Uniform random vectors
are avoided because they have no meaningful nearest neighbours. Every
backend gets the same corpus and queries (seed 42).

### Backends

| Name | What runs |
|---|---|
| `reference` | Brute-force exact search in NumPy. Must score `recall@k = 1.0`; if not, the run is invalid |
| DuxxDB embedded | The `duxxdb` Python package, opened on disk (`open_at`), in process |
| DuxxDB gRPC | `duxx-grpc` with `--storage dir:`, over the network |
| Redis Stack | `redis/redis-stack:7.4.0-v0` |
| Qdrant | `qdrant/qdrant:v1.13.0` |
| pgvector | `pgvector/pgvector:pg16` |

The peer versions are pinned in `bench/comparative/docker-compose.yml`.

### Fairness rules

- **Disk-backed against disk-backed.** DuxxDB runs with durable storage,
  as do the peers.
- **Each system in its native query mode.** DuxxDB uses hybrid recall
  (vector plus BM25, fused). Ground truth is pure cosine, so this can only
  understate DuxxDB's vector recall; recall@10 in particular is lowered by
  the text component.
- **Throughput only over the network.** In-process backends hold the
  Python GIL, so they are reported single-client only. The concurrency
  sweep compares `duxx-grpc` with Redis, Qdrant and pgvector.
- **The machine is recorded.** The JSON report includes the Python
  version, platform, processor and CPU count.

### Run it

Quick mode needs only NumPy and the `duxxdb` Python package, and runs the
embedded backend against the reference:

```bash
cd bench/comparative
./run.sh --quick          # Windows: ./run.ps1 -Quick
```

The full suite needs Docker with Compose, a Rust toolchain (it builds and
starts `duxx-grpc`) and the Python clients `redis`, `qdrant-client`,
`psycopg2-binary` and `grpcio` (the runner installs missing ones). It starts
the peers, runs the sweep and tears everything down:

```bash
cd bench/comparative
./run.sh
./run.sh --dims 128,768,1536 -n 50000 --queries 500 --concurrency 1,8,32 --duration 10
```

| Option | Default | Meaning |
|---|---|---|
| `--dims` | `128` | Comma-separated embedding dimensions; use `768,1536` to resemble real models |
| `-n` | `5000` | Corpus size |
| `-q`, `--queries` | `200` | Number of queries |
| `--k` | `1,10` | Cut-offs for recall and nDCG |
| `--concurrency` | `1,8,32` | Client counts for the throughput sweep |
| `--duration` | `5` | Seconds per concurrency level |
| `--backend` | `all` | Comma-separated list, or `all` / `quick` |
| `--out` | none | Path for the full JSON report |

### Reading the output

- Check that `reference` scores `recall@k = 1.0` before reading anything
  else.
- Latency is single-client unless it comes from the concurrency table.
- QPS is achieved throughput over the measured window, not a ceiling.
- The harness runs everything on one host, so the database and the
  clients compete for CPU. Results reflect that host, not a dedicated
  server.
- Synthetic vectors say nothing about how well a given embedding model
  finds relevant documents for your queries. For that, evaluate with your
  own data.

When you share results, attach the JSON report.

## See also

- [Hybrid recall](../concepts/hybrid-recall.md) for how fusion works.
- [Architecture](../concepts/architecture.md) for where time goes in a
  request.
