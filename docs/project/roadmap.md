# Roadmap

!!! note "Plans, not commitments"
    Everything under "Planned" and "Proposed" is an intention or an open
    proposal. Items can change order, change shape or be dropped. Nothing
    here is a promised feature or date. For what is available today, see
    the [Changelog](changelog.md).

This page covers the open-source single-node engine in this repository.
Multi-tenancy, a control plane, replication and high availability are
part of the separate managed DuxxDB Cloud product and are not planned for
this repository.

## Shipped

Grouped by the internal phase names used in the legacy roadmap.

**Storage and indexes**

- BM25 full-text search with tantivy, and HNSW vector search with
  `hnsw_rs`, fused into hybrid recall.
- Durable row storage with redb behind a pluggable storage interface.
- Disk-backed text index and persisted HNSW dumps, so clean restarts skip
  the rebuild (`dir:` storage).
- Batched text-index commits.
- Graph compaction (`COMPACT`) to drop deleted rows from the indexes
  (v0.4.0).

**Agent primitives**

- Memories with importance and exponential decay, and recall re-ranked by
  decayed importance.
- Tool-call cache with exact and near-duplicate (cosine 0.95 or higher)
  hits.
- Session store with sliding TTL.
- Memory cap with eviction by lowest decayed importance
  (`--max-memories`).

**Surfaces and bindings**

- MCP stdio server (`duxx-mcp`).
- RESP server compatible with Redis clients (`duxx-server`).
- gRPC server with streaming subscribe and the standard health service
  (`duxx-grpc`).
- Python bindings (PyO3) and Node.js bindings (napi-rs).
- Built-in OpenAI and Cohere embedders.

**Reactive**

- Change events on write, `SUBSCRIBE` / `UNSUBSCRIBE` and `PSUBSCRIBE`
  over RESP with per-key channels.

**Cold tier**

- Parquet export of memories (`duxx-export`).

**Production hardening**

- Token authentication, Prometheus metrics and `/health`, gRPC health,
  graceful drain on shutdown.
- Native TLS and mutual TLS; role-based API keys (`read`, `write`,
  `admin`); JSON-lines audit log.
- RESP protocol limits, connection cap and per-connection rate cap.
- `duxx-snapshot` create / verify / restore.
- Docker image, Compose file, Kubernetes manifest, systemd unit and
  `.deb` package.

**Observability primitives (Phase 7)**

- Traces (`TRACE.*`), prompt registry (`PROMPT.*`), datasets
  (`DATASET.*`), evals (`EVAL.*`), replays (`REPLAY.*`) and cost ledger
  (`COST.*`), persisted with `--phase7-storage` since v0.2.0.

**0.4.x release line** (not yet on master)

- Lean rows (`DUXX_LEAN_ROWS=1`), faster index repair on open, and the
  Indian-script word tokenizer (`DUXX_TEXT_TOKENIZER=words`).

**On master, not yet released**

- Idempotent, batch and metadata writes; structured filters in recall;
  keyset pagination; `FORGET` family and automatic compaction;
  usage-reinforced retention; a single protocol version across surfaces;
  a comparative benchmark harness. See the
  [Changelog](changelog.md#unreleased-master).

## Proposed (open pull requests)

These are open pull requests at the time of writing. They may change or
not be merged.

- Enforce the key argument in recall, follow the client's `HELLO`
  protocol version, and persist lifecycle data by default (PR 62). This
  would address the key-filtering and RESP3 issues described in
  [Troubleshooting](../operations/troubleshooting.md).
- A local embedder (multilingual-e5-small) and a cross-encoder re-ranker
  built on Candle (PR 64).
- Ranking for web-search workloads: title and URL fields, per-row priors
  and a recall timeout, on the 0.4.x line (PR 68).
- A compact vector index and packed lean rows on the 0.4.x line (PR 69).
- Licensing and trademark documentation updates (PR 70).

## Planned

Tracked in the legacy roadmap, not scheduled:

- A background decay worker (decay is computed lazily at read time today).
- Durable change-stream resume tokens for subscribers.
- Scheduled or streaming Parquet export (export is one-shot today).
  Delta Lake and Iceberg output are deferred.
- Row-level security across every Phase 7 registry and the non-RESP
  surfaces.
- A query cache.
- OpenTelemetry trace export.
- Architecture-specific SIMD tuning.

Known gaps in the current code, not yet scheduled:

- The master and 0.4.x lines have diverged and need to be brought back
  together in one release.
- Several per-command metrics are registered but never incremented (see
  [Monitoring](../operations/monitoring.md#metrics)).
- The shutdown handler waits for `SIGINT`, while the packaged service
  files send `SIGTERM` (see
  [Deployment](../operations/deployment.md#shutdown-signal)).

Sharded or distributed operation is listed in the legacy roadmap as
future work; replication and multi-node operation are offered through the
managed service.

## Contributing to the roadmap

Open an issue to propose a change, or pick an open item and discuss it in
an issue before starting. See [Contributing](contributing.md).
