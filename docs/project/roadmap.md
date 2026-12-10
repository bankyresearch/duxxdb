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

**Released in 0.4.1 to 0.4.3**

- Lean rows (`DUXX_LEAN_ROWS=1`), faster index repair on open, and the
  Indian-script word tokenizer (`DUXX_TEXT_TOKENIZER=words`).

**Released in 0.5.0**

- Recall scoped to the key; `HELLO` with RESP3; trace, prompt, dataset,
  eval, replay and cost data persisted under `--storage dir:` by default.
- Idempotent, batch and metadata writes; structured filters in recall;
  keyset pagination; `FORGET` family and automatic compaction;
  usage-reinforced retention; a single protocol version across surfaces;
  a comparative benchmark harness.
- A compact vector index (`DUXX_VECTOR_INDEX=compact`) and a packed lean
  row map. See the [Changelog](changelog.md#v050-2026-12-10).

**Unreleased, planned for 0.5.1**

- Fixes: search and clustering scores report similarity
  (higher is closer); `SIGTERM` triggers the graceful shutdown; the
  per-command metrics are updated; pub/sub delivers every store's
  events; `ServerClient` cost and replay dataclasses match the server.
  See the [Changelog](changelog.md#unreleased-051).

## Proposed

There are no open feature proposals at the time of the 0.5.0 release.
Two earlier proposals were closed without being merged: a local embedder
(multilingual-e5-small) with a cross-encoder re-ranker built on Candle
(PR 64), and ranking fields for web-search workloads (PR 68).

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

Sharded or distributed operation is listed in the legacy roadmap as
future work; replication and multi-node operation are offered through the
managed service.

## Contributing to the roadmap

Open an issue to propose a change, or pick an open item and discuss it in
an issue before starting. See [Contributing](contributing.md).
