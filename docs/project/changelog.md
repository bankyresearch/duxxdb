# Changelog

This page lists DuxxDB releases, newest first. It is built from the
[GitHub releases](https://github.com/bankyresearch/duxxdb/releases) and the
commits between tags. The repository has no separate `CHANGELOG.md`.

For upgrade steps and compatibility notes, see
[Upgrading](../operations/upgrading.md).

## Versioning

DuxxDB uses [semantic versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

While the major version is 0, the public API, wire commands, flags and
on-disk layout are not yet frozen:

- A **minor** bump (0.3 to 0.4) may include breaking changes. Read the
  release notes before upgrading.
- A **patch** bump (0.4.2 to 0.4.3) is meant for fixes and additive
  changes that do not break existing use.

Separately from the release version, the server reports a wire **protocol
version** (`PROTOCOL_VERSION = 1` in `duxx-core`, returned as
`duxx_protocol` by `HELLO` since 0.5.0). It changes only when an existing
command's request or response shape changes incompatibly; new commands and
optional fields do not bump it.

Release tags use a `v` prefix (`v0.5.0`), except `0.2.3`.

!!! note "The 0.4.x release line"
    Releases v0.4.1 to v0.4.3 were cut from a `release/0.4.x` branch while
    newer work went to `master`. 0.5.0 merges both lines, so it contains
    everything in v0.4.3 as well as the work listed below.

## v0.5.1 (2026-12-31)

A fix release. See [Upgrading from 0.5.0 to 0.5.1](../operations/upgrading.md#upgrading-from-050-to-051).

Breaking changes:

- **Search and clustering scores are similarities.** `PROMPT.SEARCH`,
  `DATASET.SEARCH`, `PromptRegistry.search`, `DatasetRegistry.search` and
  the member `similarity` of `EVAL.CLUSTER_FAILURES` and
  `COST.CLUSTER_EXPENSIVE` report the cosine similarity clamped to 0–1:
  higher is closer, and an exact match scores about 1.0. 0.5.0 and
  earlier reported `1 − similarity`, and the clustering thresholds
  compared that inverted value, so identical failures or requests were
  never grouped while dissimilar ones could be. The default thresholds
  (`sim_threshold` 0.8 for eval, 0.7 for cost) are unchanged and now
  mean what they say. Result order is unchanged.

Fixes:

- On Windows, saving a memory could fail with "Access is denied". The text
  index kept reopening a file that each commit replaces, and Windows
  refuses to replace an open file.
- `duxx-server` and `duxx-grpc` shut down gracefully on `SIGTERM` as well
  as `SIGINT` on Unix, and on Ctrl+C, Ctrl+Break, console close, logoff
  or system shutdown on Windows. `docker stop`, systemd and Kubernetes
  now get the connection drain and the index save; before, only Ctrl+C
  did.
- `duxx_resp_commands_total`, `duxx_resp_command_duration_seconds`,
  `duxx_resp_remembers_total` and `duxx_resp_recalls_total` are updated
  for every command; they were registered but always read 0. Failed
  commands count as `duxx_resp_errors_total{kind="command"}`. The `cmd`
  label uses fixed values `(unknown)`, `(unauthenticated)`, `(denied)`
  and `(invalid)` for requests that don't reach a command, including
  commands rejected on a connection in subscribe mode.
- `SUBSCRIBE` and `PSUBSCRIBE` deliver change events from traces,
  prompts, datasets, evals, replay and cost (including `cost.alerts`),
  not only memory.
- Python `ServerClient`: `cost.aggregate()` buckets report `count`,
  `total_usd` and `mean_usd` (they read 0 before), `cost.cluster_expensive()`
  returns `CostCluster` objects (it raised `TypeError`), `cost.alerts()`
  items carry `utilization`, `replay.diff()` fills `invocation_diffs`
  (it was always empty), and `ReplayRun` has `created_at_unix_ns`. The
  old field names remain as read-only aliases; `CostAlert.raised_at_unix_ns`
  was removed.
- After `HELLO 3`, nil replies are sent as RESP3 nulls; in 0.5.0 redis-py
  8 clients hung or timed out on any command that returned nil.
- `duxxdb-integrations`: `DuxxDBClient.ping()` returns `True` on a
  healthy server; it always returned `False`.
- The `openai:` and `cohere:` embedders take `OPENAI_BASE_URL` and
  `COHERE_BASE_URL` (requests go to `<base>/embeddings` or
  `<base>/embed`), so the servers can use a compatible API such as a
  self-hosted server or a proxy; before, the endpoints were fixed.
  `DUXX_EMBEDDER_DIM` sets the vector size for models whose name doesn't
  give it. A missing API key reports where the key is needed.
- The Node package's `package.json` reports the release version; it said
  0.2.2.
- Packaging: the Compose file and Kubernetes manifest default to the
  `ghcr.io/bankyresearch/duxxdb:v0.5.1` image instead of `v0.2.2`.
- CI tests the `duxxdb-integrations` package, and runs the live
  `ServerClient` tests with redis-py 6 and 8, so a default RESP3 client
  is covered.

The repository also contains `duxx-analytics`, an experimental read-only SQL
engine. It is not part of the released binaries, Docker image or `duxxdb`
Python package. See [Analytics engine](https://github.com/bankyresearch/duxxdb/blob/master/docs/ANALYTICS_ENGINE.md).

## v0.5.0 (2026-12-10)

Breaking changes:

- **Recall is scoped to the key.** `RECALL`, `RECALL.FILTER`, gRPC
  `Recall`, the MCP `recall` tool and the Python, Node and Rust `recall`
  return only memories stored under the given key; 0.4.x searched every
  key. A key with few memories isn't crowded out by larger ones. The Rust
  `MemoryStore::recall_all_keys` searches across keys.
- Memory rows carry metadata and usage counters. Stores written by
  earlier versions open unchanged; their rows load with no metadata.

Protocol and server:

- `HELLO` follows `HELLO [protover [AUTH user token] [SETNAME name]]`:
  `HELLO 3` replies with a RESP3 map, so redis-py 8 connects without
  `protocol=2`. Unsupported versions get `NOPROTO`.
- One command-schema version across RESP, gRPC and MCP
  (`PROTOCOL_VERSION = 1`), reported as `duxx_protocol` by `HELLO`,
  `protocol_version` by gRPC `Stats` and `duxxProtocol` by MCP.
- `--storage dir:<path>` also persists traces, prompts, datasets, evals,
  replay and cost under `<path>/phase7`. `--phase7-storage memory` opts
  out.
- `INFO` reports `vector_index`, `vector_index_bytes` and
  `row_map_bytes`.

Memory:

- First-class metadata: importance, kind, tags and provenance
  (`REMEMBER.META`).
- Structured filters applied before ranking in hybrid recall
  (`RECALL.FILTER`).
- Idempotency keys for writes (`REMEMBER.IDEM`).
- Batch writes with a parallel HNSW build (`REMEMBER.BATCH`).
- Stable keyset pagination (`MEMORY.SCAN`).
- Deletion, retention windows and erasure: `FORGET`, `FORGET.KEY`,
  `FORGET.OLDER`, `set_retention`.
- Usage-reinforced retention: recalled memories survive cap eviction
  longer.
- `--auto-compact-ratio` / `DUXX_AUTO_COMPACT_RATIO`, and compaction
  statistics over gRPC.
- gRPC `RememberBatch`, `Scan` and `Erase`; MCP `forget_by_key`.

Memory footprint and storage:

- Compact vector index: `DUXX_VECTOR_INDEX=compact` stores vectors as
  int8 with flat links, about 270 bytes per 128-d point instead of
  roughly 2.5 KB of `hnsw_rs` graph. Search breadth is `DUXX_VECTOR_EF`
  (default 256). See
  [Vector index](../concepts/hybrid-recall.md#vector-index).
- Lean rows (`DUXX_LEAN_ROWS=1`) now keep `kind`, `tags`, `provenance`
  and the usage counters in memory, in a packed row map, so filters, key
  scope and reinforcement work the same with lean rows.
- `hnsw_rs` dumps: the newest dump is reloaded and moved over the usual
  file name. Before, a store restarted cleanly more than once could
  reload an older graph and drop recently added vectors from vector
  search.
- Also in this release, from 0.4.1 to 0.4.3: lean rows, index repair on
  open, and the `words` tokenizer.

Project:

- Dependency updates fixing the RustSec advisories reported by
  `cargo audit`, most recently RUSTSEC-2026-0649, -0650 and -0659 in
  `serde_json`, RUSTSEC-2026-0592 in `url` and RUSTSEC-2026-0538 in
  `quinn-udp`.
- Documentation site at
  [duxxdb.readthedocs.io](https://duxxdb.readthedocs.io/).
- Licensing: Apache-2.0 `NOTICE` attribution requirements, a new
  `TRADEMARK.md`, and updated open-core commercial terms. See
  [Licensing](licensing.md).
- A comparative benchmark harness in `bench/comparative` and a
  `vector_compare` example (see [Benchmarks](../benchmarks/index.md)).

## v0.4.3 (2026-11-18)

From `release/0.4.x`.

- Text search can keep Indian-script words whole:
  `DUXX_TEXT_TOKENIZER=words`. Changing the setting rebuilds the text
  index from the rows once.
- Queries the text parser cannot parse fall back to plain-text search
  instead of failing.

## v0.4.2 (2026-11-18)

From `release/0.4.x`.

- Opening a store repairs stale indexes instead of re-adding every row,
  which shortens restarts after an unclean shutdown.

## v0.4.1 (2026-11-18)

From `release/0.4.x`.

- Lean rows: with `DUXX_LEAN_ROWS=1`, row text and embeddings stay on disk
  rather than in RAM (persistent stores only).
- Streaming open of large stores.

## v0.4.0 (2026-07-11)

- First release of this repository as the Apache-2.0 single-node engine.
  The managed-services layer moved to the separate DuxxDB Cloud product.
- Deletion-safe recall through graph compaction (`COMPACT`), with
  compaction and tombstone-ratio metrics.
- Dependency advisories cleared (PyO3 0.24 to 0.29, quinn-proto 0.11.15).
- The Docker image no longer builds `duxx-control`.

## v0.3.0 (2026-06-10)

- Version bump of the workspace and the Python package to 0.3.0, on top of
  the 0.2.3 changes.

## 0.2.3 (2026-06-10)

- Mutual TLS (`--tls-client-ca`), the `duxx-snapshot` tool, and RESP
  protocol resource limits (`--max-bulk-bytes` and related settings).
- Security fixes; PyO3 upgraded and the `protobuf` dependency removed.
- Automated dependency branch updates disabled.
- This release also added an enterprise and cloud layer and a web console
  to the repository; they were moved out again in v0.4.0.

## v0.2.2 (2026-05-16)

- Persistent HNSW indexes for the Phase 7 registries: a clean restart
  loads the dump instead of re-embedding.

## v0.2.1 (2026-05-16)

- Native Python (PyO3) classes for the remaining Phase 7 primitives.

## v0.2.0 (2026-05-16)

- Persistence for every Phase 7 primitive (traces, prompts, datasets,
  evals, replays, costs) with the new `--phase7-storage` flag.
- Multi-table storage backend.
- Typed Python facade over the Phase 7 RESP commands.

## v0.1.2 (2026-05-14)

- Phase 7 primitives over RESP: `PROMPT.*`, `DATASET.*`, `EVAL.*`,
  `REPLAY.*` and `COST.*`.

## v0.1.1 (2026-05-14)

- Persistence, the memory cap and `forget` exposed through the Python
  package.
- `TRACE.*` commands.

## v0.1.0 (2026-05-11)

- First public release.
