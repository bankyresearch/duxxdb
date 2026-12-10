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
