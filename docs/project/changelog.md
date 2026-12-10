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
`duxx_protocol` by `HELLO` on master). It changes only when an existing
command's request or response shape changes incompatibly; new commands and
optional fields do not bump it.

Release tags use a `v` prefix (`v0.4.3`), except `0.2.3`.

!!! note "Master and the 0.4.x releases"
    The workspace version on `master` is still `0.4.0`, while the latest
    tag is `v0.4.3`. Releases v0.4.1 to v0.4.3 were cut from a
    `release/0.4.x` branch and are not ancestors of `master`. `master`
    contains newer unreleased work, and the 0.4.x releases contain three
    changes that are not on `master`. See
    [Upgrading](../operations/upgrading.md#release-lines-master-and-04x).

## Unreleased (master)

Merged to `master` after v0.4.0 and not yet in a release:

- Single protocol version across RESP, gRPC and MCP; `HELLO` reports
  `duxx_protocol`.
- `FORGET` command, `--auto-compact-ratio` / `DUXX_AUTO_COMPACT_RATIO`,
  and compaction statistics over gRPC.
- Idempotency keys for writes (`REMEMBER.IDEM`).
- Stable keyset pagination (`MEMORY.SCAN`).
- Batch writes with parallel HNSW build (`REMEMBER.BATCH`).
- Deletion, retention and erasure: `FORGET.KEY`, `FORGET.OLDER`.
- First-class memory metadata: importance, kind, tags and provenance
  (`REMEMBER.META`).
- Structured filters applied before retrieval in hybrid recall
  (`RECALL.FILTER`).
- Usage-reinforced retention utility.
- gRPC `RememberBatch`, `Scan` and `Erase`; MCP `forget_by_key`.
- A comparative benchmark harness in `bench/comparative` (see
  [Benchmarks](../benchmarks/index.md)).
- Dependency updates fixing 17 RustSec advisories reported by
  `cargo audit`.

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
