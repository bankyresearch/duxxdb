# gRPC API

`duxx-grpc` serves one service, `duxx.v1.Duxx`, defined in [`crates/duxx-grpc/proto/duxx.proto`](https://github.com/bankyresearch/duxxdb/blob/master/crates/duxx-grpc/proto/duxx.proto). It covers memory and change streams. The other primitives (sessions, traces, prompts, datasets, evals, replay, cost, documents) aren't on gRPC; use [RESP](resp-commands.md) or an embedded binding for those.

To run the server and call it, see [gRPC](../surfaces/grpc.md). For flags, see [Server configuration](server-config.md#duxx-grpc).

!!! info "Version availability"
    `RememberBatch`, `Scan` and `Erase`, and the fields marked *New in 0.5.0* below, aren't in 0.4.x. Recall is scoped to `key` since 0.5.0.

## Authentication

When the server runs with `--token`, every RPC must carry the metadata header `authorization: Bearer <token>`. A missing or wrong token gets status `UNAUTHENTICATED`. The health service needs no token.

## Service duxx.v1.Duxx

| RPC | Request | Response | Purpose |
|---|---|---|---|
| `Remember` | `RememberRequest` | `RememberResponse` | Store one memory; returns its id. |
| `RememberBatch` | `RememberBatchRequest` | `RememberBatchResponse` | *New in 0.5.0.* Store many memories in one call. |
| `Recall` | `RecallRequest` | `RecallResponse` | Top-k hybrid recall (vector + BM25, RRF-fused). |
| `Scan` | `ScanRequest` | `ScanResponse` | *New in 0.5.0.* Page through all memories in id order. |
| `Compact` | `CompactRequest` | `CompactResponse` | Rebuild the index without tombstones. |
| `Erase` | `EraseRequest` | `EraseResponse` | *New in 0.5.0.* Delete by key or by age. |
| `Subscribe` | `SubscribeRequest` | stream of `ChangeEvent` | Stream memory change events. |
| `Stats` | `StatsRequest` | `StatsResponse` | Store statistics. |
| `Ping` | `PingRequest` | `PingResponse` | Liveness check; echoes the nonce. |

## Messages

### RememberRequest

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `key` | string | Partition key, such as a user id. |
| 2 | `text` | string | Memory content. |
| 3 | `embedding` | repeated float | Optional. Empty means the server embeds `text` itself. |
| 4 | `idempotency_key` | string | *New in 0.5.0.* A repeat within the idempotency window returns the original id. |
| 5 | `importance` | float | *New in 0.5.0.* 0 means the default, 1.0. |
| 6 | `kind` | string | *New in 0.5.0.* |
| 7 | `tags` | repeated string | *New in 0.5.0.* |
| 8 | `provenance` | string | *New in 0.5.0.* |

`RememberResponse`: `id` (uint64).

### RememberBatchRequest

`items`: repeated `RememberItem`, each with `key`, `text` and optional `embedding`. `RememberBatchResponse`: `ids` (repeated uint64), in request order.

### RecallRequest

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `key` | string | Recall returns only memories stored under this key. Changed in 0.5.0: in 0.4.x the key was ignored and recall searched all keys. See [Memory](../primitives/memory.md#keys-and-isolation). |
| 2 | `query` | string | Query text, used for BM25 and, if `embedding` is empty, for the query vector. |
| 3 | `embedding` | repeated float | Optional query vector. |
| 4 | `k` | uint32 | Number of hits. 0 means 10. |
| 5 | `filter_kind` | string | *New in 0.5.0.* Keep only this `kind`. |
| 6 | `filter_tags_any` | repeated string | *New in 0.5.0.* Keep memories with any of these tags. |
| 7 | `filter_within_secs` | double | *New in 0.5.0.* Keep memories created in the last N seconds. |

`RecallResponse`: `hits` (repeated `MemoryHit`), best first.

### MemoryHit

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `id` | uint64 | |
| 2 | `key` | string | |
| 3 | `text` | string | |
| 4 | `score` | float | RRF score. 0 for scans. |
| 5–8 | `importance`, `kind`, `tags`, `provenance` | | *New in 0.5.0.* Metadata, empty or zero when unset. |
| 9 | `access_count` | uint64 | *New in 0.5.0.* How often this memory has been recalled. 0 for scans. |

### ScanRequest and ScanResponse

`ScanRequest`: `cursor` (uint64, 0 to start) and `limit` (uint32, 0 means 10).
`ScanResponse`: `memories` (repeated `MemoryHit`), `next_cursor` (uint64) and `has_more` (bool, false when the scan is complete).

### CompactRequest and CompactResponse

`CompactRequest` is empty. `CompactResponse`: `reclaimed` (uint64, tombstones removed) and `tombstone_ratio` (float, after compaction).

### EraseRequest and EraseResponse

Set exactly one of `key` (string: erase every memory under this key) or `older_than_secs` (double: erase memories older than this). Setting neither returns `INVALID_ARGUMENT`. `EraseResponse`: `count` (uint64). Run `Compact` afterwards to remove the index tombstones.

### SubscribeRequest and ChangeEvent

`SubscribeRequest`: `pattern` (string). It's a glob matched against channels named `<table>.<key>`, for example `memory.alice` or `memory.*`. Empty matches everything.

`ChangeEvent`:

| # | Field | Type |
|---|---|---|
| 1 | `table` | string, for example `memory` |
| 2 | `key` | string |
| 3 | `row_id` | uint64 |
| 4 | `kind` | enum `UNSPECIFIED`, `INSERT`, `UPDATE`, `DELETE` |
| 5 | `channel` | string, the full channel name |

### StatsRequest and StatsResponse

`StatsRequest` is empty. `StatsResponse`:

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `memories` | uint64 | Live memories. |
| 2 | `sessions` | uint64 | |
| 3 | `dim` | uint32 | Embedding dimension. |
| 4 | `version` | string | Server version. |
| 5 | `tombstone_ratio` | float | *New in 0.5.0.* |
| 6 | `compactions` | uint64 | *New in 0.5.0.* |
| 7 | `protocol_version` | uint32 | *New in 0.5.0.* DuxxDB command-schema version. |

### PingRequest and PingResponse

Both have one field, `nonce` (string). The response echoes the request's nonce.

## Health checking

`duxx-grpc` also serves the standard `grpc.health.v1.Health` service. `Check` needs no authentication, so Kubernetes liveness and readiness probes can call it directly. See [Metrics and health](metrics.md).
