# Data model

DuxxDB doesn't have tables or a schema language. It stores a fixed set of agent-oriented record types, one per primitive. This page summarises them; each primitive's page has the details.

## Memory

A memory is one piece of text an agent should be able to recall later.

| Field | Type | Notes |
|---|---|---|
| `id` | u64 | Assigned on insert, increasing. Never reused within a store. |
| `key` | string | A label such as a user or agent id. Recall returns only memories stored under the key you pass. |
| `text` | string | Indexed for BM25. |
| `embedding` | f32 × `dim` | Indexed in HNSW. Computed by the server or supplied by you. |
| `importance` | f32 | Default 1.0. Decays with age (24-hour half-life by default) when choosing what to evict under a row cap. |
| `created_at_unix_ns` | u128 | Insert time. |
| `kind`, `tags`, `provenance` | string, list, string | Optional metadata, filterable with `RECALL.FILTER`. New in 0.5.0. |
| `access_count` | u64 | Incremented when recall returns the row. Not persisted. New in 0.5.0. |

!!! warning "The key scopes recall; it isn't an access boundary"
    Since 0.5.0, `RECALL alice ...` returns only memories stored under `alice`, on every surface. In 0.4.x and earlier, recall searched the whole store and could return memories stored under `bob`. Any client with read access can pass any key, and access tokens and roles don't split a store. If users or tenants must not see each other's data, use separate stores (separate `dir:` paths or servers).

### Deletes and compaction

`forget` (and cap eviction) removes a row from storage and marks it deleted in the indexes, leaving a tombstone. Tombstones still occupy the HNSW graph until `COMPACT` rebuilds it. The store compacts automatically when the tombstone ratio, `(indexed − live) / live`, passes 0.20. `COMPACT` runs it on demand.

### Row cap and eviction

With `set_max_rows(n)` (embedded APIs), each insert beyond `n` evicts the row with the lowest effective importance, `importance × 2^(−age / half_life)`. Since 0.5.0 the score also rises with recent recalls, so useful memories survive.

## Sessions

Key/value pairs of bytes with a sliding time-to-live (30 minutes by default): each read extends it. On the server these are `SET`, `GET` and `DEL`. They're never written to disk. See [Sessions](../primitives/sessions.md).

## Tool cache

Entries keyed by tool name and an argument hash, with an argument embedding for near-hit lookup, a result blob and a TTL. See [Tool cache](../primitives/tool-cache.md).

## The other primitives

| Primitive | Main records | Identity |
|---|---|---|
| [Traces](../primitives/traces.md) | Spans grouped into traces and threads | `trace_id`, `span_id` you supply |
| [Prompts](../primitives/prompts.md) | Prompt versions with tags | `name` + version (1, 2, …) |
| [Datasets](../primitives/datasets.md) | Dataset versions containing rows with splits | `name` + version |
| [Eval](../primitives/eval.md) | Runs over a dataset version, with per-row scores | `run_id` (generated) |
| [Replay](../primitives/replay.md) | Captured invocation sessions and replay runs | `trace_id`, `run_id` |
| [Cost](../primitives/cost.md) | Ledger entries and per-tenant budgets | entry id (generated), `tenant` |
| [Documents](../primitives/documents.md) | Ingested documents split into chunks | document id |

Structured fields such as metadata and annotations are free-form JSON.

## Change events

Writes publish an event on channel `<table>.<key>`: `{"table":...,"key":...,"row_id":...,"kind":"insert|update|delete"}`. Memory writes use `memory.<key>`; the other stores use `trace.<trace_id>`, `prompt.<name>`, `dataset.<name>`, `eval.<run_id>`, `replay.<id>`, `cost.<tenant>` and `cost.alerts.<tenant>`. Subscribe with `SUBSCRIBE` or `PSUBSCRIBE` on RESP, which carries every store's events (only memory events in 0.5.0 and earlier), or `Subscribe` on gRPC, which carries memory events. See [Pub/sub](../primitives/pubsub.md).
