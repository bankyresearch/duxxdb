# RESP commands

`duxx-server` speaks the Redis wire protocol (RESP2), so any Redis client can send these commands. This page lists every command the 0.5.0 server accepts. The list comes from the command dispatcher in `crates/duxx-server/src/lib.rs`.

For a guided introduction, see [RESP (Redis protocol)](../surfaces/resp.md). For the concepts behind each command family, see the [agent primitives](../primitives/index.md).

!!! info "Version availability"
    Commands marked **New in 0.5.0** aren't in 0.4.x. A 0.4.3 server replies `ERR unknown command` to them. Every other command is also available in 0.4.3. See [Changelog and versioning](../project/changelog.md).

## Conventions

- Command names are case-insensitive. `remember` and `REMEMBER` are the same command.
- Arguments shown as `text...` take the rest of the line. Words are joined with single spaces, so `REMEMBER alice hello world` stores `hello world`.
- Optional arguments are in `[brackets]`. Where an optional JSON argument can be skipped while a later one is given, pass `-` as a placeholder.
- Scores are returned as strings with six decimals, for example `"0.032787"`.
- Many replies are JSON documents sent as bulk strings. Parse them with your JSON library.
- **Role** is the minimum role needed when authentication is on: `read`, `write` or `admin`. See [Security](../operations/security.md) for how roles are assigned.

## Command summary

| Command | Syntax | Reply | Role | In 0.4.3 |
|---|---|---|---|---|
| `PING` | `PING [message]` | `PONG`, or the message | read | yes |
| `HELLO` | `HELLO [protover [AUTH user token] [SETNAME name]]` | flat array (RESP2) or map (RESP3) of server facts | read | yes |
| `AUTH` | `AUTH token` or `AUTH user token` | `OK` | none | yes |
| `COMMAND` | `COMMAND` | array of command names | read | yes |
| `INFO` | `INFO` | bulk string of `field:value` lines | read | yes |
| `QUIT` | `QUIT` | `OK`, then close | none | yes |
| `SET` | `SET key value` | `OK` | write | yes |
| `GET` | `GET key` | bulk string or nil | read | yes |
| `DEL` | `DEL key` | integer 1 or 0 | write | yes |
| `REMEMBER` | `REMEMBER key text...` | integer id | write | yes |
| `REMEMBER.IDEM` | `REMEMBER.IDEM idempotency_key key text...` | integer id | write | no (new in 0.5.0) |
| `REMEMBER.BATCH` | `REMEMBER.BATCH key text [text ...]` | array of ids | write | no (new in 0.5.0) |
| `REMEMBER.META` | `REMEMBER.META key json_meta text...` | integer id | write | no (new in 0.5.0) |
| `RECALL` | `RECALL key query [k]` | array of `[id, score, text]` | read | yes |
| `RECALL.FILTER` | `RECALL.FILTER key json_filter query [k]` | array of `[id, score, text]` | read | no (new in 0.5.0) |
| `MEMORY.SCAN` | `MEMORY.SCAN cursor [count]` | `[next_cursor, [[id, key, text], ...]]` | read | no (new in 0.5.0) |
| `COMPACT` | `COMPACT` | integer (tombstones reclaimed) | write | yes |
| `FORGET` | `FORGET id` | integer 1 or 0 | write | no (new in 0.5.0) |
| `FORGET.KEY` | `FORGET.KEY key` | integer count | write | no (new in 0.5.0) |
| `FORGET.OLDER` | `FORGET.OLDER seconds` | integer count | write | no (new in 0.5.0) |
| `DOC.INGEST` | `DOC.INGEST uri content_type text...` | `[doc_id, version, chunks]` | write | yes |
| `DOC.SEARCH` | `DOC.SEARCH query [k]` | array of citations | read | yes |
| `DOC.LIST` | `DOC.LIST` | array of documents | read | yes |
| `DOC.DELETE` | `DOC.DELETE doc_id` | integer 1 or 0 | write | yes |
| `SUBSCRIBE` | `SUBSCRIBE channel` | subscribe ack, then messages | read | yes |
| `UNSUBSCRIBE` | `UNSUBSCRIBE [channel ...]` | unsubscribe ack | read | yes |
| `PSUBSCRIBE` | `PSUBSCRIBE pattern` | psubscribe ack, then messages | read | yes |
| `PUNSUBSCRIBE` | `PUNSUBSCRIBE [pattern ...]` | punsubscribe ack | read | yes |
| `TRACE.*` | 6 commands | see [Traces](#traces) | read/write | yes |
| `PROMPT.*` | 9 commands | see [Prompts](#prompts) | read/write/admin | yes |
| `DATASET.*` | 13 commands | see [Datasets](#datasets) | read/write/admin | yes |
| `EVAL.*` | 9 commands | see [Evaluation runs](#evaluation-runs) | read/write | yes |
| `REPLAY.*` | 12 commands | see [Replay](#replay) | read/write | yes |
| `COST.*` | 10 commands | see [Cost](#cost) | read/write/admin | yes |

`COMMAND` returns every name above except the four `DOC.*` commands. That's a known gap in the server's command list; the `DOC.*` commands still work.

## Connection and server

### PING

`PING` replies `PONG`. `PING hello` replies with the bulk string `hello`. It works before authentication.

### HELLO

`HELLO` follows the Redis form `HELLO [protover [AUTH user token] [SETNAME name]]`. `HELLO 3` replies with a RESP3 map, `HELLO 2` (or no version) with a flat array of alternating names and values, and any other version with `NOPROTO unsupported protocol version`. `AUTH` inside `HELLO` authenticates the connection; `SETNAME` is accepted and ignored.

```text
> HELLO
["server", "duxxdb", "version", "0.5.0", "proto", 2, "duxx_protocol", 1, "mode", "standalone", "role", "master", "modules", []]
```

`duxx_protocol` is the DuxxDB command-schema version shared by RESP, gRPC and MCP; it's `1` in 0.5.0. `role` is the Redis replication role and is always `master`. After `HELLO 3`, nil replies are sent as RESP3 nulls (`_`); other replies stay RESP2 types, which RESP3 clients accept.

!!! warning "RESP3 clients on servers before 0.5.1"
    Changed in 0.5.0. A 0.4.x server ignores the arguments to `HELLO` and always replies with a flat array (`server`, `version`, `proto` 2, `mode`), so clients that require RESP3 fail their handshake. redis-py 8 defaults to RESP3 and fails with `'list' object has no attribute 'get'`.

    Changed in 0.5.1. A 0.5.0 server answers `HELLO 3` with a map but still sends nil replies as the RESP2 `$-1`, which redis-py 8 can't parse: any command that returns nil hangs until the client's socket timeout. Against 0.4.x or 0.5.0, create the client with `protocol=2`. See [RESP (Redis protocol)](../surfaces/resp.md#client-libraries).

### AUTH

`AUTH token` authenticates the connection. The two-argument form `AUTH user token` is also accepted; the user name is ignored and the token identifies the principal.

| Situation | Reply |
|---|---|
| Token matches a configured token or API key | `OK` |
| Token doesn't match | `WRONGPASS invalid token` |
| Server has no authentication configured | `ERR Client sent AUTH, but no password is set` |

Until a connection authenticates, only `AUTH`, `PING`, `QUIT` and `HELLO` are allowed. Other commands get `NOAUTH Authentication required.` A command the principal's role doesn't permit gets `NOPERM role '<role>' cannot execute <COMMAND>`.

### COMMAND, INFO, QUIT

- `COMMAND` returns an array of command names. It doesn't return Redis-style command metadata.
- `INFO` returns a bulk string of `field:value` lines, separated by CRLF, under `# Server` and `# Stats` headings:

    | Field | Value |
    |---|---|
    | `server` | `duxxdb` |
    | `version` | Server version, for example `0.5.0` |
    | `memories` | Live memories in the store |
    | `sessions` | Live sessions |
    | `dim` | Embedding dimension |
    | `lean_rows` | `1` when `DUXX_LEAN_ROWS` is on for a persistent store, else `0` |
    | `text_tokenizer` | `default`, or `duxx_words` with `DUXX_TEXT_TOKENIZER=words` |
    | `vector_index` | `hnsw` or `compact` (`DUXX_VECTOR_INDEX`) |
    | `vector_index_bytes` | Bytes held by the compact vector index and its id map; `unknown` for `hnsw` |
    | `row_map_bytes` | Bytes held by the in-memory row map with lean rows on; `unknown` otherwise |

    `lean_rows` and `text_tokenizer` were added in 0.4.1 and 0.4.3; `vector_index`, `vector_index_bytes` and `row_map_bytes` are new in 0.5.0.
- `QUIT` replies `OK` and closes the connection.

## Sessions

`SET`, `GET` and `DEL` work on the session store: per-conversation key/value state with a sliding time-to-live. They aren't general Redis strings; options like `EX` or `NX` aren't supported. See [Sessions](../primitives/sessions.md).

| Command | Behaviour |
|---|---|
| `SET key value` | Stores `value` (bytes) under `key`. Exactly two arguments. Replies `OK`. |
| `GET key` | Returns the value, or nil if it's absent or expired. Reading refreshes the 30-minute sliding TTL. |
| `DEL key` | Removes the key. Replies `1` if it existed, `0` otherwise. |

```text
> SET sess:1 {"step":2}
OK
> GET sess:1
"{\"step\":2}"
> DEL sess:1
(integer) 1
```

## Memory

Long-term memory with hybrid recall. See [Memory](../primitives/memory.md) and [Hybrid recall and ranking](../concepts/hybrid-recall.md).

!!! warning "Changed in 0.5.0: recall is scoped to the key"
    `RECALL` and `RECALL.FILTER` return only memories stored under the given key. In 0.4.x and earlier, `RECALL` searched **all** memories whatever key you passed. The key isn't an access boundary: any client with the `read` role can recall any key. If users or tenants must not see each other's data, run separate servers or stores.

### REMEMBER

```text
REMEMBER key text...
```

Embeds `text` with the server's embedder, indexes it for vector and full-text search, and returns the new memory's integer id. A subscriber on `memory.<key>` receives an insert event.

```text
> REMEMBER alice I lost my wallet at the cafe
(integer) 1
```

Errors: `ERR embed: ...` if the embedder fails, `ERR embedder dim X != server dim Y` if the embedder's dimension doesn't match the store's.

### REMEMBER.IDEM

*New in 0.5.0.* `REMEMBER.IDEM idempotency_key key text...` behaves like `REMEMBER`. A retry with the same `idempotency_key` within the idempotency window (24 hours by default) returns the original id instead of storing a duplicate. Use it when a client may retry after a timeout.

### REMEMBER.BATCH

*New in 0.5.0.* `REMEMBER.BATCH key text [text ...]` stores many memories under one key in one call, building the index in parallel. Each argument is one memory. The reply is an array of the new ids, in order.

### REMEMBER.META

*New in 0.5.0.* `REMEMBER.META key json_meta text...` stores a memory with metadata. `json_meta` is a JSON object with any of:

| Field | Type | Meaning |
|---|---|---|
| `importance` | number | Weight used by importance-based eviction and decay. |
| `kind` | string | A category you choose, for example `"fact"` or `"preference"`. |
| `tags` | array of strings | Labels you can filter on with `RECALL.FILTER`. |
| `provenance` | string | Where the memory came from. |

```text
> REMEMBER.META alice {"importance":2.0,"kind":"fact","tags":["billing"]} Refund for order 9910 approved
(integer) 2
```

### RECALL

```text
RECALL key query [k]
```

Runs hybrid recall (vector search and BM25 full-text search, fused with Reciprocal Rank Fusion) and returns up to `k` hits. `k` defaults to 10. Each hit is `[id, score, text]`.

```text
> RECALL alice wallet 3
1) 1) (integer) 1
   2) "0.032787"
   3) "I lost my wallet at the cafe"
```

Scores are RRF scores, not similarities. With RRF's constant of 60, a document ranked first by both retrievers scores 2/61 ≈ 0.032787. Compare scores within one result list, not across queries.

### RECALL.FILTER

*New in 0.5.0.* `RECALL.FILTER key json_filter query [k]` runs recall with a structured filter applied before ranking. `json_filter` is a JSON object with any of:

| Field | Type | Keeps memories that... |
|---|---|---|
| `kind` | string | have exactly this `kind`. |
| `tags_any` | array of strings | carry at least one of these tags. |
| `within_secs` | number | were created within the last N seconds. |

The reply has the same shape as `RECALL`.

```text
> RECALL.FILTER alice {"tags_any":["billing"]} refund 5
```

### MEMORY.SCAN

*New in 0.5.0.* `MEMORY.SCAN cursor [count]` pages through every memory in id order. Start with cursor `0`. `count` defaults to 10. The reply is `[next_cursor, page]`, where `page` is an array of `[id, key, text]`. `next_cursor` is an empty string when the scan is complete.

### COMPACT

`COMPACT` rebuilds the memory indexes from the surviving rows and drops the tombstones that deletions and evictions leave behind. It returns the number of tombstones reclaimed. The server also compacts automatically when the tombstone ratio passes a threshold; see `--auto-compact-ratio` in [Server configuration](server-config.md).

### FORGET, FORGET.KEY, FORGET.OLDER

*New in 0.5.0.*

| Command | Removes | Reply |
|---|---|---|
| `FORGET id` | the memory with this id | `1` if it existed, else `0` |
| `FORGET.KEY key` | every memory stored under `key` (subject erasure) | count removed |
| `FORGET.OLDER seconds` | every memory older than `seconds` (retention) | count removed |

Deleted rows leave index tombstones until the next compaction. Run `COMPACT` afterwards if no trace may remain in the index.

## Documents

Document ingestion with citations. You supply already-extracted text, and DuxxDB chunks, embeds and indexes it. See [Documents](../primitives/documents.md).

| Command | Reply |
|---|---|
| `DOC.INGEST uri content_type text...` | `[doc_id, version, chunk_count]` |
| `DOC.SEARCH query [k]` | array of `[text, score, source_uri, version, chunk_index]`; `k` defaults to 10 |
| `DOC.LIST` | array of `[doc_id, uri, content_type, version, chunk_count]` |
| `DOC.DELETE doc_id` | `1` if removed, else `0` |

```text
> DOC.INGEST file:///kb/fr.md text/markdown Paris is the capital of France.
1) "doc_9ddfeb2a62351240"
2) (integer) 1
3) (integer) 1
> DOC.SEARCH "capital of France" 2
1) 1) "Paris is the capital of France."
   2) "0.032787"
   3) "file:///kb/fr.md"
   4) (integer) 1
   5) (integer) 0
```

## Pub/sub

Writes to every store publish change events on channel `<table>.<key>`: `memory.<key>`, `trace.<trace_id>`, `prompt.<name>`, `dataset.<name>`, `eval.<run_id>`, `replay.<id>`, `cost.<tenant>` and `cost.alerts.<tenant>`. Subscribe to one channel, or use a glob pattern such as `memory.*`. Before 0.5.1, only memory events were delivered. See [Change streams](../primitives/pubsub.md).

| Command | Notes |
|---|---|
| `SUBSCRIBE channel` | One channel per call. Replies `["subscribe", channel, 1]`. |
| `PSUBSCRIBE pattern` | One glob pattern per call. Replies `["psubscribe", pattern, 1]`. |
| `UNSUBSCRIBE [channel ...]` | Replies `["unsubscribe", first_channel_or_nil, 0]`. |
| `PUNSUBSCRIBE [pattern ...]` | Replies `["punsubscribe", first_pattern_or_nil, 0]`. |

DuxxDB has no `PUBLISH` command; only the server publishes events. Messages arrive as Redis push arrays: `["message", channel, payload]`, or `["pmessage", pattern, channel, payload]` for pattern subscriptions. The payload is JSON:

```json
{"table":"memory","key":"alice","row_id":1,"kind":"insert"}
```

`kind` is `insert`, `update` or `delete`. While subscribed, a connection may only send `SUBSCRIBE`, `UNSUBSCRIBE`, `PSUBSCRIBE`, `PUNSUBSCRIBE`, `PING` and `QUIT`, as in Redis.

## Traces

OpenTelemetry-shaped spans for agent runs. See [Traces](../primitives/traces.md).

| Command | Reply | Role |
|---|---|---|
| `TRACE.RECORD trace_id span_id parent_span_id name attrs_json [start_ns] [end_ns] [status] [kind] [thread_id]` | `OK` | write |
| `TRACE.CLOSE span_id end_unix_ns [status]` | `OK` | write |
| `TRACE.GET trace_id` | array of span JSON | read |
| `TRACE.SUBTREE span_id` | array of span JSON: the span and everything under it | read |
| `TRACE.THREAD thread_id` | array of span JSON across every trace in the thread | read |
| `TRACE.SEARCH filter_json` | array of span JSON | read |

`TRACE.RECORD` arguments:

- `parent_span_id`: pass `-` or `null` for a root span.
- `attrs_json`: a JSON object of span attributes, or `-` for none.
- `start_ns` and `end_ns`: Unix time in nanoseconds. `start_ns` defaults to now. Leave `end_ns` out, or pass `-`, for an open span you'll close later with `TRACE.CLOSE`.
- `status`: `ok`, `error` (or `err`), or anything else for unset. Defaults to unset.
- `kind`: `server`, `client`, `producer`, `consumer`, or anything else for internal. Defaults to internal.
- `thread_id`: groups traces into a conversation thread. `-` for none.

`TRACE.CLOSE` sets the end time. `status` defaults to `ok`.

`TRACE.SEARCH` takes a JSON object with any of `name_prefix`, `since` and `until` (Unix ns), `status`, `trace_id`, `kind` and `limit`.

```text
> TRACE.RECORD t1 s1 - agent.run {"user":"alice"}
OK
> TRACE.SEARCH {"name_prefix":"agent.","limit":10}
1) "{\"trace_id\":\"t1\",\"span_id\":\"s1\",\"name\":\"agent.run\",\"kind\":\"internal\",\"start_unix_ns\":1796900673968509100,\"status\":\"unset\",\"attributes\":{\"user\":\"alice\"}}"
```



## Prompts

A versioned prompt registry with tags and semantic search. See [Prompts](../primitives/prompts.md).

| Command | Reply | Role |
|---|---|---|
| `PROMPT.PUT name content [metadata_json]` | integer: the new version (1, 2, 3, ...) | write |
| `PROMPT.GET name [version\|tag]` | prompt JSON, or nil | read |
| `PROMPT.LIST name` | array of prompt JSON, oldest first | read |
| `PROMPT.NAMES` | array of names, sorted | read |
| `PROMPT.TAG name version tag` | `OK`; moves the tag if it exists | write |
| `PROMPT.UNTAG name tag` | `1` if the tag existed, else `0` | write |
| `PROMPT.DELETE name version` | `1` if deleted, else `0` | **admin** |
| `PROMPT.SEARCH query [k]` | array of `[name, version, score, content]` | read |
| `PROMPT.DIFF name version_a version_b` | bulk string: a line diff with ` `, `-` and `+` prefixes | read |

`PROMPT.SEARCH` returns hits best first. The score is the cosine similarity, clamped to 0–1: higher is closer, and an exact match scores about 1. `DATASET.SEARCH` scores work the same way. See [Prompts](../primitives/prompts.md#search-results).

!!! note "Changed in 0.5.1"
    0.5.0 and earlier returned the cosine *distance* (`1 − similarity`) as the score of `PROMPT.SEARCH` and `DATASET.SEARCH`, and as the member `similarity` of `EVAL.CLUSTER_FAILURES` and `COST.CLUSTER_EXPENSIVE`; the clustering thresholds were compared with that inverted value. The result order is unchanged. See [Upgrading](../operations/upgrading.md#upgrading-from-050-to-051).

`PROMPT.GET` returns the latest version when you give only a name. A numeric second argument selects a version; anything else is treated as a tag. Deleted version numbers are never reused.

```text
> PROMPT.PUT greeter "Hello {name}"
(integer) 1
> PROMPT.TAG greeter 1 prod
OK
> PROMPT.GET greeter prod
"{\"name\":\"greeter\",\"version\":1,\"content\":\"Hello {name}\",\"tags\":[\"prod\"],\"metadata\":{},\"created_at_unix_ns\":1796900493838872100}"
```

## Datasets

Versioned evaluation datasets with splits. See [Datasets](../primitives/datasets.md).

| Command | Reply | Role |
|---|---|---|
| `DATASET.CREATE name [schema_json]` | `OK` | write |
| `DATASET.ADD name rows_json [metadata_json]` | integer: the new version | write |
| `DATASET.GET name [version\|tag]` | dataset JSON, or nil | read |
| `DATASET.LIST name` | array of version JSON | read |
| `DATASET.NAMES` | array of names, sorted | read |
| `DATASET.TAG name version tag` | `OK` | write |
| `DATASET.UNTAG name tag` | `1` or `0` | write |
| `DATASET.DELETE name version` | `1` or `0` | **admin** |
| `DATASET.SAMPLE name version n [split]` | array of row JSON | read |
| `DATASET.SIZE name version [split]` | integer row count | read |
| `DATASET.SPLITS name version` | array of split names | read |
| `DATASET.SEARCH query [k] [name_filter]` | array of `[dataset, version, row_id, score, text]` | read |
| `DATASET.FROM_RECALL key query k dataset_name [split]` | integer: the new version | write |

`rows_json` for `DATASET.ADD` is a JSON array. Each element is either a string, which becomes a row's `text`, or an object with the row fields `id`, `text`, `data`, `split` and `annotations`. Rows without an `id` get a generated one. Every `DATASET.ADD` creates a new version. You don't need `DATASET.CREATE` first; `DATASET.ADD` creates the dataset if it doesn't exist. Rows without a split report the empty split name `""` in `DATASET.SPLITS`.

`DATASET.FROM_RECALL` runs a memory recall and stores every hit as a row in a new version of `dataset_name`. It turns real agent traffic into an evaluation set in one call.

```text
> DATASET.ADD support-qa [{"text":"Where is my refund?","split":"test"},"How do I reset my password?"]
(integer) 1
> DATASET.SIZE support-qa 1 test
(integer) 1
```

## Evaluation runs

Score a model or prompt against a dataset, compare runs, and cluster failures. See [Evaluation](../primitives/eval.md).

| Command | Reply | Role |
|---|---|---|
| `EVAL.START dataset_name dataset_version prompt_name prompt_version model scorer [metadata_json]` | bulk string: the run id | write |
| `EVAL.SCORE run_id row_id score [output_text] [notes_json]` | `OK` | write |
| `EVAL.COMPLETE run_id` | summary JSON | write |
| `EVAL.FAIL run_id reason` | `OK` | write |
| `EVAL.GET run_id` | run JSON, or nil | read |
| `EVAL.SCORES run_id` | array of score JSON | read |
| `EVAL.LIST [dataset_name] [dataset_version]` | array of run JSON | read |
| `EVAL.COMPARE run_a run_b` | comparison JSON | read |
| `EVAL.CLUSTER_FAILURES run_id [score_threshold] [sim_threshold] [max_clusters]` | array of cluster JSON | read |

In `EVAL.START`, pass `-` for `prompt_name` and `prompt_version` when the run isn't tied to a registered prompt. `EVAL.CLUSTER_FAILURES` groups rows scoring below `score_threshold` (default 0.5) by semantic similarity of their outputs (`sim_threshold`, default 0.8: members have a cosine similarity of at least 0.8 to the cluster's representative), returning at most `max_clusters` (default 10).

## Replay

Capture an agent run's model and tool calls, then replay it with overrides. See [Replay](../primitives/replay.md).

| Command | Reply | Role |
|---|---|---|
| `REPLAY.CAPTURE trace_id invocation_json` | integer: the invocation index | write |
| `REPLAY.START source_trace_id [mode] [overrides_json] [metadata_json]` | bulk string: the run id | write |
| `REPLAY.STEP run_id` | next invocation JSON, or nil when done | write |
| `REPLAY.RECORD run_id invocation_idx output_json` | `OK` | write |
| `REPLAY.COMPLETE run_id` | `OK` | write |
| `REPLAY.FAIL run_id reason` | `OK` | write |
| `REPLAY.GET_SESSION trace_id` | session JSON, or nil | read |
| `REPLAY.GET_RUN run_id` | run JSON, or nil | read |
| `REPLAY.LIST_SESSIONS` | array of session JSON | read |
| `REPLAY.LIST_RUNS [source_trace_id]` | array of run JSON | read |
| `REPLAY.DIFF source_trace_id replay_run_id` | diff JSON | read |
| `REPLAY.SET_TRACE run_id replay_trace_id` | `OK` | write |

`mode` is `cached` (return the captured outputs), `live` (you re-execute each step; the default) or `stepped` (like live, one step at a time). `overrides_json` is a JSON array of override objects, each with `at_idx` and a `kind` such as `swap_model` or `swap_prompt`. The invocation index in `REPLAY.CAPTURE` is assigned in capture order; any `idx` you send is overwritten.

## Cost

A token and cost ledger with budgets and alerts. See [Cost](../primitives/cost.md).

| Command | Reply | Role |
|---|---|---|
| `COST.RECORD tenant model tokens_in tokens_out cost_usd [input_text] [metadata_json]` | bulk string: the entry id | write |
| `COST.QUERY [filter_json]` | array of entry JSON, newest first | read |
| `COST.AGGREGATE group_by [filter_json]` | array of bucket JSON | read |
| `COST.TOTAL tenant [since_unix_ns] [until_unix_ns]` | bulk string, six decimals | read |
| `COST.SET_BUDGET tenant period amount_usd [warn_pct] [metadata_json]` | `OK` | **admin** |
| `COST.GET_BUDGET tenant` | budget JSON, or nil | read |
| `COST.DELETE_BUDGET tenant` | `1` or `0` | **admin** |
| `COST.STATUS tenant` | `no_budget`, `ok`, `warning` or `exceeded` | read |
| `COST.ALERTS` | array of alert JSON | read |
| `COST.CLUSTER_EXPENSIVE [filter_json] [sim_threshold] [max_clusters] [top_n]` | array of cluster JSON | read |

- `filter_json` accepts `tenant`, `model`, `prompt_name`, `since_unix_ns`, `until_unix_ns` and `limit` (0 means no limit). Pass `-` for no filter.
- `group_by` is `tenant`, `model`, `prompt`, `day` or `none`.
- `period` is `daily`, `weekly`, `monthly`, or a number of seconds.
- `COST.CLUSTER_EXPENSIVE` defaults: `sim_threshold` 0.7, `max_clusters` 10, `top_n` 50. It groups the most expensive entries by the similarity of their `input_text`: each member has a cosine similarity of at least `sim_threshold` to the cluster's representative.

```text
> COST.RECORD acme gpt-4o 120 40 0.0021
"db374df532544a3c8d64ee63b85b66fe"
> COST.TOTAL acme
"0.002100"
> COST.STATUS acme
"no_budget"
```

## Errors

Errors use the Redis convention: a first word in capitals, then a message.

| Prefix | Meaning |
|---|---|
| `ERR unknown command '<NAME>'` | The command doesn't exist in this server version. |
| `ERR <CMD> expects: ...` | Wrong arguments. The message shows the expected syntax. |
| `NOAUTH Authentication required.` | Authentication is on and the connection hasn't sent `AUTH`. |
| `WRONGPASS invalid token` | `AUTH` with an unknown token. |
| `NOPERM role '<role>' cannot execute <CMD>` | The principal's role doesn't allow the command. |
| `ERR request buffer too large ...` and other limit errors | A request exceeded a protocol limit. See [Server configuration](server-config.md#protocol-limits). |
