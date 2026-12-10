# Python API

Reference for the `duxxdb` Python package (`pip install duxxdb`). It describes the 0.5.0 package, with additions since 0.4.3 marked. For a guided introduction, see [Python](../surfaces/python.md).

The package has two halves:

- **Embedded classes** (`MemoryStore`, `ToolCache`, `SessionStore`, `PromptRegistry`, `DatasetRegistry`, `EvalRegistry`, `ReplayRegistry`, `TraceStore`, `CostLedger` and their result types) run DuxxDB inside your Python process through a compiled Rust extension. No server is needed.
- **`ServerClient`** talks to a running `duxx-server` over RESP, using redis-py. Install `redis` separately: `pip install redis`.

All classes are importable from the top-level package, for example `from duxxdb import MemoryStore`.

!!! warning "Embeddings are your job in the embedded classes"
    The embedded `MemoryStore` and `ToolCache` take embeddings you compute yourself (lists of floats whose length equals `dim`). The registries (`PromptRegistry`, `DatasetRegistry`, `EvalRegistry`, `CostLedger`) embed text internally with the built-in hashing embedder of size `dim`. See [Embeddings](../concepts/embeddings.md).

!!! note "redis-py 8, `ServerClient` and servers before 0.5.1"
    redis-py 8 opens connections with RESP3 by default. 0.5.1 and later servers work with it, so the default URL works. Against older servers, ask for RESP2: on 0.4.x the handshake fails with `AttributeError: 'list' object has no attribute 'get'`, and on 0.5.0 any call that gets a nil reply (for example `cost.get_budget()` for a tenant with no budget) hangs or raises `TimeoutError`. Ask for RESP2 in the URL, or pass your own client:

    ```python
    from duxxdb import ServerClient
    client = ServerClient("redis://localhost:6379/0?protocol=2")

    # or
    import redis
    client = ServerClient(redis_client=redis.Redis(host="localhost", port=6379, protocol=2))
    ```

## Storage arguments

The registries and `TraceStore` take `storage=`. `None` or `"memory"` keeps data in memory; `"redb:/path/file.redb"` makes it durable. `MemoryStore` uses `MemoryStore.open_at(dim, capacity, dir)` for persistence instead. See [Persistence and snapshots](../concepts/persistence.md).

## Embedded classes

### `MemoryStore`

Long-term semantic memory store with hybrid recall.

Constructor: `MemoryStore(dim, capacity=100000)`

- `__len__(/)`: Return len().
- `open_at(dim, capacity, dir)`: Open a fully-persistent store rooted at `dir`. Rows + tantivy BM25 index + HNSW dump all live under the directory, so a graceful close + reopen skips the index rebuild (sub-second cold start on the order of 100k memories).
- `remember(key, text, embedding, idempotency_key=None, importance=None, kind=None, tags=None, provenance=None)`: store one memory and return its id. Metadata is ignored when `idempotency_key` is given; a repeat with the same `idempotency_key` within 24 hours returns the original id.
- `recall(key, query, embedding, k=10, kind=None, tags_any=None, within_secs=None)`: hybrid recall over the memories stored under `key`, with optional structured filters applied before ranking.
- `remember_batch(items)`: bulk insert of `(key, text, embedding)` tuples; returns the ids.
- `scan(cursor=0, limit=10)`: returns `(next_cursor, hits)`; `next_cursor` is `None` at the end.
- `forget(id)`: Forget one row by id. Returns True if the id existed.
- `forget_by_key(key)` and `forget_older_than(seconds)`: subject erasure and age-based purge; return the count removed.
- `set_retention(seconds=None)`: purge rows older than `seconds` on each write.
- `set_reinforce_on_recall(enabled)`: when on (the default), each recall increments the returned rows' `access_count`, which makes frequently used memories resist eviction.
- `set_max_rows(cap=None)`: Configure a soft maximum number of rows. When the cap is exceeded, every subsequent `remember` evicts the row with the lowest decayed importance until the count is back at the cap. Pass `None` to disable the cap.
- `max_rows()`: Currently configured row cap, or None if unlimited.
- `set_eviction_half_life(seconds)`: Set the half-life (in seconds) used by the cap eviction policy when weighting effective importance. Default 24h.
- `evictions_total()`: Total number of rows evicted by the cap since process start.
- `compact()`: Rebuild the vector + text indices from the surviving rows, dropping every tombstone left behind by `forget`/eviction. Restores recall quality that degrades as deleted HNSW nodes accumulate. Returns the number of tombstones reclaimed.
- `tombstone_ratio()`: Current tombstone ratio: ``(indexed - live) / live``. Climbs with `forget`/eviction, resets to 0 after `compact`.
- `compactions_total()`: Total number of compactions (manual + auto) since process start.
- `set_auto_compact_ratio(ratio=None)`: Set the tombstone ratio at which `remember` auto-triggers a `compact`. Pass ``None`` to disable auto-compaction (default 0.20).
- `auto_compact_ratio()`: The configured auto-compaction ratio, or ``None`` if disabled.
- `is_persistent()`: Whether this store is backed by durable on-disk storage.
- `dim` (attribute)

!!! info "Changed in 0.5.0"
    `recall` returns only memories stored under `key`; in 0.4.3 it searched every key. The metadata and idempotency arguments, the recall filters, `remember_batch`, `scan`, `forget_by_key`, `forget_older_than`, `set_retention`, `set_reinforce_on_recall` and the extra `MemoryHit` attributes are new in 0.5.0.

### `MemoryHit`

One recall result.

- `key` (attribute)
- `id` (attribute)
- `score` (attribute)
- `text` (attribute)
- `importance`, `kind`, `tags`, `provenance`, `access_count` (attributes, new in 0.5.0)

### `ToolCache`

Two-stage tool-result cache: exact hash + semantic-near-hit.

Constructor: `ToolCache(threshold=0.95)`

- `__len__(/)`: Return len().
- `put(tool, args_hash, args_embedding, result, ttl_secs=3600)`
- `get(tool, args_hash, args_embedding)`
- `purge_expired()`

### `ToolCacheHit`

Cache hit returned by `ToolCache.get`.

- `kind` (attribute): Either `"exact"` or `"semantic_near_hit"`.
- `result` (attribute)
- `similarity` (attribute)

### `SessionStore`

Sliding-TTL key/value store for per-conversation working state.

Constructor: `SessionStore(ttl_secs=1800)`

- `__len__(/)`: Return len().
- `put(session_id, data)`
- `get(session_id)`
- `delete(session_id)`
- `purge_expired()`

### `PromptRegistry`

Versioned prompt registry with semantic search across the catalog.

Constructor: `PromptRegistry(dim=32, storage=None)`

- `put(name, content, metadata=None)`: Insert a new version of ``name``. Returns the assigned monotonic version number (starting at 1).
- `get(name, version_or_tag=None)`: Look up a prompt.
- `list(name)`: Every version of ``name``, ascending.
- `names()`: Every known prompt name, lex order.
- `tag(name, version, tag)`: Point ``tag`` at ``version`` of ``name``. If the tag exists it is moved.
- `untag(name, tag)`: Remove a tag. Returns True if the tag existed.
- `delete(name, version)`: Hard-delete one version of a prompt. Returns True if the version existed. The version number is never reused.
- `search(query, k=10)`: Semantic search across the catalog.
- `diff(name, version_a, version_b)`: Line diff between two versions.
- `dim` (attribute): Embedding dimensionality this registry was built with.

### `Prompt`

One persisted prompt. Returned by every `PromptRegistry` lookup.

- `tags` (attribute)
- `name` (attribute)
- `version` (attribute)
- `metadata` (attribute): Decoded `metadata`. Returned as the native Python value
- `content` (attribute)
- `created_at_unix_ns` (attribute)

### `PromptHit`

One hit from `PromptRegistry.search`. Wraps a `Prompt` with a score in `[0, 1]`: the cosine similarity, higher is closer. Changed in 0.5.1: 0.5.0 and earlier returned `1 − similarity` (lower was closer). See [Prompts](../primitives/prompts.md#search-results).

- `prompt` (attribute)
- `score` (attribute)

### `CostLedger`

Append-only token+cost ledger with per-tenant budgets.

Constructor: `CostLedger(dim=32, storage=None)`

- `record(tenant, model, tokens_in, tokens_out, cost_usd, trace_id=None, run_id=None, prompt_name=None, prompt_version=None, input_text=..., metadata=None)`: Append one cost row. Returns the assigned UUID-form id.
- `query(tenant=None, model=None, prompt_name=None, since_unix_ns=None, until_unix_ns=None, limit=0)`
- `total(tenant, since_unix_ns=None, until_unix_ns=None)`: Total spend for ``tenant`` in an optional time window.
- `aggregate(group_by, tenant=None, model=None, prompt_name=None, since_unix_ns=None, until_unix_ns=None)`: Aggregate by ``tenant`` / ``model`` / ``prompt`` / ``day`` / ``none``. Returns a list of ``(key, count, tokens_in, tokens_out, total_usd, mean_usd)`` tuples.
- `set_budget(tenant, period, amount_usd, warn_pct=0.8, metadata=None)`: Set or replace a budget for ``tenant``.
- `get_budget(tenant)`
- `delete_budget(tenant)`
- `status(tenant)`: One of ``"no_budget"`` / ``"ok"`` / ``"warning"`` / ``"exceeded"``.
- `dim` (attribute)

### `CostEntry`

One recorded LLM/tool cost row. Returned by every ledger lookup.

- `prompt_name` (attribute)
- `prompt_version` (attribute)
- `metadata` (attribute)
- `trace_id` (attribute)
- `tokens_in` (attribute)
- `input_text` (attribute)
- `recorded_at_unix_ns` (attribute)
- `tokens_out` (attribute)
- `model` (attribute)
- `tenant` (attribute)
- `id` (attribute)
- `run_id` (attribute)
- `cost_usd` (attribute)

### `Budget`

One per-tenant spending cap.

- `created_at_unix_ns` (attribute)
- `warn_pct` (attribute)
- `metadata` (attribute)
- `tenant` (attribute)
- `period` (attribute): One of: ``"daily"``, ``"weekly"``, ``"monthly"``, or
- `amount_usd` (attribute)

### `DatasetRegistry`

Versioned eval datasets with semantic row search.

Constructor: `DatasetRegistry(dim=32, storage=None)`

- `create(name, schema=None)`: Register a dataset name with an optional schema hint.
- `add(name, rows, metadata=None)`: Append a new immutable version with the supplied rows.
- `get(name, version_or_tag=None)`
- `list(name)`
- `names()`
- `tag(name, version, tag)`
- `untag(name, tag)`
- `delete(name, version)`
- `sample(name, version, n, split=None)`: Sample up to ``n`` rows from a specific version.
- `size(name, version, split=None)`
- `splits(name, version)`
- `search(query, k=10, name_filter=None)`: Semantic search across the catalog. Returns ``(dataset, version, row_id, score, text)`` tuples, best first; `score` is the cosine similarity in `[0, 1]`, higher is closer (`1 − similarity` in 0.5.0 and earlier). See [Datasets](../primitives/datasets.md#search-results).
- `dim` (attribute)

### `Dataset`

- `metadata` (attribute)
- `tags` (attribute)
- `rows` (attribute)
- `version` (attribute)
- `created_at_unix_ns` (attribute)
- `name` (attribute)
- `schema` (attribute)

### `DatasetRow`

- `annotations` (attribute)
- `split` (attribute)
- `text` (attribute)
- `data` (attribute)
- `id` (attribute)

### `EvalRegistry`

Eval runs with regressions + semantic failure clustering.

Constructor: `EvalRegistry(dim=32, storage=None)`

- `start(dataset_name, dataset_version, model, scorer, prompt_name=None, prompt_version=None, metadata=None)`
- `score(run_id, row_id, score, output_text=..., notes=None)`
- `complete(run_id)`
- `fail(run_id, reason)`
- `get(run_id)`
- `scores(run_id)`
- `list(dataset_name=None, dataset_version=None)`
- `compare(run_a, run_b)`: Returns ``(mean_delta, pass_rate_50_delta, regressed_row_count, improved_row_count, new_row_count, dropped_row_count)``.
- `cluster_failures(run_id, score_threshold=0.5, sim_threshold=0.8, max_clusters=10)`: Returns ``(representative_row_id, representative_text, member_count, mean_score)`` per cluster.
- `dim` (attribute)

### `EvalRun`

- `prompt_version` (attribute)
- `scorer` (attribute)
- `dataset_name` (attribute)
- `name` (attribute)
- `id` (attribute)
- `dataset_version` (attribute)
- `completed_at_unix_ns` (attribute)
- `summary` (attribute)
- `created_at_unix_ns` (attribute)
- `prompt_name` (attribute)
- `model` (attribute)
- `status` (attribute): One of ``"pending"`` / ``"running"`` / ``"completed"`` / ``"failed"``.
- `metadata` (attribute)

### `EvalScore`

- `notes` (attribute)
- `row_id` (attribute)
- `run_id` (attribute)
- `score` (attribute)
- `output_text` (attribute)
- `recorded_at_unix_ns` (attribute)

### `EvalSummary`

- `total_scored` (attribute)
- `mean` (attribute)
- `p90` (attribute)
- `pass_rate_50` (attribute)
- `min` (attribute)
- `max` (attribute)
- `p99` (attribute)
- `p50` (attribute)

### `ReplayRegistry`

Deterministic agent replay.

Constructor: `ReplayRegistry(storage=None)`

- `capture(trace_id, kind, input, model=None, prompt_name=None, prompt_version=None, output=None, metadata=None, span_id=...)`: Capture one invocation against ``trace_id``. Returns the assigned ordinal index.
- `get_session(trace_id)`
- `list_sessions()`
- `start(source_trace_id, mode="live", metadata=None)`: Start a new replay run.
- `step(run_id)`
- `record_output(run_id, invocation_idx, output)`
- `complete(run_id)`
- `fail(run_id, reason)`
- `set_replay_trace_id(run_id, replay_trace_id)`
- `get_run(run_id)`
- `list_runs(source_trace_id=None)`

### `ReplayInvocation`

- `span_id` (attribute)
- `input` (attribute)
- `prompt_version` (attribute)
- `idx` (attribute)
- `output` (attribute)
- `model` (attribute)
- `metadata` (attribute)
- `prompt_name` (attribute)
- `recorded_at_unix_ns` (attribute)
- `kind` (attribute): One of ``"llm_call"`` / ``"tool_call:<name>"`` / ``"other:<label>"``.

### `ReplaySession`

- `invocations` (attribute)
- `trace_id` (attribute)
- `captured_at_unix_ns` (attribute)
- `fingerprint` (attribute)

### `ReplayRun`

- `status` (attribute): One of ``"pending"`` / ``"running"`` / ``"completed"`` / ``"failed"``.
- `metadata` (attribute)
- `current_idx` (attribute)
- `id` (attribute)
- `replay_trace_id` (attribute)
- `created_at_unix_ns` (attribute)
- `source_trace_id` (attribute)
- `completed_at_unix_ns` (attribute)
- `mode` (attribute): One of ``"cached"`` / ``"live"`` / ``"stepped"``.

### `TraceStore`

Distributed-trace storage for agent observability.

Constructor: `TraceStore(storage=None)`

- `record_span(trace_id, span_id, name, parent_span_id=None, thread_id=None, kind="internal", start_unix_ns=0, end_unix_ns=None, status="unset", attributes=None)`
- `close_span(span_id, end_unix_ns, status="ok")`
- `get_trace(trace_id)`
- `subtree(span_id)`
- `thread(thread_id)`

### `Span`

- `start_unix_ns` (attribute)
- `thread_id` (attribute)
- `name` (attribute)
- `trace_id` (attribute)
- `attributes` (attribute)
- `parent_span_id` (attribute)
- `status` (attribute): One of ``"unset"`` / ``"ok"`` / ``"error"``.
- `span_id` (attribute)
- `end_unix_ns` (attribute)
- `kind` (attribute): One of ``"internal"`` / ``"server"`` / ``"client"`` /

### `ServerClient`

Typed Python facade over the DuxxDB RESP wire protocol.

Constructor: `ServerClient(url: str | None = None, *, redis_client: redis.Redis | None = None) -> None`

- `ping() -> bool`
- `close() -> None`
- `cost` (attribute)
- `datasets` (attribute)
- `evals` (attribute)
- `prompts` (attribute)
- `raw` (attribute)
- `replay` (attribute)
- `trace` (attribute)

## Server client namespaces

`ServerClient` exposes one namespace per primitive: `client.prompts`, `client.datasets`, `client.evals`, `client.replay`, `client.cost` and `client.trace`. Each wraps the matching RESP commands and returns the dataclasses listed here. `client.raw` is the underlying redis-py client.


### `CostAPI`

Wraps Phase 7.6 ``COST.*`` commands.

- `record(tenant: str, model: str, *, tokens_in: int, tokens_out: int, cost_usd: float, input_text: str | None = None, metadata: Mapping[str, Any] | None = None) -> str`
- `query(filter: Mapping[str, Any] | None = None) -> list[CostEntry]`
- `aggregate(group_by: str, filter: Mapping[str, Any] | None = None) -> list[CostBucket]`
- `total(tenant: str, *, since_unix_ns: int | None = None, until_unix_ns: int | None = None) -> float`
- `set_budget(tenant: str, period: str, amount_usd: float, *, warn_pct: float | None = None, metadata: Mapping[str, Any] | None = None) -> None`
- `get_budget(tenant: str) -> CostBudget | None`
- `delete_budget(tenant: str) -> bool`
- `status(tenant: str) -> str`
- `alerts() -> list[CostAlert]`
- `cluster_expensive(*, filter: Mapping[str, Any] | None = None, sim_threshold: float = 0.7, max_clusters: int = 10, top_n: int = 50) -> list[CostCluster]`

### `CostAlert`

CostAlert(tenant: str, status: str, spent_usd: float = 0.0, budget_usd: float = 0.0, period: Any = None, utilization: float = 0.0)

`utilization` is `spent_usd / budget_usd`. Changed in 0.5.1: added `utilization` and removed `raised_at_unix_ns`, which the server never sent.


### `CostBucket`

CostBucket(key: str, count: int = 0, tokens_in: int = 0, tokens_out: int = 0, total_usd: float = 0.0, mean_usd: float = 0.0)

Changed in 0.5.1: the fields match the server's reply. `cost_usd` (for `total_usd`) and `entries` (for `count`) remain as read-only aliases; in 0.5.0 and earlier they always read 0.


### `CostBudget`

CostBudget(tenant: str, period: Any = None, amount_usd: float = 0.0, warn_pct: float = 0.8, metadata: Any = None, created_at_unix_ns: int = 0)


### `CostCluster`

CostCluster(representative_entry_id: str, representative_input: str, total_usd: float = 0.0, members: list[Any] = <factory>)

One dict per member in `members`: `entry_id`, `cost_usd` and `similarity` (cosine similarity to the representative, 0 to 1). Changed in 0.5.1: the fields match the server's reply; in 0.5.0 and earlier `cluster_expensive()` raised `TypeError`. `representative_id`, `representative_text` and `total_cost_usd` remain as read-only aliases.


### `CostEntry`

CostEntry(id: str, tenant: str = , model: str = , tokens_in: int = 0, tokens_out: int = 0, cost_usd: float = 0.0, trace_id: str | None = None, run_id: str | None = None, prompt_name: str | None = None, prompt_version: int | None = None, input_text: str = , metadata: Any = None, recorded_at_unix_ns: int = 0)


### `Dataset`

Dataset(name: str, version: int, rows: list[DatasetRow] = <factory>, metadata: Any = None, created_at_unix_ns: int = 0, tags: list[str] = <factory>, schema: Any = None)


### `DatasetHit`

DatasetHit(dataset: str, version: int, row_id: str, score: float, text: str)

`score` is the cosine similarity in `[0, 1]`, higher is closer (`1 − similarity` in 0.5.0 and earlier).


### `DatasetRow`

DatasetRow(id: str = , text: str = , data: Any = None, split: str = , annotations: Any = None)


### `DatasetsAPI`

Wraps Phase 7.3 ``DATASET.*`` commands.

- `create(name: str, schema: Mapping[str, Any] | None = None) -> None`
- `add(name: str, rows: Iterable[Mapping[str, Any] | str], *, metadata: Mapping[str, Any] | None = None) -> int`
- `get(name: str, version_or_tag: int | str | None = None) -> Dataset | None`
- `list(name: str) -> list[Dataset]`
- `names() -> list[str]`
- `tag(name: str, version: int, tag: str) -> None`
- `untag(name: str, tag: str) -> bool`
- `delete(name: str, version: int) -> bool`
- `sample(name: str, version: int, n: int, split: str | None = None) -> list[DatasetRow]`
- `size(name: str, version: int, split: str | None = None) -> int`
- `splits(name: str, version: int) -> list[str]`
- `search(query: str, k: int = 10, name_filter: str | None = None) -> list[DatasetHit]`
- `from_recall(key: str, query: str, k: int, dataset_name: str, split: str | None = None) -> int`

### `EvalComparison`

EvalComparison(run_a: str, run_b: str, mean_delta: float = 0.0, pass_rate_50_delta: float = 0.0, regressed: list[Any] = <factory>, improved: list[Any] = <factory>, new_rows: list[str] = <factory>, dropped_rows: list[str] = <factory>)


### `EvalRun`

EvalRun(id: str, name: str = , dataset_name: str = , dataset_version: int = 0, prompt_name: str | None = None, prompt_version: int | None = None, model: str = , scorer: str = , status: str = pending, metadata: Any = None, created_at_unix_ns: int = 0, completed_at_unix_ns: int | None = None, summary: EvalSummary | None = None)


### `EvalScore`

EvalScore(run_id: str, row_id: str, score: float, notes: Any = None, output_text: str = , recorded_at_unix_ns: int = 0)


### `EvalSummary`

EvalSummary(total_scored: int = 0, mean: float = 0.0, p50: float = 0.0, p90: float = 0.0, p99: float = 0.0, min: float = 0.0, max: float = 0.0, pass_rate_50: float = 0.0)


### `EvalsAPI`

Wraps Phase 7.4 ``EVAL.*`` commands.

- `start(dataset_name: str, dataset_version: int, model: str, scorer: str, *, prompt_name: str | None = None, prompt_version: int | None = None, metadata: Mapping[str, Any] | None = None) -> str`
- `score(run_id: str, *, row_id: str, score: float, output_text: str | None = None, notes: Mapping[str, Any] | None = None) -> None`
- `complete(run_id: str) -> EvalSummary | None`
- `fail(run_id: str, reason: str) -> None`
- `get(run_id: str) -> EvalRun | None`
- `scores(run_id: str) -> list[EvalScore]`
- `list(dataset_name: str | None = None, dataset_version: int | None = None) -> list[EvalRun]`
- `compare(run_a: str, run_b: str) -> EvalComparison | None`
- `cluster_failures(run_id: str, *, score_threshold: float = 0.5, sim_threshold: float = 0.8, max_clusters: int = 10) -> list[FailureCluster]`

### `FailureCluster`

FailureCluster(representative_row_id: str, representative_text: str, members: list[Any] = <factory>, mean_score: float = 0.0)

One dict per member in `members`: `row_id`, `score` and `similarity` (cosine similarity to the representative, 0 to 1; `1 − similarity` in 0.5.0 and earlier). See [Evaluation](../primitives/eval.md#clustering-failures).


### `Prompt`

Prompt(name: str, version: int, content: str, metadata: Any = None, created_at_unix_ns: int = 0, tags: list[str] = <factory>)


### `PromptHit`

PromptHit(name: str, version: int, score: float, content: str)

`score` is the cosine similarity in `[0, 1]`, higher is closer (`1 − similarity` in 0.5.0 and earlier).


### `PromptsAPI`

Wraps Phase 7.2 ``PROMPT.*`` commands.

- `put(name: str, content: str, *, metadata: Mapping[str, Any] | None = None) -> int`
- `get(name: str, version_or_tag: int | str | None = None) -> Prompt | None`
- `list(name: str) -> list[Prompt]`
- `names() -> list[str]`
- `tag(name: str, version: int, tag: str) -> None`
- `untag(name: str, tag: str) -> bool`
- `delete(name: str, version: int) -> bool`
- `search(query: str, k: int = 10) -> list[PromptHit]`
- `diff(name: str, version_a: int, version_b: int) -> str`

### `ReplayAPI`

Wraps Phase 7.5 ``REPLAY.*`` commands.

- `capture(trace_id: str, invocation: Mapping[str, Any]) -> int`
- `start(source_trace_id: str, *, mode: str = live, overrides: Iterable[Mapping[str, Any]] | None = None, metadata: Mapping[str, Any] | None = None) -> str`
- `step(run_id: str) -> ReplayInvocation | None`
- `record(run_id: str, invocation_idx: int, output: Any) -> None`
- `complete(run_id: str) -> None`
- `fail(run_id: str, reason: str) -> None`
- `get_session(trace_id: str) -> ReplaySession | None`
- `get_run(run_id: str) -> ReplayRun | None`
- `list_sessions() -> list[ReplaySession]`
- `list_runs(source_trace_id: str | None = None) -> list[ReplayRun]`
- `diff(source_trace_id: str, replay_run_id: str) -> ReplayDiff | None`
- `set_trace(run_id: str, replay_trace_id: str) -> None`

### `ReplayDiff`

ReplayDiff(source_trace_id: str, replay_run_id: str, invocation_diffs: list[Any] = <factory>, differing_count: int = 0)

One dict per invocation in `invocation_diffs`: `idx`, `kind`, `original_output`, `replay_output` and `differs`. Changed in 0.5.1: renamed from `per_step`, which was always empty; `per_step` remains as a read-only alias.


### `ReplayInvocation`

ReplayInvocation(idx: int = 0, span_id: str = , kind: Any = None, model: str | None = None, prompt_name: str | None = None, prompt_version: int | None = None, input: Any = None, output: Any = None, metadata: Any = None, recorded_at_unix_ns: int = 0)


### `ReplayRun`

ReplayRun(id: str, source_trace_id: str = , mode: str = live, overrides: list[Any] = <factory>, status: str = pending, current_idx: int = 0, outputs: Any = None, replay_trace_id: str | None = None, metadata: Any = None, created_at_unix_ns: int = 0, completed_at_unix_ns: int | None = None)

Changed in 0.5.1: `created_at_unix_ns` replaces `started_at_unix_ns`, which was always 0; `started_at_unix_ns` remains as a read-only alias.


### `ReplaySession`

ReplaySession(trace_id: str, invocations: list[ReplayInvocation] = <factory>, fingerprint: str = , captured_at_unix_ns: int = 0)


### `Span`

Span(trace_id: str, span_id: str, parent_span_id: str | None = None, thread_id: str | None = None, name: str = , kind: str = internal, start_unix_ns: int = 0, end_unix_ns: int | None = None, status: str = unset, attributes: Any = None)


### `TraceAPI`

Wraps Phase 7.1 ``TRACE.*`` commands.

- `record(trace_id: str, span_id: str, name: str, *, parent_span_id: str | None = None, attributes: Mapping[str, Any] | None = None, start_unix_ns: int | None = None, end_unix_ns: int | None = None, status: str | None = None, kind: str | None = None, thread_id: str | None = None) -> None`
- `close(span_id: str, end_unix_ns: int, status: str | None = None) -> None`
- `get(trace_id: str) -> list[Span]`
- `subtree(span_id: str) -> list[Span]`
- `thread(thread_id: str) -> list[Span]`
- `search(filter_json: Mapping[str, Any]) -> list[Span]`
