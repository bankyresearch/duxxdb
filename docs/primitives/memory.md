# Memory

`MemoryStore` (crate `duxx-memory`) is long-term memory for an agent:
you store short pieces of text with an embedding, then get the most
relevant ones back for a new query. Recall is hybrid: a vector search
(HNSW) and a keyword search (BM25) run side by side and their rankings
are fused with Reciprocal Rank Fusion. See
[Hybrid recall](../concepts/hybrid-recall.md) for how the scores are
computed.

Use memory for facts that should outlive a single conversation: user
preferences, past decisions, summaries of earlier sessions. For scratch
state that should expire, use [Sessions](sessions.md) instead.

!!! info "Release status"
    Version 0.4.3 (PyPI and the release binaries, built from the
    `release/0.4.x` branch) has `remember`, `recall`, forget by id in the
    embedded bindings and MCP, compaction and the row cap. Items marked
    **Unreleased (on master)** below were added on `master` after that:
    metadata, idempotency keys, batch writes, filtered recall, scans,
    erasure by key or age, retention windows and usage reinforcement.
    On a 0.4.3 server the new commands return `ERR unknown command`.

## Data model

Each memory is one row:

| Field | Meaning |
|---|---|
| `id` | Integer assigned by the store, increasing with insertion order. |
| `key` | A string you choose, usually a user or agent id. See [Keys](#keys-are-not-partitions). |
| `text` | The memory content. Indexed for BM25. |
| `embedding` | A vector of the store's dimension. Indexed for vector search. |
| `importance` | Base importance, default `1.0`. Decays with age; used when the row cap evicts. |
| `created_at_unix_ns` | Wall-clock insert time. |
| `kind` | Optional free-form type, for example `"episodic"` or `"semantic"`. Unreleased (on master). |
| `tags` | Optional list of labels for filtering. Unreleased (on master). |
| `provenance` | Optional source id or URL. Unreleased (on master). |
| `access_count` | How many times `recall` has returned the row. Unreleased (on master). |

When you go through `duxx-server`, `duxx-grpc` or `duxx-mcp`, the server
computes embeddings with its configured embedder, so you send only text.
In the embedded bindings you pass the embedding yourself. See
[Embeddings](../concepts/embeddings.md).

## Keys are not partitions

Every memory carries a `key`, and every recall call takes one. In the
0.4.x releases (0.4.3 included) the key **does not restrict recall**:
`MemoryStore::recall` ignores it and searches every row in the store.
The MCP tool schema says the same thing: the `recall` key is "currently
informational".

The key is stored with the row, returned in results, and used by
erasure (`forget_by_key`, `FORGET.KEY`, gRPC `Erase`). It is not an
isolation boundary.

If different users or tenants must never see each other's memories:

- use a separate `MemoryStore` per user or tenant in embedded mode, or
- run a separate `duxx-server` per tenant. Access tokens control who
  can run which commands (see [Security](../operations/security.md)),
  but they do not split the memory store.

!!! info "Fixed on `master` (unreleased)"
    Since PR #62, recall on `master` is scoped to the key on every surface (RESP, gRPC, MCP, the bindings), and a key with few rows is not crowded out by larger ones. The Rust API keeps an explicit cross-key path, `MemoryStore::recall_all_keys`. The 0.4.x releases still behave as described above.

## Store and recall

=== "Python"

    ```python
    import duxxdb

    def embed(text: str, dim: int = 4) -> list[float]:
        # Stand-in embedder for the example. Use a real model in practice.
        v = [0.0] * dim
        for i, ch in enumerate(text.lower()):
            v[i % dim] += ord(ch) / 1000.0
        return v

    store = duxxdb.MemoryStore(dim=4)   # capacity defaults to 100_000
    store.remember(key="alice", text="Alice prefers window seats",
                   embedding=embed("Alice prefers window seats"))
    store.remember(key="bob", text="Bob prefers aisle seats",
                   embedding=embed("Bob prefers aisle seats"))

    hits = store.recall(key="alice", query="seat preference",
                        embedding=embed("seat preference"), k=3)
    for h in hits:
        print(h.id, h.key, round(h.score, 4), h.text)
    ```

    With 0.4.3 this prints both rows, including Bob's, because recall
    is not filtered by key. Each hit has `id`, `key`, `text` and `score`.
    On master, hits also carry `importance`, `kind`, `tags`,
    `provenance` and `access_count`.

=== "RESP"

    ```text
    127.0.0.1:6379> REMEMBER alice I prefer window seats on flights
    (integer) 1
    127.0.0.1:6379> RECALL alice "seat preference" 5
    1) 1) (integer) 1
       2) "0.016393"
       3) "I prefer window seats on flights"
    ```

    `REMEMBER key text...` joins every argument after the key with
    spaces, so the text does not need quoting. `RECALL key query [k]`
    defaults to `k = 10` and replies with `[id, score, text]` triples;
    the score is a string with six decimals.

=== "Node"

    ```js
    const { MemoryStore } = require('duxxdb');

    const store = new MemoryStore(4);          // capacity defaults to 100000
    store.remember('alice', 'Alice prefers window seats', [0.1, 0.2, 0.3, 0.4]);
    const hits = store.recall('alice', 'seat preference', [0.1, 0.2, 0.3, 0.4], 5);
    for (const h of hits) console.log(h.id, h.key, h.score, h.text);
    ```

    The Node binding exposes `remember`, `recall`, `dim` and `len` only.

=== "gRPC"

    ```text
    duxx.v1.Duxx/Remember  {"key": "alice", "text": "I prefer window seats"}
    duxx.v1.Duxx/Recall    {"key": "alice", "query": "seat preference", "k": 5}
    ```

    Leave `embedding` empty to use the server's embedder. `k = 0` means
    the default of 10. See the [gRPC reference](../reference/grpc-api.md).

=== "MCP"

    ```json
    {"name": "remember", "arguments": {"key": "alice", "text": "I prefer window seats"}}
    {"name": "recall",   "arguments": {"key": "alice", "query": "seat preference", "k": 5}}
    ```

    `k` defaults to 10 and accepts 1 to 100.

=== "Rust"

    ```rust
    use duxx_memory::MemoryStore;

    let store = MemoryStore::with_capacity(4, 100_000);
    let id = store.remember("alice", "Alice prefers window seats", vec![0.1, 0.2, 0.3, 0.4])?;
    let hits = store.recall("alice", "seat preference", &[0.1, 0.2, 0.3, 0.4], 5)?;
    for h in hits {
        println!("{} {:.4} {}", h.memory.id, h.score, h.memory.text);
    }
    ```

    `MemoryStore::new(dim)` uses a capacity of 100 000.
    `recall_decayed(key, query, vec, k, half_life)` reranks hits by
    time-decayed importance.

## Metadata, idempotency and batch writes

!!! info "Unreleased"
    Available on master; not in 0.4.3.

A memory can carry `importance`, `kind`, `tags` and `provenance`. All
are optional; `importance` defaults to `1.0`. An idempotency key makes
retries safe: a repeat call with the same key within 24 hours returns
the original id instead of inserting a duplicate.

=== "Python"

    ```python
    mid = store.remember(
        key="alice", text="Alice is vegetarian", embedding=embed("Alice is vegetarian"),
        importance=2.0, kind="semantic", tags=["food"], provenance="chat:2024-05-01",
    )
    same = store.remember(key="alice", text="Order 42 refunded",
                          embedding=embed("Order 42 refunded"),
                          idempotency_key="req-42")
    ids = store.remember_batch([
        ("alice", "likes jazz", embed("likes jazz")),
        ("alice", "lives in Lisbon", embed("lives in Lisbon")),
    ])
    ```

    `idempotency_key` and the metadata arguments are mutually exclusive:
    metadata is ignored on an idempotent call.

=== "RESP"

    ```text
    REMEMBER.META alice '{"importance":2.0,"kind":"semantic","tags":["food"]}' Alice is vegetarian
    REMEMBER.IDEM req-42 alice Order 42 refunded
    REMEMBER.BATCH alice "likes jazz" "lives in Lisbon"
    ```

    `REMEMBER.META key json_meta text...` takes a JSON object with any of
    `importance`, `kind`, `tags`, `provenance`.
    `REMEMBER.IDEM idempotency_key key text...` returns the original id
    on a retry. `REMEMBER.BATCH key text [text ...]` stores every text
    under one key and returns an array of ids.

=== "gRPC"

    `RememberRequest` has `idempotency_key`, `importance`, `kind`,
    `tags` and `provenance` fields (an `importance` of `0` means the
    default `1.0`). `RememberBatch` takes a list of `RememberItem`
    (`key`, `text`, optional `embedding`) and returns the ids.

=== "Rust"

    ```rust
    use duxx_memory::MemoryMeta;

    let meta = MemoryMeta {
        importance: Some(2.0),
        kind: Some("semantic".into()),
        tags: vec!["food".into()],
        provenance: None,
    };
    let id = store.remember_with("alice", "Alice is vegetarian", emb, meta)?;
    let same = store.remember_idempotent("alice", "Order 42 refunded", emb2, "req-42")?;
    let ids = store.remember_batch(vec![("alice".into(), "likes jazz".into(), emb3)])?;
    ```

    `set_idempotency_ttl(Duration)` changes the 24-hour window.

## Filtered recall

!!! info "Unreleased"
    Available on master; not in 0.4.3.

A structured filter is applied before rank fusion, so the `k` results
all match it. Every condition you set must hold.

| Filter | Matches |
|---|---|
| `kind` | rows whose `kind` equals this string |
| `tags_any` | rows carrying at least one of these tags |
| `within_secs` | rows created in the last N seconds |

=== "Python"

    ```python
    hits = store.recall(key="alice", query="diet", embedding=embed("diet"),
                        k=5, kind="semantic", tags_any=["food"], within_secs=86400)
    ```

=== "RESP"

    ```text
    RECALL.FILTER alice '{"kind":"semantic","tags_any":["food"],"within_secs":86400}' diet 5
    ```

    Same reply shape as `RECALL`.

=== "gRPC"

    Set `filter_kind`, `filter_tags_any` and `filter_within_secs` on
    `RecallRequest`. Empty or zero fields are ignored.

=== "Rust"

    `recall_filtered(key, query, vec, k, &RecallFilter { .. })`. The Rust
    `RecallFilter` uses `min_created_at_unix_ns` and
    `max_created_at_unix_ns` instead of `within_secs`.

## Listing every memory

!!! info "Unreleased"
    Available on master; not in 0.4.3.

A scan pages through all rows in id order and stays stable while new
rows are inserted. Start at cursor `0` and stop when there is no next
cursor.

=== "Python"

    ```python
    cursor, page = store.scan(0, 100)      # defaults: cursor=0, limit=10
    rows = list(page)
    while cursor is not None:
        cursor, page = store.scan(cursor, 100)
        rows += page
    ```

=== "RESP"

    ```text
    MEMORY.SCAN 0 100
    ```

    The reply is `[next_cursor, [[id, key, text], ...]]`. `count`
    defaults to 10; `next_cursor` is an empty string once the scan is
    done.

=== "gRPC"

    `Scan` takes `cursor` and `limit` (`0` means 10) and returns
    `memories`, `next_cursor` and `has_more`.

=== "Rust"

    `scan(after, limit)` returns `(Vec<Memory>, Option<u64>)`.

## Forgetting and erasure

There are three ways to remove memories:

| Operation | Removes | Python | RESP | gRPC | MCP |
|---|---|---|---|---|---|
| Forget by id | one row | `forget(id)` | `FORGET id` (unreleased) | no | `forget` |
| Erase by key | every row with that key | `forget_by_key(key)` (unreleased) | `FORGET.KEY key` (unreleased) | `Erase` with `key` (unreleased) | `forget_by_key` (unreleased) |
| Erase by age | rows older than N seconds | `forget_older_than(seconds)` (unreleased) | `FORGET.OLDER seconds` (unreleased) | `Erase` with `older_than_secs` (unreleased) | no |

`forget` returns whether the id existed (`:1` or `:0` on RESP). Erasure
by key or age returns the number of rows removed.

A removed row disappears from recall at once and is deleted from durable
storage. Its entries in the vector and text indexes stay behind as
*tombstones* until the next compaction. For a GDPR erasure with no
recoverable trace, call compact after erasing:

=== "Python"

    ```python
    removed = store.forget_by_key("alice")   # unreleased (on master)
    store.compact()
    ```

=== "RESP"

    ```text
    FORGET.KEY alice
    COMPACT
    ```

    `FORGET.KEY` is unreleased (on master); `COMPACT` is in 0.4.3.

=== "gRPC"

    ```text
    duxx.v1.Duxx/Erase    {"key": "alice"}
    duxx.v1.Duxx/Compact  {}
    ```

=== "MCP"

    ```json
    {"name": "forget_by_key", "arguments": {"key": "alice"}}
    {"name": "compact", "arguments": {}}
    ```

### Retention window

!!! info "Unreleased"
    Available on master; not in 0.4.3.

`set_retention(seconds)` keeps a rolling window: after every write,
rows older than the window are purged. Pass `None` to keep rows forever
(the default).

```python
store.set_retention(30 * 24 * 3600)   # keep 30 days
```

## Compaction

`compact()` rebuilds the vector and text indexes from the surviving rows
and returns how many tombstones it reclaimed. Tombstones degrade recall
quality as they pile up, so the store also compacts on its own: when a
write pushes the tombstone ratio, `(indexed - live) / live`, past the
auto-compaction threshold (default `0.20`).

| Python | Purpose |
|---|---|
| `compact()` | Compact now; returns tombstones reclaimed. |
| `tombstone_ratio()` | Current ratio; `0.0` right after a compaction. |
| `compactions_total()` | Manual plus automatic compactions since start. |
| `set_auto_compact_ratio(ratio)` | Change the threshold; `None` disables auto-compaction. |
| `auto_compact_ratio()` | Current threshold, or `None`. |

On the server, `COMPACT` (RESP), `Compact` (gRPC) and `compact` (MCP)
do the same. `duxx-server --auto-compact-ratio R` (or
`DUXX_AUTO_COMPACT_RATIO`; `off` disables) sets the threshold; that flag
is unreleased (on master).

## Row cap and eviction

You can cap the number of rows. Once the cap is exceeded, each write
evicts the rows with the lowest retention score until the count is back
at the cap.

```python
store.set_max_rows(50_000)          # None removes the cap (default)
store.set_eviction_half_life(3600)  # seconds; default 24 hours
print(store.max_rows(), store.evictions_total())
```

On the server, use `duxx-server --max-memories N` or
`DUXX_MAX_MEMORIES=N`.

The score is the row's importance, decayed with age:

```text
effective_importance = importance * 2^(-age / half_life)
```

So with equal importance the oldest rows go first, and a row stored with
`importance=2.0` survives longer than one stored with the default `1.0`.

### Usage-reinforced retention

!!! info "Unreleased"
    Available on master; not in 0.4.3.

On master, eviction uses a *utility* score that also rewards rows that
recall actually returns:

```text
utility        = effective_importance * (1 + access_count * recall_recency)
recall_recency = 2^(-time_since_last_recall / half_life)   (0 if never recalled)
```

Every `recall` increments `access_count` on the rows it returns. A row
that is never recalled keeps `utility == effective_importance`, so the
behavior above is unchanged until a row is used. A low-importance row
that keeps being recalled can outlast a high-importance row that never
is.

The counters are kept in memory only and reset to 0 when the process
restarts. To make recall strictly read-only, turn reinforcement off:

```python
store.set_reinforce_on_recall(False)   # default True
```

## Persistence

`MemoryStore(dim)` lives in memory only. To keep rows across restarts,
open a store on disk:

=== "Python"

    ```python
    store = duxxdb.MemoryStore.open_at(dim=384, capacity=100_000, dir="./data/memory")
    print(store.is_persistent())   # True
    ```

=== "Rust"

    ```rust
    let store = MemoryStore::open_at(384, 100_000, "./data/memory")?;
    ```

=== "Server"

    ```text
    duxx-server --storage <spec>     # or DUXX_STORAGE
    ```

Rows, the BM25 index and the vector index all live under the
directory, so a clean shutdown and reopen skips the index rebuild. See
[Persistence](../concepts/persistence.md) for storage specs and recovery
after a crash.

The 0.4.x release line also has two server settings that `master` does
not: `DUXX_LEAN_ROWS=1` (keep row text on disk instead of in RAM) and
`DUXX_TEXT_TOKENIZER=words`. They are on the release 0.4.x line only.

## Change events

Every write and removal publishes a change event on channel
`memory.<key>`. See [Pub/sub](pubsub.md).

## See also

- [Hybrid recall](../concepts/hybrid-recall.md) and
  [Data model](../concepts/data-model.md)
- [RESP commands](../reference/resp-commands.md),
  [Python API](../reference/python-api.md),
  [gRPC API](../reference/grpc-api.md), [MCP tools](../reference/mcp-tools.md)
- Duxx AI [memory guide](https://duxx-ai.readthedocs.io/en/latest/guides/memory/),
  which builds agent memory tiers on this store
