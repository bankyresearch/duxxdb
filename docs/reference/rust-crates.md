# Rust crates

DuxxDB is a Cargo workspace. The crates aren't published to crates.io, so there's no docs.rs page. Depend on them by git or path, and build the API docs locally with:

```bash
cargo doc --workspace --no-deps --open
```

To embed DuxxDB in a Rust program, see [Rust](../surfaces/rust.md).

## Workspace map

| Crate | Layer | What it holds |
|---|---|---|
| `duxx-core` | foundation | Shared `Error`, `Result`, schema and value types, config. |
| `duxx-storage` | foundation | The `Storage` trait with an in-memory and a redb-backed implementation. |
| `duxx-index` | indexing | tantivy BM25 text index and the HNSW vector index. |
| `duxx-query` | indexing | Hybrid query engine: vector and BM25 results fused with Reciprocal Rank Fusion. |
| `duxx-embed` | indexing | Embedders: `hash` (built in), OpenAI and Cohere (behind the `http` feature). |
| `duxx-memory` | primitives | `MemoryStore`, `ToolCache`, `SessionStore`. |
| `duxx-trace` | primitives | Spans, traces and threads; `TraceStore`. |
| `duxx-prompts` | primitives | Versioned prompt registry with semantic search. |
| `duxx-datasets` | primitives | Versioned eval datasets with semantic row search. |
| `duxx-eval` | primitives | Eval runs, scores, regressions and failure clustering. |
| `duxx-replay` | primitives | Agent replay sessions with per-invocation overrides. |
| `duxx-cost` | primitives | Token and cost ledger with per-tenant budgets. |
| `duxx-docs` | primitives | Document ingestion, chunking and retrieval with citations; backs the `DOC.*` commands. |
| `duxx-reactive` | primitives | Change-feed bus behind `PSUBSCRIBE` and the gRPC `Subscribe` stream. |
| `duxx-server` | servers | `duxx-server`, the RESP daemon. |
| `duxx-grpc` | servers | `duxx-grpc`, the gRPC daemon, and the `duxx.v1` proto. |
| `duxx-mcp` | servers | `duxx-mcp`, the stdio MCP server. |
| `duxx-coldtier` | tools | `duxx-export` (Parquet export) and `duxx-snapshot`. |
| `duxx-analytics` | experimental | Read-only SQL over Parquet and rows from the host, joined with memory search, for embedding in Rust programs. Only its Python package depends on it. |
| `duxx-cli` | tools | Placeholder `duxx` binary and the `chatbot_memory` example. |
| `duxx-bench` | tools | Criterion benchmarks (`cargo bench -p duxx-bench`). |
| `duxx-token` | support | Signed short-lived workspace credentials (JWT). No public server uses it; it exists for the managed control plane. |

The language bindings live outside `crates/`: `bindings/python` (PyO3), `bindings/python-analytics` (PyO3, the experimental SQL engine) and `bindings/node` (napi-rs).

## duxx-memory essentials

Most embedded use goes through `duxx_memory`.

### MemoryStore

| Function | Notes |
|---|---|
| `MemoryStore::new(dim)` | In memory, default capacity. |
| `MemoryStore::with_capacity(dim, capacity)` | In memory, sized HNSW. |
| `MemoryStore::with_storage(dim, capacity, storage)` | Rows in any `Arc<dyn Storage>`, for example `RedbStorage`. Indexes are rebuilt from rows on open. |
| `MemoryStore::open_at(dim, capacity, dir)` | Fully persistent directory: rows, BM25 index and HNSW dump. |
| `remember(key, text, embedding) -> Result<u64>` | `embedding.len()` must equal `dim()`. |
| `recall(key, query_text, query_vec, k) -> Result<Vec<MemoryHit>>` | Hybrid recall over the rows stored under `key`, best first. Changed in 0.5.0: in 0.4.x the key didn't filter results. |
| `recall_all_keys(query_text, query_vec, k) -> Result<Vec<MemoryHit>>` | Hybrid recall across every key. New in 0.5.0. |
| `forget(id) -> bool` | Tombstones one row. |
| `compact() -> Result<usize>` | Rebuilds the indexes without tombstones. |
| `set_max_rows(Option<usize>)`, `set_eviction_half_life(Duration)` | Soft row cap with importance-decay eviction. |
| `set_auto_compact_ratio(Option<f32>)` | Default 0.20. `None` turns auto-compaction off. |
| `len()`, `dim()`, `tombstone_ratio()`, `compactions_total()` | Introspection. |

`MemoryHit` has `memory: Memory` and `score: f32`. `Memory` has `id`, `key`, `text`, `embedding` and `importance`, among others.

!!! info "New in 0.5.0"
    `remember_with(key, text, embedding, MemoryMeta)` (importance, kind, tags, provenance), idempotent remember, structured recall filters, batch insert, `scan`, `forget_by_key`, `forget_older_than`, retention and usage reinforcement. See [Memory](../primitives/memory.md).

`with_storage` and `open_at` read `DUXX_LEAN_ROWS`, `DUXX_VECTOR_INDEX` and `DUXX_TEXT_TOKENIZER` when they open the store (`with_storage_opts` and `open_at_opts` take lean rows as an argument instead); see [Server configuration](server-config.md#network-storage-and-embedder). `is_lean()`, `vector_index_kind()`, `text_tokenizer()` and `index_memory_bytes()` report what's in effect.

### ToolCache and SessionStore

| Function | Notes |
|---|---|
| `ToolCache::new()` / `with_threshold(f32)` | Default near-hit threshold `DEFAULT_NEAR_HIT_THRESHOLD` (0.95). |
| `ToolCache::put(tool, args_hash, args_embedding, result, ttl)` | `result` is `Vec<u8>`, `ttl` a `Duration`. |
| `ToolCache::get(tool, args_hash, &args_embedding) -> Option<ToolCacheHit>` | `HitKind::Exact` or `HitKind::SemanticNearHit`. |
| `SessionStore::new()` / `with_ttl(Duration)` | Default `DEFAULT_SESSION_TTL` (30 minutes), sliding. |
| `SessionStore::put`, `put_with_ttl`, `get`, `delete`, `purge_expired` | `get` refreshes the TTL. |

## Depending on the crates

```toml
[dependencies]
duxx-memory = { git = "https://github.com/bankyresearch/duxxdb", tag = "v0.5.0" }
```

Pin a tag. `master` may carry changes made after the latest release; see [Changelog](../project/changelog.md).
