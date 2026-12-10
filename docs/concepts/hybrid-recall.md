# Hybrid recall

`RECALL` (and `recall` on every surface) runs two searches over your memories and merges them:

1. **Vector search.** An HNSW graph finds memories whose embeddings are closest to the query embedding by cosine similarity. This catches paraphrases: "refund for a broken order" finds "the package arrived damaged".
2. **Keyword search.** A tantivy BM25 index finds memories containing the query's words. This catches exact terms that embeddings blur: order numbers, names, error codes.
3. **Fusion.** Reciprocal Rank Fusion (RRF) combines the two ranked lists into one.

## How fusion scores work

Each memory gets, from each list it appears in:

```text
score = Σ  1 / (60 + rank)
```

`rank` starts at 1, and 60 is the standard RRF constant. Only ranks matter; the raw cosine and BM25 scores are discarded. So:

| Situation | Score |
|---|---|
| Ranked first by both searches | 2/61 ≈ 0.0328 |
| Ranked first by one search only | 1/61 ≈ 0.0164 |
| Ranked tenth by one search only | 1/70 ≈ 0.0143 |

Scores are only meaningful for ordering hits within one result. They aren't similarities, they don't run from 0 to 1, and they can't be compared across queries. Don't use a fixed score threshold to decide whether a memory is "relevant".

## The settings

| Setting | Value | Where it comes from |
|---|---|---|
| RRF constant | 60 | Fixed (`DEFAULT_RRF_K` in `duxx-query`). |
| Candidates per search | `max(3 × k, 32)`; `max(8 × k, 128)` with a filter | Fixed. Each search returns this many before fusion. |
| `k` (results returned) | 10 by default | Per call. MCP caps it at 100. |
| Vector index | `hnsw_rs` graph | `DUXX_VECTOR_INDEX=compact` selects the compact graph for persistent stores. See [Vector index](#vector-index). |
| HNSW `M` (links per node) | 16 | Fixed at build time. |
| HNSW `ef_construction` | 200 | Fixed at build time. |
| HNSW `ef_search` | 64 (`hnsw_rs`); 256 (compact) | Fixed for `hnsw_rs`. `DUXX_VECTOR_EF` sets it for the compact graph. |
| Vector distance | cosine | Fixed. |
| BM25 tokenizer | tantivy default (split on non-alphanumerics, lowercase, drop words ≥ 40 bytes) | `DUXX_TEXT_TOKENIZER=words` keeps Indian-script combining marks and words up to 100 bytes. |

None of the fusion settings can be changed at runtime. If you need a different balance, for example vector-only ranking, run your own search on the embeddings you store.

!!! info "Changing `DUXX_TEXT_TOKENIZER`"
    The `words` tokenizer was added in 0.4.3. Changing the tokenizer on an existing `dir:` store recreates the text index empty, and it's refilled from the rows when the store opens. `INFO` reports the tokenizer in use as `text_tokenizer` (`default` or `duxx_words`).

## Vector index

DuxxDB has two HNSW implementations. Both search by cosine similarity with the same graph descent.

| | `hnsw_rs` (default) | Compact (`DUXX_VECTOR_INDEX=compact`) |
|---|---|---|
| Vector storage | `f32` | `dim` signed bytes plus one `f32` scale per vector, after normalising to unit length |
| Graph links | One heap object per point, neighbours allocated separately | Layer-0 neighbours in one flat `u32` array (32 slots per point); upper layers in a map |
| Memory per 128-d point | about 2.5 KB of graph on top of the vector | about 270 bytes, vector included |
| Capacity | Fixed when the graph is created (100,000 for the servers) | Grows as needed |
| Search breadth (`ef`) | 64 | 256, or `DUXX_VECTOR_EF` |
| On disk | `duxx_hnsw.hnsw.graph`, `duxx_hnsw.hnsw.data` and `duxx_hnsw.meta.json` | One file, `duxx_compact.chn` |

The compact graph keeps the query in `f32` and scores it against the stored bytes, so the ranking stays close to exact `f32` cosine. Quantisation still costs some accuracy. On a sample of 25,000 128-d vectors, recall@10 against exact cosine was 0.81 at `ef` 64, 0.93 at 256 and 0.98 at 1024. Higher `ef` costs more time per search.

`DUXX_VECTOR_INDEX` is read when a store is opened with persistent storage: `--storage dir:` or `redb:` on the servers, `open_at` in the embedded APIs. In-memory stores always use `hnsw_rs`. Both kinds keep their files in the `hnsw` directory of a `dir:` store. Switching kinds leaves the other kind's files in place. If the chosen kind has no files yet, its index starts empty and is filled from the row store as the store opens; if it has older files, they're loaded and only the missing rows are added. `INFO` reports `vector_index` (`hnsw` or `compact`) and, for the compact graph, `vector_index_bytes`. New in 0.5.0.

## Things to know

- **Recall is scoped to the key.** `RECALL alice ...` searches only memories stored under `alice`. A key with few memories isn't crowded out by larger keys. Changed in 0.5.0: in 0.4.x and earlier, recall searched every key. See [Memory](../primitives/memory.md#keys-and-isolation).
- **Query text is parsed as a tantivy query.** Words are OR-ed together. Syntax such as `AND`, `-word`, `"phrases"` and `field:value` is interpreted. If the text doesn't parse (an unbalanced quote, or a colon that reads as a field name), the keyword search uses the query's plain words instead. Before 0.4.3 it returned nothing.
- **The embedder sets the quality ceiling.** With the `hash` embedder the "vector" side is also just word overlap, so recall is effectively keyword-only. Use a real model for semantic recall; see [Embeddings](embeddings.md).
- **Deletes leave tombstones.** `forget` and eviction mark rows deleted, but HNSW nodes stay in the graph until `COMPACT`, and a high tombstone ratio degrades recall. By default the store compacts automatically when tombstones exceed 20% of live rows.
- **Recall reinforces memories.** Each recall increments the `access_count` of the rows it returns, which helps frequently used memories survive cap eviction. Turn it off with `set_reinforce_on_recall(False)`.

## Filtered recall

`RECALL.FILTER` on RESP, and the `kind` / `tags_any` / `within_secs` arguments elsewhere, filter candidates by metadata **before** fusion, so you still get up to `k` matching results. See [RESP commands](../reference/resp-commands.md#recallfilter).

## Importance decay (Rust only)

The Rust `MemoryStore::recall_decayed` multiplies each RRF score by the memory's effective importance, `importance × 2^(−age / half_life)`, so older and less important memories sink. No server command exposes it.
