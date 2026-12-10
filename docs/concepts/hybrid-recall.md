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
| Candidates per search | `max(3 × k, 32)` | Fixed. Each search returns this many before fusion. |
| `k` (results returned) | 10 by default | Per call. MCP caps it at 100. |
| HNSW `M` (links per node) | 16 | Fixed at build time. |
| HNSW `ef_construction` | 200 | Fixed at build time. |
| HNSW `ef_search` | 64 | Fixed at build time. |
| Vector distance | cosine | Fixed. |
| BM25 tokenizer | tantivy default (split on non-alphanumerics, lowercase, drop words ≥ 40 bytes) | On the 0.4.x releases from 0.4.3, `DUXX_TEXT_TOKENIZER=words` keeps Indian-script combining marks and words up to 100 bytes. |

None of the fusion settings can be changed at runtime. If you need a different balance, for example vector-only ranking, run your own search on the embeddings you store.

!!! info "`DUXX_TEXT_TOKENIZER` is on the 0.4.x line only"
    The `words` tokenizer shipped in 0.4.3 from the `release/0.4.x` branch and isn't on `master`. Changing the tokenizer on an existing `dir:` store recreates the text index empty, and it's refilled from the rows when the store opens.

## Things to know

- **The key doesn't filter in 0.4.x.** `RECALL alice ...` searches every memory, including other keys'. On `master` (unreleased) recall is scoped to the key. Keep tenants apart by running separate stores or servers. See [Memory](../primitives/memory.md).
- **Query text is parsed as a tantivy query.** Words are OR-ed together. Syntax such as `AND`, `-word`, `"phrases"` and `field:value` is interpreted. If the text doesn't parse (an unbalanced quote, for example), the keyword search returns nothing and the results come from vector search alone, without an error.
- **The embedder sets the quality ceiling.** With the `hash` embedder the "vector" side is also just word overlap, so recall is effectively keyword-only. Use a real model for semantic recall; see [Embeddings](embeddings.md).
- **Deletes leave tombstones.** `forget` and eviction mark rows deleted, but HNSW nodes stay in the graph until `COMPACT`, and a high tombstone ratio degrades recall. By default the store compacts automatically when tombstones exceed 20% of live rows.
- **Recall reinforces memories (master only).** On `master`, each recall increments the `access_count` of the rows it returns, which helps frequently used memories survive cap eviction. Turn it off with `set_reinforce_on_recall(False)`.

## Filtered recall (master only)

`RECALL.FILTER` on RESP, and the `kind` / `tags_any` / `within_secs` arguments elsewhere, filter candidates by metadata **before** fusion, so you still get up to `k` matching results. See [RESP commands](../reference/resp-commands.md#recallfilter).

## Importance decay (Rust only)

The Rust `MemoryStore::recall_decayed` multiplies each RRF score by the memory's effective importance, `importance × 2^(−age / half_life)`, so older and less important memories sink. No server command exposes it.
