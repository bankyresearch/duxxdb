# Tool cache

`ToolCache` (crate `duxx-memory`, module `tool_cache`) stores the results
of expensive tool calls such as a web search, a slow API or an LLM
summarization, so an agent can reuse a result instead of calling the
tool again. It matches calls whose arguments are *equivalent*, not only
identical.

## How a lookup works

Each entry is stored under a tool name and an `args_hash` (a 64-bit hash
you compute from the arguments), together with an embedding of the
arguments and the result bytes. A lookup has two stages:

1. **Exact hit.** Same tool name and same `args_hash`, and the entry has
   not expired. Returned with `kind = "exact"` and `similarity = 1.0`.
2. **Semantic near-hit.** Otherwise the cache compares the query
   embedding with every cached argument embedding for that tool and
   takes the most similar one whose cosine similarity is at least the
   threshold (default `0.95`). Returned with
   `kind = "semantic_near_hit"` and the measured similarity.

If neither stage matches, or the best match has expired, the lookup is a
miss.

## Data model

| Field | Meaning |
|---|---|
| tool name | Groups entries; near-hits only compare within one tool. |
| `args_hash` | 64-bit hash of the canonical arguments (32-bit in Node). |
| `args_embedding` | Vector used for near-hit matching. Any dimension, as long as you are consistent per tool. |
| `result` | Opaque bytes. You choose the serialization. |
| TTL | Per entry, default 3600 seconds. Expired entries are never returned. |

`put` with the same tool and hash overwrites the previous entry.
Expired entries stay in memory until you call `purge_expired()`, which
returns how many it removed. The cache is in-memory only; nothing is
persisted.

## Where it is available

The tool cache is available embedded (Rust, Python, Node) and as two MCP
tools. **It has no RESP or gRPC commands**, so it is not reachable
through `duxx-server` or `duxx-grpc`.

## Usage

=== "Python"

    ```python
    import hashlib, json
    import duxxdb

    def embed(text: str, dim: int = 4) -> list[float]:
        # Stand-in embedder for the example. Use a real model in practice.
        v = [0.0] * dim
        for i, ch in enumerate(text.lower()):
            v[i % dim] += ord(ch) / 1000.0
        return v

    def args_hash(args: dict) -> int:
        canon = json.dumps(args, sort_keys=True)
        return int.from_bytes(hashlib.sha256(canon.encode()).digest()[:8], "little")

    cache = duxxdb.ToolCache(threshold=0.95)      # 0.95 is the default

    args = {"q": "weather in Paris"}
    cache.put("web_search", args_hash(args), embed(args["q"]),
              b'{"temp_c": 18}', ttl_secs=600)    # ttl_secs defaults to 3600

    hit = cache.get("web_search", args_hash(args), embed(args["q"]))
    print(hit.kind, hit.similarity, hit.result)   # exact 1.0 b'{"temp_c": 18}'

    near = {"q": "weather in paris"}
    hit = cache.get("web_search", args_hash(near), embed(near["q"]))
    print(hit.kind)                               # semantic_near_hit

    print(len(cache), cache.purge_expired())
    ```

    `get` returns a `ToolCacheHit` (`kind`, `similarity`, `result`) or
    `None` on a miss.

=== "Node"

    ```js
    const { ToolCache } = require('duxxdb');

    const cache = new ToolCache(0.95);           // threshold defaults to 0.95
    const emb = [0.1, 0.2, 0.3, 0.4];
    cache.put('web_search', 12345, emb, Buffer.from('{"temp_c":18}'), 600);
    const hit = cache.get('web_search', 12345, emb);   // null on a miss
    if (hit) console.log(hit.kind, hit.similarity, hit.result.toString());
    console.log(cache.len, cache.purgeExpired());
    ```

    In Node `argsHash` is a 32-bit unsigned integer and `ttlSecs`
    defaults to 3600.

=== "MCP"

    ```json
    {"name": "tool_cache_put",
     "arguments": {"tool": "web_search", "args": "{\"q\":\"weather in Paris\"}",
                   "output": "{\"temp_c\":18}"}}
    {"name": "tool_cache_get",
     "arguments": {"tool": "web_search", "args": "{\"q\":\"weather in Paris\"}"}}
    ```

    The second call returns
    `{"hit":true,"kind":"exact","output":"{\"temp_c\":18}","similarity":1.0}`,
    or `{"hit":false}` on a miss. `duxx-mcp` hashes and embeds the `args`
    string for you (with the embedder set by `DUXX_EMBEDDER`, default
    `hash:32`), uses the default threshold of 0.95, and stores every entry
    with a one-hour TTL. Pass `args` in a canonical form (for example,
    JSON with sorted keys) so equal arguments hash equally.

=== "Rust"

    ```rust
    use duxx_memory::ToolCache;
    use std::time::Duration;

    let cache = ToolCache::new();                 // or ToolCache::with_threshold(0.9)
    cache.put("web_search", 42, emb.clone(), b"{\"temp_c\":18}".to_vec(),
              Duration::from_secs(600))?;
    if let Some(hit) = cache.get("web_search", 42, &emb) {
        println!("{:?} {}", hit.kind, hit.similarity);
    }
    ```

## Choosing a threshold

A higher threshold returns fewer, safer near-hits. Near-hit quality
depends entirely on the embedding you pass for the arguments: with a
weak embedder, unrelated arguments can look similar. Keep the default
`0.95` unless you have measured your embedder, and use exact hashing
alone (a threshold above `1.0`) for tools where a near match is never
acceptable.

## See also

- [Memory](memory.md) for long-term facts and [Sessions](sessions.md)
  for per-conversation state
- [Embeddings](../concepts/embeddings.md)
- [MCP surface](../surfaces/mcp.md) and [MCP tools](../reference/mcp-tools.md)
