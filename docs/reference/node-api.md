# Node.js API

Reference for the Node.js and TypeScript binding in `bindings/node`. It's built with napi-rs and runs DuxxDB inside your Node process. For build steps and a walkthrough, see [Node.js / TypeScript](../surfaces/node.md).

!!! warning "Not on npm"
    The binding isn't published to npm. Build it from the repository, which produces `index.js`, `index.d.ts` and a platform `.node` file. It covers memory, the tool cache and sessions only. For the other primitives, use the [Python package](python-api.md) or talk to `duxx-server` over [RESP](resp-commands.md) with a Redis client such as `node-redis` or `ioredis`.

napi-rs converts Rust names to camelCase, so `purge_expired` is `purgeExpired` and `args_hash` is `argsHash` in JavaScript.

## Module exports

| Export | Kind |
|---|---|
| `MemoryStore` | class |
| `ToolCache` | class |
| `SessionStore` | class |
| `version()` | function: returns the DuxxDB crate version string |
| `MemoryHit`, `ToolCacheHit` | TypeScript object types returned by the classes |

## MemoryStore

In-process long-term memory with hybrid recall. You supply the embeddings.

| Member | Signature | Notes |
|---|---|---|
| constructor | `new MemoryStore(dim: number, capacity?: number)` | `capacity` defaults to 100000. |
| `dim` | `number` (getter) | Embedding dimension. |
| `len` | `number` (getter) | Number of stored memories. |
| `remember` | `remember(key: string, text: string, embedding: number[]): number` | Returns the new id. Throws if `embedding.length !== dim`. |
| `recall` | `recall(key: string, query: string, embedding: number[], k?: number): MemoryHit[]` | Hybrid recall, best first. `k` defaults to 10. Throws on a dimension mismatch. |

`MemoryHit` is `{ id: number, key: string, text: string, score: number }`. In 0.4.x, as in every surface, recall searches all memories and the `key` argument doesn't filter results; `master` scopes recall to the key. See [Memory](../primitives/memory.md).

The Node store is in memory only. There's no `openAt` or persistence option in this binding.

## ToolCache

Caches tool results by exact argument hash, with a fallback to semantically similar arguments.

| Member | Signature | Notes |
|---|---|---|
| constructor | `new ToolCache(threshold?: number)` | Cosine similarity needed for a near hit. Defaults to 0.95. |
| `len` | `number` (getter) | Entries in the cache, including expired ones not yet purged. |
| `put` | `put(tool: string, argsHash: number, argsEmbedding: number[], result: Buffer, ttlSecs?: number): void` | `ttlSecs` defaults to 3600. `argsHash` is a 32-bit unsigned integer you compute from the arguments. |
| `get` | `get(tool: string, argsHash: number, argsEmbedding: number[]): ToolCacheHit \| null` | `null` on a miss. |
| `purgeExpired` | `purgeExpired(): number` | Removes expired entries and returns how many. |

`ToolCacheHit` is `{ kind: "exact" | "semantic_near_hit", similarity: number, result: Buffer }`.

## SessionStore

Per-conversation key/value state with a sliding time-to-live.

| Member | Signature | Notes |
|---|---|---|
| constructor | `new SessionStore(ttlSecs?: number)` | Defaults to 1800 seconds (30 minutes). |
| `len` | `number` (getter) | Stored sessions, including expired ones not yet purged. |
| `put` | `put(sessionId: string, data: Buffer): void` | |
| `get` | `get(sessionId: string): Buffer \| null` | Refreshes the TTL. `null` if absent or expired. |
| `delete` | `delete(sessionId: string): boolean` | `true` if the session existed. |
| `purgeExpired` | `purgeExpired(): number` | Removes expired sessions and returns how many. |

## Example

```js
const { MemoryStore, SessionStore, version } = require("./index.js");

console.log(`duxxdb ${version()}`);

const store = new MemoryStore(4);
const embed = (text) => {            // toy embedder; use a real model in practice
  const v = [0, 0, 0, 0];
  for (const tok of text.toLowerCase().split(/\s+/)) {
    let h = 0;
    for (const c of tok) h = (h * 31 + c.charCodeAt(0)) | 0;
    v[((h % 4) + 4) % 4] += 1;
  }
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
};

store.remember("alice", "I lost my wallet at the cafe", embed("wallet cafe"));
for (const hit of store.recall("alice", "wallet", embed("wallet"), 3)) {
  console.log(hit.score.toFixed(4), hit.text);
}

const sessions = new SessionStore(600);
sessions.put("conv-1", Buffer.from(JSON.stringify({ step: 2 })));
console.log(JSON.parse(sessions.get("conv-1").toString()));
```
