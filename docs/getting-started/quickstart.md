# Quickstart

This page takes about five minutes. It shows both ways to use DuxxDB: embedded in Python, and as a server. The outputs shown were recorded with release 0.4.3; 0.5.0 ranks these examples the same way.

## Option A: embedded in Python

```bash
pip install duxxdb
```

```python
import hashlib, math
import duxxdb

DIM = 32

def embed(text: str) -> list[float]:
    # Toy embedder so the example runs offline. Use a real model in production.
    v = [0.0] * DIM
    for tok in text.lower().split():
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

store = duxxdb.MemoryStore(dim=DIM)
store.remember(key="user_42", text="Order #9910 arrived broken, I want a refund",
               embedding=embed("order arrived broken refund"))
store.remember(key="user_42", text="My favourite colour is blue",
               embedding=embed("favourite colour blue"))

query = "refund for broken order"
for hit in store.recall(key="user_42", query=query, embedding=embed(query), k=3):
    print(f"{hit.score:.4f}  {hit.text}")
```

```text
0.0328  Order #9910 arrived broken, I want a refund
0.0161  My favourite colour is blue
```

The refund memory ranks first in both the vector and the keyword search, so it gets the top fused score. To keep the data, open the store with `duxxdb.MemoryStore.open_at(dim=32, capacity=100_000, dir="./data")`.

## Option B: run a server

Start `duxx-server` from a [release archive](installation.md#release-binaries) or with Docker:

```bash
docker run -d --name duxxdb -p 6379:6379 ghcr.io/bankyresearch/duxxdb:v0.5.0
# or
duxx-server --addr 127.0.0.1:6379
```

Then talk to it with any Redis client. With `redis-cli`:

```text
$ redis-cli
127.0.0.1:6379> REMEMBER user_42 "Order #9910 arrived broken, I want a refund"
(integer) 1
127.0.0.1:6379> REMEMBER user_42 "My favourite colour is blue"
(integer) 2
127.0.0.1:6379> RECALL user_42 "refund for broken order" 3
1) 1) (integer) 1
   2) "0.032787"
   3) "Order #9910 arrived broken, I want a refund"
2) 1) (integer) 2
   2) "0.016129"
   3) "My favourite colour is blue"
```

Or from Python with redis-py. A 0.5.0 server accepts redis-py's default RESP3 handshake. `protocol=2` is only needed against 0.4.x servers, and it works with both:

```python
import redis

r = redis.Redis(host="localhost", port=6379, protocol=2, decode_responses=True)

r.execute_command("REMEMBER", "user_42", "Order #9910 arrived broken, I want a refund")
for mem_id, score, text in r.execute_command("RECALL", "user_42", "refund for broken order", 3):
    print(mem_id, score, text)

# Session state with a sliding 30-minute TTL
r.execute_command("SET", "session:conv-1", '{"step": 2}')

# A versioned prompt, tagged for production
r.execute_command("PROMPT.PUT", "support", "You are a friendly support agent.")
r.execute_command("PROMPT.TAG", "support", 1, "prod")
print(r.execute_command("PROMPT.GET", "support", "prod"))

# Cost tracking per tenant
r.execute_command("COST.RECORD", "acme", "gpt-4o-mini", 1200, 300, 0.0009)
print(r.execute_command("COST.TOTAL", "acme"))   # 0.000900
```

This server is in memory, uses the toy `hash:32` embedder and has no authentication. Before you rely on it:

- add `--storage dir:./data/duxx` to keep data; traces, prompts, datasets, evals, replay and cost go under `./data/duxx/phase7` ([Persistence](../concepts/persistence.md));
- use `--embedder openai:text-embedding-3-small` or a Cohere model for semantic recall ([Embeddings](../concepts/embeddings.md));
- set `--token` and TLS for anything beyond localhost ([Security](../operations/security.md)).

## Next steps

- [Agent primitives](../primitives/index.md): what each primitive is for.
- [Hybrid recall](../concepts/hybrid-recall.md): how ranking works and its limits.
- [MCP](../surfaces/mcp.md): give Claude Desktop or Claude Code a memory.
- [The Duxx Stack](duxx-stack.md): use DuxxDB as the memory of Duxx-AI agents.
