# Python

`pip install duxxdb` gives you two things:

- **Embedded classes** that run the DuxxDB engine inside your Python process: `MemoryStore`, `ToolCache`, `SessionStore`, `PromptRegistry`, `DatasetRegistry`, `EvalRegistry`, `ReplayRegistry`, `TraceStore` and `CostLedger`.
- **`ServerClient`**, a typed client for a running `duxx-server`, built on redis-py.

Every class and method is listed in the [Python API reference](../reference/python-api.md).

## Install

```bash
pip install duxxdb            # embedded classes
pip install duxxdb redis      # add redis-py for ServerClient
```

PyPI ships prebuilt wheels, so you don't need a Rust toolchain. The current release is 0.5.0; pin it with `pip install duxxdb==0.5.0`.

## Memory

The embedded `MemoryStore` takes embeddings you compute. Here's a complete example with a toy embedder:

```python
import hashlib, math
import duxxdb

DIM = 32

def embed(text: str) -> list[float]:
    # Toy embedder for the example. Use a real model in production.
    v = [0.0] * DIM
    for tok in text.lower().split():
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

store = duxxdb.MemoryStore(dim=DIM)
store.remember(key="user_42", text="Order #9910 arrived broken, I want a refund", embedding=embed("order arrived broken refund"))
store.remember(key="user_42", text="My favourite colour is blue", embedding=embed("favourite colour blue"))

query = "refund for broken order"
for hit in store.recall(key="user_42", query=query, embedding=embed(query), k=3):
    print(f"{hit.score:.4f}  {hit.text}")
```

Output:

```text
0.0328  Order #9910 arrived broken, I want a refund
0.0161  My favourite colour is blue
```

Scores are Reciprocal Rank Fusion scores, not similarities; see [Hybrid recall](../concepts/hybrid-recall.md). For real embeddings, call your model (OpenAI, Cohere, sentence-transformers) and pass its vectors with `dim` set to match.

### Persistence

```python
store = duxxdb.MemoryStore.open_at(dim=32, capacity=100_000, dir="./data/memory")
```

The rows and both indexes live in the directory. Reopening it restores the store.

## Tool cache and sessions

```python
cache = duxxdb.ToolCache(threshold=0.95)
cache.put("weather", 1234, embed("weather paris"), b'{"temp": 18}', ttl_secs=600)
hit = cache.get("weather", 1234, embed("weather paris"))
print(hit.kind, hit.result)          # exact b'{"temp": 18}'

sessions = duxxdb.SessionStore(ttl_secs=1800)
sessions.put("conv-1", b'{"step": 2}')
print(sessions.get("conv-1"))        # b'{"step": 2}'
```

The second argument to `put` and `get` is a hash of the tool arguments that you compute, for example from canonical JSON. A different hash with a similar embedding can still return a `semantic_near_hit`.

## Prompts, cost and the other registries

The registries embed text themselves with the built-in hashing embedder, so you pass only text:

```python
prompts = duxxdb.PromptRegistry(dim=32)
v2 = prompts.put("support", "You are a friendly support agent.")
prompts.tag("support", v2, "prod")
print(prompts.get("support", "prod").content)

ledger = duxxdb.CostLedger(dim=32)
ledger.record(tenant="acme", model="gpt-4o-mini", tokens_in=1200, tokens_out=300, cost_usd=0.0009)
ledger.set_budget("acme", "monthly", 50.0)
print(ledger.total("acme"), ledger.status("acme"))   # 0.0009 ok
```

Pass `storage="redb:./prompts.redb"` to any registry to make it durable. Each primitive's page has more examples: [Agent primitives](../primitives/index.md).

## ServerClient

`ServerClient` talks to `duxx-server` and has typed namespaces for prompts, datasets, evals, replay, cost and traces:

```python
from duxxdb import ServerClient

client = ServerClient("redis://localhost:6379/0")
client.ping()
version = client.prompts.put("support", "You are a support agent.")
print(client.prompts.get("support"))
```

!!! note "Use `protocol=2` with servers before 0.5.1"
    redis-py 8 negotiates RESP3 by default. 0.5.1 and later servers work with it without extra settings; CI runs the live tests with redis-py 6 and 8. Older servers need RESP2: a 0.4.x server doesn't speak RESP3, and the handshake fails with `AttributeError: 'list' object has no attribute 'get'`; a 0.5.0 server completes the handshake but sends nil replies that redis-py 8 can't read, so a call such as `cost.get_budget()` for a tenant with no budget hangs or raises `TimeoutError`. Against 0.4.x or 0.5.0, add `?protocol=2` to the URL, or pass `redis_client=redis.Redis(..., protocol=2)`.

Memory and sessions have no typed wrapper on `ServerClient`. Send those commands through `client.raw`:

```python
client.raw.execute_command("REMEMBER", "alice", "Prefers email over phone")
rows = client.raw.execute_command("RECALL", "alice", "contact preference", 5)
```

If the server requires a token, put it in the URL (`redis://:TOKEN@host:6379/0`) or pass `password=` to your own redis-py client. For LangChain and LlamaIndex adapters, see [Integrations](integrations.md).
