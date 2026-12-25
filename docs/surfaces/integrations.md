# Framework integrations

The `duxxdb-integrations` package (`integrations/python`) connects LangChain and LlamaIndex to a running `duxx-server` over RESP. It's a thin layer: the server embeds text with its own embedder and does the hybrid recall.

!!! warning "Experimental, not on PyPI"
    The package is version 0.1.0 and isn't published. Install it from the repository. Read the limitations below before you rely on it.

## Install

```bash
git clone https://github.com/bankyresearch/duxxdb
pip install "./duxxdb/integrations/python[langchain]"      # or [llama-index]
```

It needs `redis>=5.0`. The extras add `langchain-core>=0.3` or `llama-index-core>=0.11`.

## The client

```python
from duxxdb_integrations import DuxxDBClient

client = DuxxDBClient("redis://localhost:6379/0", token=None)
mem_id = client.remember("Refunds take 5 business days", key="kb")
for hit in client.recall("how long do refunds take", k=3, key="kb"):
    print(hit.id, hit.score, hit.text)
```

| Method | Sends |
|---|---|
| `remember(text, key="default")` | `REMEMBER` |
| `recall(query, k=10, key="default")` | `RECALL`; returns `Recall(id, score, text)` |
| `ping()` | `PING`; returns `True` on a healthy server (always `False` before 0.5.1) |
| `forget(memory_id)` | `FORGET` (new in the 0.5.0 server; returns `False` against 0.4.x) |
| `kv_set`, `kv_get`, `kv_del` | `SET`, `GET`, `DEL` (the session store) |
| `raw` | the underlying redis-py client |

`token=` is sent as the Redis password, so the client runs `AUTH` on connect.

## LangChain

```python
from duxxdb_integrations.langchain import DuxxDBVectorStore, DuxxDBChatMessageHistory

store = DuxxDBVectorStore(client, namespace="kb")
store.add_texts(["Refunds take 5 business days", "Shipping is free over $50"])
docs = store.similarity_search("refund time", k=2)

history = DuxxDBChatMessageHistory(session_id="conv-1", client=client)
```

## LlamaIndex

```python
from duxxdb_integrations.llama_index import DuxxDBVectorStore

vector_store = DuxxDBVectorStore(client, namespace="kb")
```

The store embeds on the server, so queries must carry text (`query_str`); vector-only queries raise `ValueError`.

## Limitations

Verified against `duxx-server` 0.4.3 and the 0.5.0 source:

- **Use `?protocol=2` with servers before 0.5.1.** The client uses `redis.from_url`. With redis-py 8, the RESP3 handshake fails against a 0.4.x server, and against 0.5.0 any command that returns nil (for example `kv_get` of a missing key) hangs or times out. 0.5.1 and later work with the default URL.
- **`ping()` returned `False` before 0.5.1.** In the package as of the v0.5.0 tag and earlier, it compared redis-py's reply with the string `"PONG"`, but redis-py already converts `PONG` to `True`. Fixed in 0.5.1: it returns `True` on a healthy server. With an older checkout, call `client.raw.ping()` instead.
- **`namespace` scopes searches but isn't access control.** It's passed as the memory key. Since 0.5.0 recall is scoped to the key, so a search sees only its own namespace. On a 0.4.x server recall ignores the key, and a search in one namespace can return documents from another. Any client can pass any namespace, so use one server per collection if isolation matters.
- **Chat history and document metadata live in the session store** (LangChain `metadatas`, LlamaIndex node metadata). The session store is in memory with a sliding 30-minute TTL, so history and metadata disappear after 30 idle minutes or a server restart, while the texts themselves stay in memory storage.
- **LlamaIndex `delete(ref_doc_id)` does nothing.**
- **No metadata filtering.** LangChain and LlamaIndex filters aren't passed to the server.
