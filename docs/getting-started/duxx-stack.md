# The Duxx Stack

DuxxDB is the data layer of the Duxx Stack. [Duxx-AI](https://duxx-ai.readthedocs.io/en/latest/), a Python framework for building agents, is the other half. The two projects are developed and versioned separately, and each works without the other.

| Layer | Project | Role |
|---|---|---|
| Agent framework | Duxx-AI (Python) | Agents, tools, graphs, crews, routing, guardrails, evaluation |
| Agent data | DuxxDB (Rust) | Memory, sessions, traces, prompts, datasets, evals, replay, cost |

## Where they connect

| Duxx-AI feature | DuxxDB surface | Notes |
|---|---|---|
| `DuxxBackend` memory backend | Embedded Python `MemoryStore` | Installed with `pip install "duxx-ai[duxxdb]"`. |
| `DuxxServerBackend` memory backend | `REMEMBER` / `RECALL` over RESP | Server-side embedding. |
| `DuxxExporter` trace exporter | `TRACE.RECORD` | Sends Duxx-AI spans to DuxxDB traces. |
| `duxx_ai.self_improving` | `PROMPT.*`, `EVAL.*` | Versioned prompts and evaluation runs. |
| `duxx_ai.debug` replay debugger | `REPLAY.*` | Captures and replays agent runs. |

The Duxx-AI side is documented in [Using DuxxDB](https://duxx-ai.readthedocs.io/en/latest/guides/duxxdb/) and [The Duxx Stack](https://duxx-ai.readthedocs.io/en/latest/getting-started/duxx-stack/).

## Compatibility notes

!!! warning "Check these before you connect the two"
    - **Embedded version pin.** Duxx-AI's `[duxxdb]` extra pins `duxxdb>=0.1.1,<0.2.0`, so `DuxxBackend` runs on duxxdb 0.1.2, not 0.5.0. The server-based integrations aren't affected: they only need `redis` (they were checked against a 0.4.3 server).
    - **RESP2 on servers before 0.5.1.** Duxx-AI connects with `redis.from_url`. Against a 0.4.x or 0.5.0 server with redis-py 8, add `/0?protocol=2` to the URL, for example `redis://:TOKEN@localhost:6379/0?protocol=2`. Without it, connecting to 0.4.x fails with `'list' object has no attribute 'get'`, and on 0.5.0 any command that returns nil hangs or times out. 0.5.1 and later work with the default client; the suffix does no harm there.
    - **Isolation by agent.** `DuxxServerBackend` sends the `agent_id` as the memory key. Since 0.5.0 recall is scoped to the key, so each agent recalls only its own memories. On a 0.4.x server recall doesn't filter by key, and agents sharing one server can recall each other's memories. See [Memory](../primitives/memory.md).

## A minimal setup

Run a persistent server:

```bash
duxx-server --addr 127.0.0.1:6379 \
  --storage dir:./data/duxx --phase7-storage dir:./data/phase7 \
  --embedder openai:text-embedding-3-small
```

Point Duxx-AI at it:

```python
from duxx_ai import MemoryManager
from duxx_ai.memory.storage import DuxxServerBackend

url = "redis://localhost:6379/0"
memory = MemoryManager(backend=DuxxServerBackend(url, agent_id="support"), agent_id="support")
memory.remember("Customer prefers email")
print([e.content for e in memory.recall("contact preference", k=3)])
```

The same server then holds the traces, prompts and evaluation runs that Duxx-AI's exporter, self-improving loop and replay debugger write, and you can query them with the [RESP commands](../reference/resp-commands.md).
