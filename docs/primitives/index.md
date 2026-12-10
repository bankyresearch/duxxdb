# Agent primitives

DuxxDB ships a set of building blocks that agents need over and over:
long-term memory, a cache for tool results, short-lived session state,
traces, versioned prompts and datasets, evaluation runs, replay, a cost
ledger, change notifications and document search. Each primitive lives
in its own Rust crate and is exposed through one or more surfaces.

Not every primitive is available on every surface. The table below shows
where each one is reachable on the current `master` branch.

| Primitive | Crate | Rust | Python `duxxdb` | Node | RESP | gRPC | MCP |
|---|---|---|---|---|---|---|---|
| [Memory](memory.md) | `duxx-memory` | yes | `MemoryStore` | `MemoryStore` (remember / recall) | `REMEMBER*`, `RECALL*`, `FORGET*`, `MEMORY.SCAN`, `COMPACT` | `Remember`, `RememberBatch`, `Recall`, `Scan`, `Compact`, `Erase` | `remember`, `recall`, `forget`, `forget_by_key`, `compact` |
| [Tool cache](tool-cache.md) | `duxx-memory` (`tool_cache`) | yes | `ToolCache` | `ToolCache` | no | no | `tool_cache_put`, `tool_cache_get` |
| [Sessions](sessions.md) | `duxx-memory` (`session`) | yes | `SessionStore` | `SessionStore` | `SET`, `GET`, `DEL` | no | `session_set`, `session_get` |
| [Traces](traces.md) | `duxx-trace` | yes | `TraceStore`, `ServerClient.traces` | no | `TRACE.*` | no | no |
| [Prompts](prompts.md) | `duxx-prompts` | yes | `PromptRegistry`, `ServerClient.prompts` | no | `PROMPT.*` | no | no |
| [Datasets](datasets.md) | `duxx-datasets` | yes | `DatasetRegistry`, `ServerClient.datasets` | no | `DATASET.*` | no | no |
| [Evaluation](eval.md) | `duxx-eval` | yes | `EvalRegistry`, `ServerClient.evals` | no | `EVAL.*` | no | no |
| [Replay](replay.md) | `duxx-replay` | yes | `ReplayRegistry`, `ServerClient.replay` | no | `REPLAY.*` | no | no |
| [Cost](cost.md) | `duxx-cost` | yes | `CostLedger`, `ServerClient.cost` | no | `COST.*` | no | no |
| [Pub/sub](pubsub.md) | `duxx-reactive` + `duxx-server` | yes | no (use any Redis client) | no | `SUBSCRIBE`, `PSUBSCRIBE` | `Subscribe` (stream) | no |
| [Documents](documents.md) | `duxx-docs` | yes | no | no | `DOC.INGEST`, `DOC.SEARCH`, `DOC.LIST`, `DOC.DELETE` | no | no |

!!! info "Release status"
    Release 0.4.3 (PyPI and the release binaries) is built from the
    `release/0.4.x` branch. Several memory features in the table exist
    only on `master` so far: the RESP commands `REMEMBER.IDEM`,
    `REMEMBER.BATCH`, `REMEMBER.META`, `RECALL.FILTER`, `MEMORY.SCAN`,
    `FORGET`, `FORGET.KEY` and `FORGET.OLDER`; the gRPC methods
    `RememberBatch`, `Scan` and `Erase`; and the MCP tool
    `forget_by_key`. The [Memory](memory.md) page marks each one.
    In 0.4.3 the RESP memory commands are `REMEMBER`, `RECALL` and
    `COMPACT`.

How to read the table:

- **Rust** means you can depend on the crate directly and use the type
  in-process. See [Rust](../surfaces/rust.md).
- **Python `duxxdb`** has two parts. The native classes (`MemoryStore`,
  `PromptRegistry`, and so on) run the engine embedded in your Python
  process. `duxxdb.server.ServerClient` is a thin wrapper over `redis-py`
  that talks to a running `duxx-server` over RESP. With redis-py 8 or
  later, connect with `protocol=2` (for example
  `ServerClient(url="redis://localhost:6379?protocol=2")`). See
  [Python](../surfaces/python.md).
- **Node** bindings cover memory, the tool cache and sessions only. See
  [Node](../surfaces/node.md).
- **RESP** is the Redis-compatible protocol spoken by `duxx-server`; any
  Redis client works. See [RESP](../surfaces/resp.md) and the
  [command reference](../reference/resp-commands.md).
- **gRPC** is served by `duxx-grpc` and covers memory plus the change
  stream. See [gRPC](../surfaces/grpc.md).
- **MCP** is the Model Context Protocol server `duxx-mcp`, which exposes
  memory, sessions and the tool cache as tools for an LLM client. See
  [MCP](../surfaces/mcp.md).

## Choosing a primitive

| You want to... | Use |
|---|---|
| Store facts about a user and find them later by meaning or keyword | [Memory](memory.md) |
| Skip a slow or paid tool call when the same (or a near-identical) call was made recently | [Tool cache](tool-cache.md) |
| Keep scratch state for one conversation that expires on its own | [Sessions](sessions.md) |
| Record what an agent did, step by step | [Traces](traces.md) |
| Version system prompts and pin a release with a tag | [Prompts](prompts.md) |
| Keep a versioned set of test cases | [Datasets](datasets.md) |
| Score a model or prompt against a dataset and compare runs | [Evaluation](eval.md) |
| Re-run a recorded trace with a different model or prompt | [Replay](replay.md) |
| Track tokens and dollars per tenant, with budgets | [Cost](cost.md) |
| React when memories are written or deleted | [Pub/sub](pubsub.md) |
| Chunk and search whole documents with citations | [Documents](documents.md) |

The primitives that sit under the Duxx AI agent framework are described
from the framework side in the Duxx AI guides on
[memory](https://duxx-ai.readthedocs.io/en/latest/guides/memory/),
[tracing](https://duxx-ai.readthedocs.io/en/latest/guides/tracing/),
[self-improving agents](https://duxx-ai.readthedocs.io/en/latest/guides/self-improving/)
and [evaluation](https://duxx-ai.readthedocs.io/en/latest/guides/evaluation/).
