# DuxxDB

DuxxDB is a database for AI agents, written in Rust. It keeps what an agent needs between and during conversations (long-term memory, session state, cached tool results, traces, prompts, evaluation data and costs) and finds memories with hybrid recall: vector search and BM25 keyword search, fused with Reciprocal Rank Fusion.

You can embed it in a Python, Rust or Node program, or run it as a server that speaks the Redis protocol (RESP), gRPC or the Model Context Protocol (MCP).

[Quickstart](getting-started/quickstart.md){ .md-button .md-button--primary }
[Installation](getting-started/installation.md){ .md-button }

## What's in it

| Primitive | What it stores |
|---|---|
| [Memory](primitives/memory.md) | Text an agent should recall later, with hybrid recall |
| [Tool cache](primitives/tool-cache.md) | Tool and LLM results, with exact and near-duplicate hits |
| [Sessions](primitives/sessions.md) | Per-conversation state with a sliding TTL |
| [Traces](primitives/traces.md) | Spans, traces and threads from agent runs |
| [Prompts](primitives/prompts.md) | Versioned, tagged prompts with semantic search |
| [Datasets](primitives/datasets.md) | Versioned evaluation datasets |
| [Eval](primitives/eval.md) | Evaluation runs, scores and regressions |
| [Replay](primitives/replay.md) | Captured agent runs replayed with overrides |
| [Cost](primitives/cost.md) | Token and cost ledger with per-tenant budgets |
| [Documents](primitives/documents.md) | Ingested documents, chunked for retrieval with citations |
| [Pub/sub](primitives/pubsub.md) | A change feed of writes to memory and the other stores |

## Ways in

| Surface | Use it for |
|---|---|
| [Python](surfaces/python.md) | `pip install duxxdb`: embedded classes and a server client |
| [RESP](surfaces/resp.md) | `duxx-server`: any Redis client, every primitive |
| [gRPC](surfaces/grpc.md) | `duxx-grpc`: typed memory API and change streams |
| [MCP](surfaces/mcp.md) | `duxx-mcp`: memory for Claude Desktop, Claude Code and other MCP clients |
| [Rust](surfaces/rust.md) and [Node.js](surfaces/node.md) | Embedding in those languages |

## Before you rely on it

DuxxDB is young software (0.5.0). The docs mark known issues where they matter. The most important:

- **Memory keys scope recall, not access.** Since 0.5.0, recall returns only memories stored under the key you pass. In 0.4.x and earlier it searched every key. Any client that can read can still pass any key, so use separate stores for tenants that must not see each other's data.
- **Persistence is opt-in.** Servers keep everything in memory unless you pass `--storage dir:<path>`. Since 0.5.0 that also persists traces, prompts, datasets, evals, replay and cost under `<path>/phase7`. Sessions and documents are never persisted.
- **The default embedder is a toy.** `hash:32` matches words, not meaning. Configure OpenAI or Cohere for semantic recall.
- **A single process.** There's no replication or clustering in the open-source servers.

Features added in 0.5.0 are marked **New in 0.5.0** or **Changed in 0.5.0** where an older server may still be in use. See [Upgrading](operations/upgrading.md#upgrading-from-04x-to-050). Fixes that will ship in 0.5.1, which is not yet released, are marked **Changed in 0.5.1** or **Fixed in 0.5.1**; one of them changes the direction of search and clustering scores. See [Upgrading from 0.5.0 to 0.5.1](operations/upgrading.md#upgrading-from-050-to-051).

## Part of the Duxx Stack

DuxxDB is the data layer for [Duxx-AI](https://duxx-ai.readthedocs.io/en/latest/), an agent framework. See [The Duxx Stack](getting-started/duxx-stack.md).

## License

Apache-2.0. See [Licensing](project/licensing.md).
