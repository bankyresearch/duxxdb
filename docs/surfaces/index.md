# Access surfaces

DuxxDB's engine is a set of Rust crates. You reach it either **embedded**, as a library inside your process, or **over the network**, through one of three servers. Every surface uses the same memory engine and the same hybrid recall, but the surfaces don't all expose every primitive.

## Which surface to use

| Surface | How it runs | Best for | Install |
|---|---|---|---|
| [Rust](rust.md) | Embedded | Rust services; the full API | Git dependency (not on crates.io) |
| [Python](python.md) | Embedded, plus a RESP client | Python agents and notebooks | `pip install duxxdb` |
| [Node.js](node.md) | Embedded | Node services that need memory, cache and sessions | Build from source (not on npm) |
| [RESP](resp.md) | `duxx-server` | Any language with a Redis client; shared state across processes | Release binary or Docker |
| [gRPC](grpc.md) | `duxx-grpc` | Typed clients and streaming change feeds | Release binary |
| [MCP](mcp.md) | `duxx-mcp` | Giving an MCP client (Claude Desktop, Claude Code, Cline) a memory | Release binary |
| [Integrations](integrations.md) | Over RESP | LangChain and LlamaIndex adapters | From source (not on PyPI) |

## Coverage

| Primitive | Rust | Python embedded | Python `ServerClient` | Node | RESP | gRPC | MCP |
|---|---|---|---|---|---|---|---|
| Memory | yes | yes | via `raw` | yes | yes | yes | yes |
| Tool cache | yes | yes | — | yes | — | — | yes |
| Sessions | yes | yes | via `raw` | yes | yes | — | yes |
| Traces | yes | yes | yes | — | yes | — | — |
| Prompts | yes | yes | yes | — | yes | — | — |
| Datasets | yes | yes | yes | — | yes | — | — |
| Eval | yes | yes | yes | — | yes | — | — |
| Replay | yes | yes | yes | — | yes | — | — |
| Cost | yes | yes | yes | — | yes | — | — |
| Documents | yes | — | — | — | yes | — | — |
| Change feed | yes | — | — | — | `PSUBSCRIBE` | `Subscribe` | — |

"via `raw`" means `ServerClient` has no typed wrapper, but `client.raw` is a redis-py client you can send the commands with.

## Embedded or server?

Embed when one process owns the data and you want the lowest latency: no network hop, no serialization. Run a server when several processes or languages share one memory, when you want authentication, TLS, audit logs and metrics, or when the data should outlive any one application process.

Embedded stores and a server don't share state. If an agent writes through the Python `MemoryStore` and another reads through `duxx-server`, they see different data unless both point at the same directory, and a data directory should be opened by only one process at a time.
