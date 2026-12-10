# MCP tools

`duxx-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io/) server. It speaks JSON-RPC 2.0 over stdin and stdout, so an MCP client such as Claude Desktop, Claude Code or Cline can start it and call its tools. To set it up in a client, see [MCP](../surfaces/mcp.md).

## Protocol

| Item | Value |
|---|---|
| Transport | stdio, one JSON-RPC message per line. Logs go to stderr. |
| MCP protocol version | `2024-11-05` |
| Methods | `initialize`, `tools/list`, `tools/call` |
| Server info | `name` `duxxdb`, `version`, and `duxxProtocol`, the DuxxDB command-schema version (`1`; new in 0.5.0) |
| Capabilities | `tools` (`listChanged: false`) |
| Storage | In memory only. Everything is lost when the process exits. |
| Embedder | `DUXX_EMBEDDER` environment variable, default `hash:32`. |

!!! info "Version availability"
    `forget_by_key` is new in 0.5.0. The 0.4.3 release has the other nine tools.

## Tools

| Tool | Arguments | What it does |
|---|---|---|
| `remember` | `key` (string, required), `text` (string, required) | Stores a memory, indexed for hybrid recall. |
| `recall` | `key` (string, required), `query` (string, required), `k` (integer, 1–100, default 10) | Returns the top-k memories stored under `key` (vector + BM25, RRF-fused). Changed in 0.5.0: in 0.4.x the key was ignored and recall searched all memories. |
| `forget` | `id` (integer, required) | Deletes one memory by the id `remember` returned. |
| `forget_by_key` | `key` (string, required) | *New in 0.5.0.* Erases every memory under a key and returns the count. |
| `compact` | none | Rebuilds the index without tombstones and returns how many were reclaimed. |
| `session_set` | `session_id` (string, required), `value` (string, required) | Stores per-conversation state with a sliding TTL. |
| `session_get` | `session_id` (string, required) | Returns the state, or null if it's absent or expired. |
| `tool_cache_put` | `tool`, `args`, `output` (all strings, required) | Caches a tool or LLM result keyed by tool name and canonical argument string. |
| `tool_cache_get` | `tool`, `args` (strings, required) | Returns an exact hit, a semantic near-hit (cosine similarity at least 0.95), or a miss. |
| `stats` | none | Returns the stored memory count, the embedding dimension and the version. |

## Example session

Each line is one JSON-RPC message on stdin:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"remember","arguments":{"key":"alice","text":"Prefers email over phone"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"recall","arguments":{"key":"alice","query":"contact preference","k":3}}}
```

Each tool returns its result as JSON text inside the standard MCP `content` array. These are the replies from the 0.4.3 binary to the two tool calls above; 0.5.0 returns the same shapes:

```json
{"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"{\"id\":1}","type":"text"}],"isError":false}}
{"jsonrpc":"2.0","id":4,"result":{"content":[{"text":"{\"hits\":[{\"id\":1,\"score\":0.016393441706895828,\"text\":\"Prefers email over phone\"}]}","type":"text"}],"isError":false}}
```

A `tool_cache_get` miss returns `{"hit":false}`.
