# MCP (Model Context Protocol)

`duxx-mcp` gives an MCP client, such as Claude Desktop, Claude Code or Cline, a long-term memory, a session store and a tool-result cache. The client starts `duxx-mcp` as a child process and talks to it over stdin and stdout. Tool arguments and replies are in [MCP tools](../reference/mcp-tools.md).

!!! warning "In memory only"
    `duxx-mcp` has no storage option. Everything it holds is lost when the client stops the process. For memory that survives restarts, run `duxx-server` with `--storage dir:` and reach it over [RESP](resp.md).

## Install

Download `duxx-mcp` from the [GitHub releases](https://github.com/bankyresearch/duxxdb/releases) and put it on your `PATH`, or build it with `cargo build --release -p duxx-mcp`.

## Claude Desktop

Add DuxxDB to `claude_desktop_config.json` and restart Claude Desktop:

```json
{
  "mcpServers": {
    "duxxdb": {
      "command": "duxx-mcp",
      "args": [],
      "env": { "DUXX_EMBEDDER": "hash:32" }
    }
  }
}
```

Use an absolute path in `command` if `duxx-mcp` isn't on the `PATH` Claude Desktop sees.

## Claude Code

```bash
claude mcp add duxxdb -- duxx-mcp
```

## Other clients

Any client that launches stdio MCP servers works the same way: the command is `duxx-mcp`, with no arguments.

## Better recall with real embeddings

The default `hash:32` embedder matches words, not meaning. For semantic recall, set `DUXX_EMBEDDER` and the provider's key in the server's `env`:

```json
"env": {
  "DUXX_EMBEDDER": "openai:text-embedding-3-small",
  "OPENAI_API_KEY": "<your key>"
}
```

Keep the key out of shared config files where you can. See [Embeddings](../concepts/embeddings.md) for the providers.

## What the model gets

The client lists ten tools (nine on 0.4.3): `remember`, `recall`, `forget`, `forget_by_key` (new in 0.5.0), `compact`, `session_set`, `session_get`, `tool_cache_put`, `tool_cache_get` and `stats`. A typical exchange: the model calls `remember` with `key="user"` and a fact, and in a later turn calls `recall` with a query and gets the best matches back. `recall` searches only the memories stored under the `key` it's given. Changed in 0.5.0: in 0.4.x it searched all memories regardless of `key`.
