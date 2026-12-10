# FAQ

Answers here describe release 0.5.0 and were checked against its source.
Where 0.4.x behaves differently, the answer says so.

## General

### What is DuxxDB?

A Rust storage engine for AI agents. It stores memories (text plus an
embedding), sessions and tool-call caches, and retrieves memories with
hybrid recall: HNSW vector search and BM25 full-text search, fused into one
ranked list. It also keeps traces, prompts, datasets, evals, replays and
costs. The same engine runs embedded in your process (Rust crate, Python
package, Node binding) or as a server over RESP, gRPC or MCP. See
[Architecture](../concepts/architecture.md).

### Is this the same thing as DuxxDB Cloud?

No. This repository is the Apache-2.0 single-node engine. DuxxDB Cloud is
a separate managed product with its own source-available code. Features
such as multi-tenancy, a control plane and replication belong to the
managed service, not to this repository. See [Licensing](licensing.md).

### When is it a good fit?

- You are building an agent and would otherwise run a key-value store for
  sessions, a vector database for memory and glue code between them.
- You want memory with importance and decay rather than plain vectors.
- You want an MCP server that agent hosts such as Claude Desktop, Cline or
  Cursor can launch directly.
- You want an embedded store for tests, edge devices or offline apps, with
  the option to run the same engine as a server later.

### When is it not a good fit?

- You already run Postgres with pgvector and it meets your needs.
- You need sharding, replication or multi-region writes. This engine is
  single-node.
- You need SQL analytics with joins and window functions.
- You need hard data isolation between tenants inside one server. Role
  keys carry a tenant label, but it is not enforced; see
  [Security](../operations/security.md#role-based-api-keys).
- You need billions of vectors in one store.

## Clients and integration

### Can I use my Redis client?

Yes, for the RESP server. Generic Redis commands such as `SET`, `GET` and
`DEL` work, and DuxxDB commands such as `REMEMBER` and `RECALL` are sent as
raw commands (`execute_command` in redis-py). Two practical notes:

- redis-py 8 and later default to RESP3. 0.5.1 and later work with that
  default, and CI runs the live client tests with redis-py 6 and 8.
  Against older servers pass `protocol=2`: on 0.4.x the handshake fails,
  and on 0.5.0 any command that returns nil hangs or times out.
- With authentication on, pass the token as the client's `password`.

See [RESP surface](../surfaces/resp.md) and
[RESP commands](../reference/resp-commands.md).

### Which embedding models are supported?

Built into the server (`--embedder` / `DUXX_EMBEDDER`):

| Spec | Needs |
|---|---|
| `hash:<dim>` (default `hash:32`) | Nothing. Deterministic test embedder with no semantic meaning; not for production |
| `openai:text-embedding-3-small` (1536 dimensions) | `OPENAI_API_KEY` |
| `openai:text-embedding-3-large` (3072 dimensions) | `OPENAI_API_KEY` |
| `cohere:embed-english-v3.0` (1024 dimensions) | `COHERE_API_KEY` |

Since 0.5.1, `OPENAI_BASE_URL` or `COHERE_BASE_URL` points these at a
compatible API (a self-hosted server such as vLLM or Ollama, a gateway or
a proxy), and `DUXX_EMBEDDER_DIM` sets the vector size; see
[Embeddings](../concepts/embeddings.md#other-endpoints-and-dimensions).
For any other model, compute the embedding in your application and pass
the vector through the embedded API, or implement the `Embedder` trait in
Rust. Anthropic does not
offer a public embedding API, so pair Claude for generation with one of
the above for embeddings.

### Does it work with MCP hosts?

Yes. `duxx-mcp` speaks MCP over stdio (protocol `2024-11-05`). Configure
your agent host to launch it. See [MCP surface](../surfaces/mcp.md).

### How do I move data in from another vector store?

Export rows and embeddings from the old store, write them with `REMEMBER`
(or `REMEMBER.BATCH`, or `MemoryStore.remember` and `remember_batch` when embedded), then
switch your read path. There is no bulk import tool. `duxx-export` writes
Parquet out of DuxxDB, not into it.

## Operations

### How do I deploy it?

Docker, Docker Compose, Kubernetes, systemd and a `.deb` package are
documented in [Deployment](../operations/deployment.md). Release binaries
for Linux, macOS and Windows are on the GitHub releases page.

### How do I back it up?

Stop the server, run `duxx-snapshot create`, then `duxx-snapshot verify`.
Restore with `duxx-snapshot restore`. `duxx-export` writes a Parquet copy
of memories for analytics. See [Backup and restore](../operations/backup-restore.md).

### Is there replication?

Not in this repository. Plan availability with restarts, snapshots and
volume-level backups. Replication is part of the managed DuxxDB Cloud
service.

### What happens when memory fills up?

Set `--max-memories N` (`DUXX_MAX_MEMORIES`). When the cap is exceeded,
the memory with the lowest decayed importance is evicted. Without a cap
the store grows until the process runs out of memory.

### How do I monitor it?

Turn on `--metrics-addr` for Prometheus `/metrics` and `/health`. Some of
the registered metrics are not wired up yet; see
[Monitoring](../operations/monitoring.md#metrics) for which ones to trust.
`duxx-grpc` implements the standard gRPC health service.

### Where do logs go?

`duxx-server` and `duxx-grpc` log to stdout, `duxx-mcp` to stderr. Set the
level with `RUST_LOG` (default `info`).

### How fast is a restart?

With `dir:` storage and a clean shutdown, the text index and the HNSW dump
are loaded from disk instead of rebuilt. After a crash or hard kill they
are rebuilt from the stored rows, which takes longer on large stores. A
clean shutdown is `SIGINT` (Ctrl+C) or `SIGTERM`, which `docker stop`,
systemd and Kubernetes send; 0.5.0 and earlier handled only `SIGINT`
(fixed in 0.5.1). See
[Deployment](../operations/deployment.md#shutdown-signal).

### How much RAM does it need?

The vector index and text index live in memory, plus each embedding at
4 bytes per dimension. A 1536-dimension embedding is 6 KiB on its own, so a
million such memories need well over 6 GiB. Measure with your own data
and set `--max-memories` as a guard. For persistent stores,
`DUXX_LEAN_ROWS=1` keeps row text and embeddings on disk rather than in
RAM, and `DUXX_VECTOR_INDEX=compact` cuts the vector index to about 270
bytes per 128-dimension point. See
[Memory footprint](../primitives/memory.md#memory-footprint).

### How fast is recall?

See [Benchmarks](../benchmarks/index.md) for what has been measured, under
which conditions, and how to measure it yourself.

## Security

### How do clients authenticate?

RESP: `AUTH <token>`, with one shared token (`DUXX_TOKEN`) or role-based
keys (`DUXX_AUTH_KEYS`, roles `read`, `write`, `admin`). gRPC: metadata
`authorization: Bearer <token>`. MCP has no network listener. See
[Security](../operations/security.md).

### Is traffic encrypted?

Only if you turn on TLS: `--tls-cert` and `--tls-key` on `duxx-server` and
`duxx-grpc`, plus `--tls-client-ca` for mutual TLS. The metrics endpoint is
always plain HTTP.

### Can I store personal or regulated data?

DuxxDB stores what you give it and does not classify or redact it. Encrypt
the data volume at the filesystem or cloud layer, use TLS, keep the server
on a private network and apply your own retention. `FORGET`,
`FORGET.KEY` and `FORGET.OLDER` (new in 0.5.0) delete rows, and `COMPACT`
purges deleted rows from the indexes. Compliance is a property of your deployment.

## Licensing

### What is the license?

Apache-2.0 for everything in this repository, including commercial use
and offering it as a service. Keep the `LICENSE` and `NOTICE` files when
you redistribute. Apache-2.0 includes a patent grant from contributors and
does not grant rights to the project's name or marks. See
[Licensing](licensing.md).
