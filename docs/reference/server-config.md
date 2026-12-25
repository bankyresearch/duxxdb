# Server configuration

This page lists every command-line flag and environment variable read by the three DuxxDB servers: `duxx-server` (RESP), `duxx-grpc` (gRPC) and `duxx-mcp` (MCP over stdio). Values come from the argument parsers in each crate's `src/main.rs`.

A flag always wins over its environment variable. Run any server with `--help` to print its options.

!!! info "Version availability"
    This page describes 0.5.0. Rows marked **New in 0.5.0** don't exist in 0.4.x. See [Changelog and versioning](../project/changelog.md).

## duxx-server

```text
duxx-server [OPTIONS]
```

### Network, storage and embedder

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--addr HOST:PORT`, `-a` | — | `127.0.0.1:6379` | Address to listen on. Use `0.0.0.0:6379` to accept remote clients, and turn on authentication when you do. |
| `--embedder SPEC`, `-e` | `DUXX_EMBEDDER` | `hash:32` | Embedding model. See [Embedder specs](#embedder-specs). |
| `--storage SPEC`, `-s` | `DUXX_STORAGE` | in-memory | Where memories live. See [Storage specs](#storage-specs). |
| `--phase7-storage SPEC` | `DUXX_PHASE7_STORAGE` | `<storage>/phase7` when `--storage dir:<storage>` is set, otherwise `memory` | Where traces, prompts, datasets, evals, replays and costs live. `memory` or `dir:<directory>`. `memory` opts out of the default. Changed in 0.5.0: in 0.4.x the default was always `memory`. |
| `--max-memories N` | `DUXX_MAX_MEMORIES` | unlimited | Memory row cap. On overflow, the row with the lowest decayed importance is evicted. |
| `--auto-compact-ratio R` | `DUXX_AUTO_COMPACT_RATIO` | `0.20` | **New in 0.5.0.** Tombstone ratio at which a write triggers index compaction. `off` (or `none`, `disabled`, `0`) turns auto-compaction off. |
| `--drain-secs N` | — | `30` | On a shutdown signal (SIGINT or SIGTERM; see [Shutdown](#shutdown)), how long to wait for open connections to finish. SIGTERM is handled since 0.5.1. |
| — | `DUXX_LEAN_ROWS` | off | `1`, `true`, `on` or `yes` keeps each row's text and embedding on disk instead of in RAM; metadata (key, importance, timestamps, kind, tags, provenance, usage counters) stays in RAM. Needs persistent storage. Ranking is unchanged; each returned hit costs one disk read. |
| — | `DUXX_TEXT_TOKENIZER` | default | `words` keeps Indian-script words whole (combining marks and joiners stay inside the word). Changing it rebuilds the text index from the rows once. |
| — | `DUXX_VECTOR_INDEX` | `hnsw` | **New in 0.5.0.** `compact` selects the compact HNSW graph (int8 vectors, flat links, about a tenth of the memory per point). Needs persistent storage; in-memory stores always use `hnsw`. Switching leaves the other kind's files alone, and the chosen index is filled from the rows on the next start. See [Vector index](../concepts/hybrid-recall.md#vector-index). |
| — | `DUXX_VECTOR_EF` | `256` | **New in 0.5.0.** Search breadth of the compact graph. Higher is more accurate and slower. Ignored by `hnsw`. |

`DUXX_LEAN_ROWS`, `DUXX_TEXT_TOKENIZER`, `DUXX_VECTOR_INDEX` and `DUXX_VECTOR_EF` are read by the memory store when it opens, so they apply the same way to `duxx-grpc --storage dir:` and to embedded `open_at`. `INFO` reports the settings in effect; see [RESP commands](resp-commands.md#command-info-quit).

### Authentication and audit

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--token TOKEN`, `-t` | `DUXX_TOKEN` | none | Shared admin token. Clients must send `AUTH <token>`. The server warns about tokens shorter than 16 characters. |
| `--auth-key SPEC` | `DUXX_AUTH_KEYS` | none | Role-based API key, `principal:token:role[:tenant]`. Repeat the flag for more keys. The environment variable takes a comma-separated list and is used only when no `--auth-key` flag is given. |
| `--audit-log PATH` | `DUXX_AUDIT_LOG` | off | Append a JSON line for each authentication attempt, each denied command and each write command. |

When both `--token` and `--auth-key` are set, the token becomes an extra `admin` principal named `admin`. Roles are `read`, `write` and `admin`; [Security](../operations/security.md) describes the extra role names (`owner`, `developer`, `evaluator`, `observer`, ...) and what each may do. The `tenant` part of an API key is recorded in audit events. It doesn't isolate data.

### TLS

| Flag | Environment variable | Meaning |
|---|---|---|
| `--tls-cert PATH` | `DUXX_TLS_CERT` | PEM certificate chain. |
| `--tls-key PATH` | `DUXX_TLS_KEY` | PEM private key. Must be given together with `--tls-cert`. |
| `--tls-client-ca PATH` | `DUXX_TLS_CLIENT_CA` | PEM CA bundle. Turns on mutual TLS: clients must present a certificate signed by this CA. Needs `--tls-cert` and `--tls-key`. |

The server refuses to start if only one of cert and key is given, or if a client CA is given without them.

### Connection limits and metrics

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--max-connections N` | `DUXX_MAX_CONNECTIONS` | unlimited | Reject new connections above this many open ones. Must be greater than 0. |
| `--max-commands-per-sec N` | `DUXX_MAX_COMMANDS_PER_SEC` | unlimited | Per-connection command rate limit. Must be greater than 0. |
| `--metrics-addr HOST:PORT` | `DUXX_METRICS_ADDR` | off | Serve Prometheus `/metrics` and `/health` on a separate HTTP listener. See [Metrics and health](metrics.md). |

### Protocol limits

These protect the server from oversized or malicious requests.

| Flag | Environment variable | Default |
|---|---|---|
| `--max-bulk-bytes N` | `DUXX_MAX_BULK_BYTES` | 16 MiB (16777216) per bulk string |
| `--max-array-items N` | `DUXX_MAX_ARRAY_ITEMS` | 4096 items per array |
| `--max-line-bytes N` | `DUXX_MAX_LINE_BYTES` | 64 KiB (65536) per protocol line |
| `--max-input-buffer-bytes N` | `DUXX_MAX_INPUT_BUFFER_BYTES` | 32 MiB (33554432) buffered per connection |
| `--max-nesting-depth N` | `DUXX_MAX_NESTING_DEPTH` | 64 levels of nested arrays |

`REMEMBER.BATCH` sends one array item per memory, so a single batch can hold at most `--max-array-items` minus 2 texts.

## duxx-grpc

```text
duxx-grpc [OPTIONS]
```

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--addr HOST:PORT`, `-a` | — | `127.0.0.1:50051` | Listen address. |
| `--embedder SPEC`, `-e` | `DUXX_EMBEDDER` | `hash:32` | Embedding model. |
| `--storage dir:PATH`, `-s` | `DUXX_STORAGE` | in-memory | Persistent directory. Only `dir:` is accepted; other specs are rejected. |
| `--token TOKEN`, `-t` | `DUXX_TOKEN` | none | Require `authorization: Bearer <token>` metadata on every RPC. |
| `--tls-cert PATH` | `DUXX_TLS_CERT` | — | PEM certificate chain. |
| `--tls-key PATH` | `DUXX_TLS_KEY` | — | PEM private key. |
| `--tls-client-ca PATH` | `DUXX_TLS_CLIENT_CA` | — | Client CA bundle for mutual TLS. |

The standard `grpc.health.v1.Health/Check` service is always served and needs no token. `duxx-grpc` has no role-based keys, audit log, limits or metrics endpoint; those are RESP-server features.

## duxx-mcp

`duxx-mcp` takes no flags. It reads JSON-RPC from stdin and writes to stdout; logs go to stderr.

| Environment variable | Default | Meaning |
|---|---|---|
| `DUXX_EMBEDDER` | `hash:32` | Embedding model. |
| `RUST_LOG` | `info` | Log filter. `duxx-server` and `duxx-grpc` log to stdout; `duxx-mcp` logs to stderr. |

Its store is in memory only and is lost when the process exits. See [MCP](../surfaces/mcp.md).

## Embedder specs

All three servers accept the same embedder specs. The binaries are built with the OpenAI and Cohere providers.

| Spec | Dimension | Needs |
|---|---|---|
| `hash:<dim>` | `<dim>` | Nothing. A deterministic hashing embedder for tests and demos; it has no semantic understanding. |
| `openai:text-embedding-3-small` | 1536 | `OPENAI_API_KEY` |
| `openai:text-embedding-3-large` | 3072 | `OPENAI_API_KEY` |
| `openai:<other model>` | 1536 assumed | `OPENAI_API_KEY` |
| `cohere:embed-english-v3.0` | 1024 | `COHERE_API_KEY` |
| `cohere:embed-english-light-v3.0` | 384 | `COHERE_API_KEY` |
| `cohere:<other model>` | 1024 assumed | `COHERE_API_KEY` |

**New in 0.5.1.** These environment variables adjust the `openai:` and `cohere:` embedders in all three servers:

| Environment variable | Default | Meaning |
|---|---|---|
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL of an OpenAI-compatible API, for example `http://localhost:8000/v1`. Requests go to `<base>/embeddings`. |
| `COHERE_BASE_URL` | `https://api.cohere.ai/v1` | Base URL of a Cohere-compatible API. Requests go to `<base>/embed`. |
| `DUXX_EMBEDDER_DIM` | from the model name | Vector size, for models whose name doesn't give it. Must be a positive integer. |

In 0.5.0 and earlier the endpoints were fixed. See [Embeddings](../concepts/embeddings.md#other-endpoints-and-dimensions).

The embedder's dimension is fixed into a persistent store when it's created. Reopen a store with an embedder of the same dimension. See [Embeddings](../concepts/embeddings.md).

## Shutdown

`duxx-server` and `duxx-grpc` shut down gracefully on **SIGINT** (Ctrl+C) or **SIGTERM** (what `docker stop`, systemd and Kubernetes send) on Unix, and on Ctrl+C, Ctrl+Break, console close, logoff or system shutdown on Windows. `duxx-server` then stops accepting connections, waits up to the drain window for open ones, and saves the `dir:` indexes; `duxx-grpc` stops and saves its indexes. Windows allows only a few seconds after a close, logoff or shutdown event, so a long drain may be cut short there. Keep the supervisor's grace period longer than `--drain-secs`. See [Deployment](../operations/deployment.md#shutdown-signal).

!!! note "Fixed in 0.5.1"
    0.5.0 and earlier handled only SIGINT. SIGTERM ended the process at once, without the drain or the index save, and the next start repaired the indexes from the rows. Rows already written were safe either way. On 0.5.0, configure your supervisor to send SIGINT.

## Storage specs

| Spec | Behaviour |
|---|---|
| *(none)* | In memory. Everything is lost on exit. |
| `memory:<anything>` | Same as none. |
| `redb:./path/file.redb` | Rows are durable in a redb file. The vector and text indexes are rebuilt from the rows on every start. |
| `dir:./path` | Fully persistent: rows (redb), text index (tantivy) and vector index (HNSW) under one directory. A graceful shutdown (SIGINT or SIGTERM) saves the indexes so the next start skips the rebuild. Required by `duxx-snapshot` and `duxx-export`. |

`--phase7-storage dir:./path` writes one redb file per primitive (`prompts.redb`, `datasets.redb`, `evals.redb`, `replays.redb`, `traces.redb`, `costs.redb`), HNSW index directories, and a `version.json`. `redb:` isn't supported for Phase 7 storage. See [Persistence and snapshots](../concepts/persistence.md).

## Logging

All servers log through `tracing`. Set `RUST_LOG` to change the level, for example `RUST_LOG=debug` or `RUST_LOG=duxx_server=debug,info`. The default is `info`.

## Example

```bash
DUXX_TOKEN=<long-random-token> \
duxx-server --addr 0.0.0.0:6379 \
  --storage dir:/var/lib/duxxdb/memory \
  --phase7-storage dir:/var/lib/duxxdb/phase7 \
  --embedder openai:text-embedding-3-small \
  --metrics-addr 127.0.0.1:9100 \
  --max-memories 1000000 \
  --audit-log /var/log/duxxdb/audit.jsonl
```
