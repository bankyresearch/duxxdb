# Persistence and snapshots

By default every DuxxDB store is in memory, and its data is gone when the process exits. Persistence is opt-in, and it's configured separately for memories and for the other primitives.

## What survives a restart

| Data | Setting that makes it durable | Without it |
|---|---|---|
| Memories (`REMEMBER` and friends) | `--storage dir:<path>` or `redb:<file>` | In memory |
| Traces, prompts, datasets, evals, replay, cost | `--storage dir:<path>` (stored in `<path>/phase7`), or `--phase7-storage dir:<path>` | In memory |
| Sessions (`SET` / `GET` / `DEL`) | none | Always in memory, with a sliding TTL |
| Documents (`DOC.*`) | none | Always in memory; re-ingest after a restart |
| Tool cache (MCP, embedded) | none | Always in memory |
| `duxx-mcp` (everything) | none | Always in memory |
| Usage counts (`access_count`) | none | Reset to the stored value on restart |

## Storage modes for memories

| Spec | Rows | Indexes | Restart cost |
|---|---|---|---|
| none / `memory:` | memory | memory | Data lost. |
| `redb:<file>` | redb file | memory | Indexes are rebuilt from all rows on every start: re-embedding is not needed, but the HNSW graph and BM25 index are rebuilt, which takes time proportional to the number of memories. |
| `dir:<path>` | redb file in the directory | tantivy and HNSW files in the directory | After a clean shutdown, indexes load from disk. After a crash or kill, they're repaired from the rows: the vector index gets only the rows it's missing, and the text index is reloaded if its document count differs from the row count. |

Use `dir:` in production. It's also the only mode `duxx-snapshot` and `duxx-export` accept, and the only one `duxx-grpc` supports.

!!! note "Clean shutdown"
    The servers save the indexes when stopped with SIGINT (Ctrl+C) or SIGTERM, the signal Docker, systemd and Kubernetes send, and on Windows with Ctrl+C, Ctrl+Break, console close, logoff or system shutdown. A crash or `SIGKILL` skips the save, so the next start repairs the indexes from the rows. No rows are lost either way. 0.5.0 and earlier saved the indexes only on SIGINT (fixed in 0.5.1). See [Deployment](../operations/deployment.md#shutdown-signal).

### Layout of a `dir:` store

| Path | Holds |
|---|---|
| `store.redb` | The rows: the source of truth |
| `tantivy/` | The BM25 text index |
| `hnsw/` | The vector index: `duxx_hnsw.*` files for the default graph, or `duxx_compact.chn` with `DUXX_VECTOR_INDEX=compact` |
| `phase7/` | Traces, prompts, datasets, evals, replay and cost, when the server was started with `--storage dir:` and no `--phase7-storage` |

Both index directories can be rebuilt from `store.redb`. Switching `DUXX_VECTOR_INDEX` or `DUXX_TEXT_TOKENIZER` leaves the rows alone, and the next open fills the affected index from the rows. See [Hybrid recall](hybrid-recall.md#vector-index).

## Storage for the other primitives

Since 0.5.0, `duxx-server --storage dir:<path>` also stores these primitives under `<path>/phase7`, unless `--phase7-storage` (or `DUXX_PHASE7_STORAGE`) says otherwise. `--phase7-storage memory` keeps them in memory. In 0.4.x and earlier they stayed in memory unless `--phase7-storage` was set. `--storage redb:<file>` doesn't change the default.

`--phase7-storage dir:<path>` creates one redb file per primitive (prompts, datasets, evals, replay, traces, cost) plus HNSW dump directories for the four with semantic search. `redb:` isn't accepted for this flag. In Python, pass `storage="redb:<file>"` to each registry.

## Durability

redb commits each write transaction before the command returns, so an acknowledged `REMEMBER` survives a process crash. Text-index updates are batched (every 100 writes), but because rows are the source of truth, a crash only costs an index rebuild, not data.

## Snapshots

`duxx-snapshot` copies a `dir:` store into a self-contained directory with a manifest of SHA-256 checksums, verifies it, and restores it:

```bash
duxx-snapshot create  --source dir:./data/duxx --out ./backups/2026-12-10
duxx-snapshot verify  --snapshot ./backups/2026-12-10
duxx-snapshot restore --snapshot ./backups/2026-12-10 --target dir:./data/duxx --force
```

It copies files and doesn't coordinate with a running server, so stop the server (or snapshot a filesystem-level copy) first. `--force` moves an existing target aside instead of deleting it. The default `phase7` directory inside a `dir:` store is part of the snapshot; snapshot a separate `--phase7-storage` directory as well if you use one. The full procedure is in [Backup and restore](../operations/backup-restore.md), and the flags are in [CLI tools](../reference/cli-tools.md).

## Export to Parquet

`duxx-export` writes the memories of a `dir:` store to a Parquet file (id, key, text, embedding, importance, created_at) for analytics or migration. See [CLI tools](../reference/cli-tools.md).
