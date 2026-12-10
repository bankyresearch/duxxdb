# Command-line tools

Besides the three servers (see [Server configuration](server-config.md)), DuxxDB ships two offline tools for persistent stores and a placeholder interactive shell. Benchmarks are Criterion benches in the `duxx-bench` crate (`cargo bench -p duxx-bench`) plus the harness in `bench/comparative`; see [Benchmarks](../benchmarks/index.md).

| Binary | Crate | In release archives | Purpose |
|---|---|---|---|
| `duxx-snapshot` | `duxx-coldtier` | yes | Create, verify and restore offline snapshots of a `dir:` store. |
| `duxx-export` | `duxx-coldtier` | yes | Export every memory in a `dir:` store to an Apache Parquet file. |
| `duxx` | `duxx-cli` | no | Placeholder for a future interactive shell. It prints a banner and exits. |

## duxx-snapshot

Takes a consistent, checksummed copy of a persistent store directory, and restores it. It works on `dir:` stores only.

!!! warning "Stop writes first"
    `duxx-snapshot` copies files from disk. Stop `duxx-server`, or otherwise make sure nothing writes to the directory, before you create a snapshot. A graceful stop also flushes the indexes to disk, so the restored store opens without a rebuild.

### create

```text
duxx-snapshot create --source dir:<storage-dir> --out <snapshot-dir>
```

Copies every file under the storage directory into `<snapshot-dir>/data/` and writes `<snapshot-dir>/manifest.json`. The manifest records the schema version, the DuxxDB version, the creation time, the source, and each file's size and SHA-256 hash. `--out` must not exist or must be empty. Short flags: `-s` for `--source`, `-o` for `--out`.

### verify

```text
duxx-snapshot verify --snapshot <snapshot-dir>
```

Re-hashes every file and compares the result with the manifest. Fails with `sha256 mismatch for <file>` if any file changed.

### restore

```text
duxx-snapshot restore --snapshot <snapshot-dir> --target dir:<storage-dir> [--force]
```

Verifies the snapshot, then copies its data into the target directory. If the target exists and isn't empty, restore stops unless you pass `--force`. With `--force`, the existing directory is renamed aside as a backup (not deleted) before the copy. Short flag: `-t` for `--target`.

See [Backup and restore](../operations/backup-restore.md) for a full procedure.

## duxx-export

```text
duxx-export --storage dir:./path --out file.parquet [--dim N]
```

Opens a persistent store and writes every memory to a Parquet file (Snappy compression) that Spark, DuckDB, Polars or pandas can read.

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--storage dir:PATH`, `-s` | `DUXX_STORAGE` | required | The store to read. Only `dir:` is supported. |
| `--out FILE`, `-o` | — | required | Output Parquet file. |
| `--dim N`, `-d` | — | `32` | Embedding dimension of the store. Set it to your embedder's dimension, for example `1536` for `openai:text-embedding-3-small`. |

Columns:

| Column | Type |
|---|---|
| `id` | UInt64 |
| `key` | Utf8 |
| `text` | Utf8 |
| `embedding` | FixedSizeList of Float32, length `dim` |
| `importance` | Float32 |
| `created_at_ns` | UInt64 |

The tool prints `exported <n> memories -> <file>` when it's done. Only memories are exported; traces, prompts, datasets, evals, replays and costs aren't.

```bash
duxx-export --storage dir:./data/duxx --out memories.parquet --dim 1536
duckdb -c "SELECT key, count(*) FROM 'memories.parquet' GROUP BY key"
```

## duxx

`duxx` (crate `duxx-cli`) is a stub. It prints `DuxxDB <version> — interactive shell` and a note, then exits. Use `redis-cli`, or any Redis client, against `duxx-server` instead. The crate also contains a runnable example, `chatbot_memory`, that shows embedded memory use:

```bash
cargo run -p duxx-cli --example chatbot_memory
```
