# Backup and restore

DuxxDB keeps everything for a `dir:` store in one directory: the redb row
file, the tantivy text index, the vector index files and the trace, prompt, dataset, eval, replay and
cost tables in its `phase7` subdirectory. Since 0.5.0 `duxx-server` puts
them there by default; with 0.4.x, or a `--phase7-storage` path outside
the directory, they live wherever that flag points. Two tools work on that directory:

- `duxx-snapshot` makes a verified, checksummed copy and restores it.
- `duxx-export` writes all memories to an Apache Parquet file for
  analytics or a cold archive.

Both are offline tools. They read the directory directly, so the server
must not be writing to it while they run. See [Persistence](../concepts/persistence.md)
for what each file holds, and [CLI tools](../reference/cli-tools.md) for the
full option list.

!!! warning "Stop or quiesce the server first"
    `duxx-snapshot` copies files; it does not coordinate with a running
    server. On Linux a copy taken while the server writes can be
    inconsistent. On Windows the copy fails outright because the server
    holds a lock on `store.redb`
    (`The process cannot access the file because another process has locked a portion of the file. (os error 33)`).

## Snapshots with duxx-snapshot

```text
duxx-snapshot create  --source dir:<storage-dir> --out <snapshot-dir>
duxx-snapshot verify  --snapshot <snapshot-dir>
duxx-snapshot restore --snapshot <snapshot-dir> --target dir:<storage-dir> [--force]
```

`--source` and `--target` accept `dir:<path>` or a bare path.

### Create

```bash
sudo systemctl stop duxxdb
sudo -u duxxdb duxx-snapshot create \
  --source dir:/var/lib/duxxdb \
  --out /backups/duxxdb-2026-12-10
sudo systemctl start duxxdb
```

Output:

```text
created snapshot /backups/duxxdb-2026-12-10 (17 files, 1592641 bytes)
```

A snapshot directory contains:

- `data/`, a copy of every file under the source directory,
- `manifest.json`, with `schema_version`, `duxx_version`,
  `created_at_unix_secs`, `source`, `file_count`, `total_bytes` and, for
  each file, its relative `path`, `bytes` and `sha256`.

`create` refuses to run when:

- the source is not a directory,
- the output directory exists and is not empty,
- the output directory is inside the source directory.

### Verify

```bash
duxx-snapshot verify --snapshot /backups/duxxdb-2026-12-10
# verified snapshot /backups/duxxdb-2026-12-10 (17 files, 1592641 bytes)
```

`verify` checks the manifest schema version, that every listed file exists
with the recorded size and SHA-256, that there are no extra files, and
that the totals match. A changed file fails with a message such as
`size mismatch for store.redb: manifest=1589248 actual=1589249` or
`sha256 mismatch for <path>`, and a non-zero exit code. Run `verify` after
every `create` and again before every restore, and after copying a
snapshot to other storage.

### Restore

```bash
sudo systemctl stop duxxdb
sudo -u duxxdb duxx-snapshot restore \
  --snapshot /backups/duxxdb-2026-12-10 \
  --target dir:/var/lib/duxxdb --force
sudo systemctl start duxxdb
```

`restore` verifies the snapshot first and stops if verification fails.
Then:

- If the target does not exist or is empty, the files are copied in.
- If the target has files and you did not pass `--force`, it stops with
  `restore target is not empty; pass --force to move it aside first`.
- With `--force`, the existing directory is renamed to
  `<target>.pre-restore-<unix-seconds>` and the snapshot is copied into a
  fresh target. Nothing is deleted. Remove the `.pre-restore-*`
  directory yourself once you have checked the restored data.

The renamed directory sits next to the target, so the parent directory
must be writable by the user that runs the restore. With the systemd
sandbox, run the restore as root or as `duxxdb` outside the service.

### Tested round trip

The following was run with the v0.4.3 Windows release binaries against a
store holding two memories:

| Step | Result |
|---|---|
| `create` while the server was running | Failed with os error 33 (file locked) |
| `create` after stopping the server | `created snapshot ./snap1 (17 files, 1592641 bytes)` |
| `verify` | `verified snapshot ./snap1 (17 files, 1592641 bytes)` |
| `restore` into a new directory | `restored snapshot ./snap1 -> ./restored` |
| `restore` again without `--force` | Refused: target not empty |
| `restore --force` | Old target moved to `restored.pre-restore-<ts>`, then restored |
| `duxx-export` on the restored store | `exported 2 memories -> ./mem.parquet` |
| `verify` after appending one byte to `store.redb` | Failed: `size mismatch for store.redb` |

## Cold tier with duxx-export

`duxx-export` reads every memory from a `dir:` store and writes one
Parquet file that DuckDB, Polars, pandas or Spark can read.

```bash
duxx-export --storage dir:/var/lib/duxxdb --out /archive/memories.parquet --dim 1536
# exported 2 memories -> /archive/memories.parquet
```

| Option | Meaning |
|---|---|
| `--storage dir:<path>` | Store to read. `DUXX_STORAGE` is used if the flag is absent. Only `dir:` stores are supported. |
| `--out <file>` | Parquet file to write. Required. |
| `--dim N` | Embedding dimension of the store. Default `32`, which matches the `hash:32` embedder. Set it to your embedder's dimension (for example `1536` for `openai:text-embedding-3-small`). |

Columns:

| Column | Type |
|---|---|
| `id` | `UInt64` |
| `key` | `Utf8` |
| `text` | `Utf8` |
| `embedding` | `FixedSizeList<Float32, dim>` |
| `importance` | `Float32` |
| `created_at_ns` | `UInt64` |

Like `duxx-snapshot`, `duxx-export` opens the directory itself, so run it
against a stopped server or against a restored copy of a snapshot. Running
it against a restored snapshot is a convenient way to export without any
downtime beyond the snapshot itself.

The export covers memories only. Phase 7 tables (traces, prompts,
datasets, evals, replays, costs) are not exported; keep them in snapshots.
There is no Parquet import tool, so a Parquet file is an archive and an
analytics copy, not a restore source.

```sql
-- DuckDB
SELECT key, text, importance FROM 'memories.parquet' ORDER BY created_at_ns DESC LIMIT 10;
```

## A backup schedule

A simple scheme for a single node:

1. Stop the server, or point the snapshot at a filesystem-level copy
   (LVM, ZFS or cloud-volume snapshot) taken while the server was stopped.
2. `duxx-snapshot create` into a dated directory.
3. Start the server again.
4. `duxx-snapshot verify` the new snapshot.
5. Copy it to off-host storage and `verify` it there.
6. Keep several generations and delete old ones on a schedule.

The downtime is the time it takes to copy the data directory. If that is
too long, take a block-level volume snapshot during a short stop, then run
`duxx-snapshot create` from the mounted volume copy while the server is
already back up.

Phase 7 data is included automatically when it lives inside the main
data directory: the 0.5.0 default with `--storage dir:`, or a
`DUXX_PHASE7_STORAGE` inside it, as in the packaged configuration
(`dir:/var/lib/duxxdb/phase7`). If you put it elsewhere, snapshot that
directory as well.

## Recovery procedure

Use this when the data directory is lost, corrupted, or you need to roll
back to a known-good point.

1. **Stop the server** (`systemctl stop duxxdb`, `docker compose stop duxxdb`,
   or scale the StatefulSet to 0).
2. **Pick a snapshot** and verify it:
   `duxx-snapshot verify --snapshot <snapshot-dir>`. If it fails, try the
   previous generation.
3. **Check versions.** The manifest records `duxx_version`. Restore with a
   server of the same version, or newer within the same minor line (see
   [Upgrading](upgrading.md)).
4. **Restore** with `--force` so the current directory is kept as
   `<target>.pre-restore-<ts>`:
   `duxx-snapshot restore --snapshot <snapshot-dir> --target dir:/var/lib/duxxdb --force`.
5. **Fix ownership** if you restored as root:
   `chown -R duxxdb:duxxdb /var/lib/duxxdb`.
6. **Start the server** and watch the log for
   `opened memory store rows=...`. If the HNSW dump in the snapshot was
   not current, the server rebuilds or repairs the vector index from the
   rows, which takes longer on large stores.
7. **Check the data.** Compare the `rows=` count in the startup log with
   what you expect, and run a few known `RECALL` queries.
8. **Clean up** the `.pre-restore-*` directory once you are satisfied.

Anything written after the snapshot was taken is lost. If you also need
those writes, keep the audit log: it records which write commands ran and
when, which helps you decide what to replay from your application.
