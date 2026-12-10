# Upgrading

This page covers how to move a running DuxxDB node to a newer release and
what changed between releases that affects operators. For the list of
releases see the [Changelog](../project/changelog.md).

## Before you upgrade

DuxxDB is pre-1.0 (see [versioning](../project/changelog.md#versioning)).
Treat every minor version bump (0.3 to 0.4, for example) as potentially
breaking, and read the release notes first.

1. **Take a verified snapshot** with the server stopped:
   `duxx-snapshot create` then `duxx-snapshot verify`. See
   [Backup and restore](backup-restore.md).
2. **Note the current version.** `duxx-server --help` prints it on the
   first line; `HELLO` returns it in the `version` field.
3. **Upgrade clients and servers together** when a release changes a
   client package (the `duxxdb` Python package, for example). Pin both to
   the same release.
4. **Test on a copy.** Restore the snapshot into a scratch directory, start
   the new binary against it on a spare port, and run a few of your real
   queries.

## Upgrade procedure

The on-disk layout of a `dir:` store has been stable since v0.2.2 (redb
rows, tantivy index, HNSW dump, and Phase 7 redb files). The upgrade is a
binary swap:

=== "systemd / .deb"

    ```bash
    sudo systemctl stop duxxdb
    sudo -u duxxdb duxx-snapshot create --source dir:/var/lib/duxxdb --out /backups/pre-upgrade
    sudo apt install ./duxx-server_<version>-1_amd64.deb   # or replace /usr/bin/duxx-*
    sudo systemctl start duxxdb
    journalctl -u duxxdb -n 50
    ```

    The `.deb` keeps your edited `/etc/duxxdb/duxx.env` (it is a
    conffile) and restarts the unit after an upgrade.

=== "Docker Compose"

    ```bash
    docker compose -f packaging/docker/docker-compose.yml stop duxxdb
    # take a snapshot of the volume (see Backup and restore)
    # set DUXX_IMAGE in packaging/docker/.env to the new tag, then:
    docker compose -f packaging/docker/docker-compose.yml pull
    docker compose -f packaging/docker/docker-compose.yml up -d
    ```

=== "Kubernetes"

    ```bash
    kubectl -n duxxdb set image statefulset/duxxdb duxxdb=<registry>/duxxdb:<tag>
    kubectl -n duxxdb rollout status statefulset/duxxdb
    ```

    With one replica, the pod is replaced and the volume is reattached.
    Take a snapshot of the volume before you change the image.

After the restart, check:

- the startup log line `starting duxx-server version=...` shows the new
  version,
- `opened memory store rows=...` shows the row count you expect,
- `/health` returns `ok` and `PING` returns `PONG`,
- a few known `RECALL` queries return the results you expect.

### Rolling back

Stop the server, put the previous binary or image back, and restore the
pre-upgrade snapshot with `duxx-snapshot restore --force`. Restoring the
snapshot matters if the new version wrote anything the old one does not
understand. Writes made after the upgrade are lost on rollback.

## Release lines: master and 0.4.x

!!! note "Two lines of development"
    Releases v0.4.1, v0.4.2 and v0.4.3 (and the matching `duxxdb` 0.4.3
    Python package and release binaries) were cut from a `release/0.4.x`
    branch, not from `master`. `master` still declares version `0.4.0` in
    `Cargo.toml` but contains newer, unreleased work. The two lines differ:

| Feature | v0.4.1 to v0.4.3 releases | master (unreleased) |
|---|---|---|
| `DUXX_LEAN_ROWS=1`: keep row text and embeddings on disk rather than in RAM, for persistent stores (0.4.1) | Yes | No |
| Open repairs stale indexes instead of re-adding every row (0.4.2) | Yes | No |
| `DUXX_TEXT_TOKENIZER=words`: keep Indian-script words whole; the text index is rebuilt once when the setting changes (0.4.3) | Yes | No |
| Idempotent, batch and metadata writes (`REMEMBER.IDEM`, `REMEMBER.BATCH`, `REMEMBER.META`) | No | Yes |
| `RECALL.FILTER`, `MEMORY.SCAN` | No | Yes |
| `FORGET`, `FORGET.KEY`, `FORGET.OLDER`, and `--auto-compact-ratio` / `DUXX_AUTO_COMPACT_RATIO` | No | Yes |
| Usage-reinforced retention utility | No | Yes |
| gRPC `RememberBatch`, `Scan`, `Erase`; MCP `forget_by_key` | No | Yes |
| `duxx_protocol` field in `HELLO` (protocol version 1, shared by RESP, gRPC and MCP) | No | Yes |

If you upgrade from a 0.4.x release to a build of master, the release-only
settings above are not recognised. `DUXX_LEAN_ROWS` and
`DUXX_TEXT_TOKENIZER` are environment variables, so master ignores them
silently rather than failing; a store that relied on the `words`
tokenizer will be searched with the default tokenizer.

## Version-specific notes

### To v0.4.0

v0.4.0 is the first release of this repository as the Apache-2.0
single-node engine. Managed-service components that briefly lived in the
repository in 0.2.3 and 0.3.0 (control plane, multi-tenant console) moved
to the separate DuxxDB Cloud product. If you built or deployed any of
those from this repository, they are no longer here. The Docker image no
longer contains `duxx-control`.

v0.4.0 also added deletion-safe recall through graph compaction:
`COMPACT` rebuilds the indexes from surviving rows and the
`duxx_resp_memory_compactions` and `duxx_resp_memory_tombstone_ratio`
gauges report on it.

### To 0.2.3 / v0.3.0

These releases added mutual TLS (`--tls-client-ca`), the `duxx-snapshot`
tool and the RESP resource limits (`--max-bulk-bytes` and the related
`DUXX_MAX_*` settings), along with security fixes. The limits have
defaults (see [Security](security.md#resource-limits)); if you send very
large values or arrays, check them before upgrading. Note that the tag for
0.2.3 has no `v` prefix.

### To v0.2.2

The HNSW vector indexes behind `PROMPT.SEARCH`, `DATASET.SEARCH`,
`EVAL.CLUSTER_FAILURES` and `COST.CLUSTER_EXPENSIVE` are persisted as
`<name>.hnsw/` dump directories next to each Phase 7 redb file. After a
graceful shutdown the next start loads the dump instead of re-embedding
every row. After a hard kill the dump may be missing or stale, and the
server falls back to re-embedding, which takes minutes at million-row
scale with a remote embedder.

### From v0.1.x to v0.2.0

This is the upgrade that introduced Phase 7 persistence. It is fully
backward compatible on the wire.

- **No action needed for in-memory use.** Without `--phase7-storage`, the
  server behaves as v0.1.x did: traces, prompts, datasets, evals, replays
  and the cost ledger live in RAM and are lost on restart.
- **To persist Phase 7 state**, start the server with
  `--phase7-storage dir:<path>` (or `DUXX_PHASE7_STORAGE`). On first boot
  the directory gets six redb files (`prompts.redb`, `datasets.redb`,
  `evals.redb`, `replays.redb`, `traces.redb`, `costs.redb`) and a
  `version.json` file such as `{"schema": 1, "duxxdb": "0.2.0"}`.
- **In-memory state at cut-over is lost.** To keep v0.1.x prompts, read
  them with `PROMPT.LIST` / `PROMPT.GET` before stopping the old server
  and write them back with `PROMPT.PUT` afterwards.
- **Use `dir:`, not `redb:`.** `--phase7-storage redb:<file>` is rejected
  with `single-file redb mode is not yet supported for --phase7-storage`.
  This is still the case on master.
- **Python:** `duxxdb.PromptRegistry` and, from v0.2.1, native classes
  for the other Phase 7 primitives are available. The pure-Python
  `duxxdb.server.ServerClient` keeps working.
- **Write cost:** each Phase 7 mutation adds one redb transaction. If you
  need more write throughput than that, use `--phase7-storage memory`.

Rolling back from v0.2.0 to v0.1.x needs no data conversion: the v0.1.x
binary ignores the Phase 7 directory.

!!! note "`version.json` is not enforced"
    The v0.2.0 migration notes say later versions will refuse to open a
    Phase 7 directory written by a newer binary. In the current source the
    server writes `version.json` once and never reads it, so no such check
    happens. Do not rely on it to catch a downgrade; restore a snapshot
    taken with the older version instead.
