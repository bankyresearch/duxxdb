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

The on-disk layout of a `dir:` store (redb rows, tantivy index, HNSW
dump, and Phase 7 redb files) has been stable since v0.2.2. 0.5.0 adds
fields to each memory row and still reads rows in the older layout (see
[Existing `dir:` stores](#existing-dir-stores)), so the upgrade is a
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

## Upgrading from 0.5.0 to 0.5.1

0.5.1 is a fix release. It doesn't change the on-disk layout or the wire
protocol version, so the upgrade is a binary swap; the Python package
changes too, so upgrade `duxxdb` with the server. One fix changes the
meaning of returned values.

### Search and clustering scores are similarities (breaking)

`PROMPT.SEARCH` and `DATASET.SEARCH` (and `PromptRegistry.search`,
`DatasetRegistry.search`, `ServerClient.prompts.search` and
`ServerClient.datasets.search`) now return the cosine similarity as the
score, clamped to 0–1: higher is closer, and an exact match scores about
1.0. 0.5.0 and earlier returned `1 − similarity`, so an exact match
scored about 0.0. The member `similarity` of `EVAL.CLUSTER_FAILURES` and
`COST.CLUSTER_EXPENSIVE` changes the same way.

The order of search results was already best first and doesn't change.
What to check:

- Code that sorted hits by `score` ascending, or kept hits with
  `score <= x`, must now sort descending or keep `score >= 1 - x`.
- Code that converted with `1 - score` to get a similarity must drop the
  conversion.
- Clustering in 0.5.0 compared `sim_threshold` with the inverted value,
  so identical failures or requests were not grouped and dissimilar ones
  could be. The defaults (0.8 for eval, 0.7 for cost) are unchanged and
  now mean what they say. If you tuned `sim_threshold` against 0.5.0
  results, start again from the default.

See [Prompts](../primitives/prompts.md#search-results),
[Datasets](../primitives/datasets.md#search-results),
[Evaluation](../primitives/eval.md#clustering-failures) and
[Cost](../primitives/cost.md#queries).

### `ServerClient` field renames

Some `duxxdb.server` dataclasses used field names the server doesn't
send, so the values were lost. They now use the server's names. The old
names remain as read-only aliases, so existing code keeps working (and
now gets real values):

| Class | New field | Old name (alias) |
|---|---|---|
| `CostBucket` (`cost.aggregate()`) | `count`, `total_usd`, `mean_usd` | `entries`, `cost_usd` |
| `CostCluster` (`cost.cluster_expensive()`) | `representative_entry_id`, `representative_input`, `total_usd` | `representative_id`, `representative_text`, `total_cost_usd` |
| `CostAlert` (`cost.alerts()`) | `utilization` | none: `raised_at_unix_ns` was removed |
| `ReplayDiff` (`replay.diff()`) | `invocation_diffs` | `per_step` |
| `ReplayRun` | `created_at_unix_ns` | `started_at_unix_ns` |

The aliases are properties, so they can't be passed to the constructor.
Code that read `CostAlert.raised_at_unix_ns`, which was always 0, must
stop. If you worked around these classes with
`client.raw.execute_command`, the workaround still works.

### Other fixes

- **`SIGTERM` stops the servers gracefully.** `docker stop`, systemd and
  Kubernetes now get the connection drain and the index save. If you set
  `--stop-signal SIGINT`, `KillSignal=SIGINT` or a similar workaround for
  0.5.0, you can remove it; leaving it is harmless. See
  [Deployment](deployment.md#shutdown-signal).
- **Per-command metrics are updated.** `duxx_resp_commands_total`,
  `duxx_resp_command_duration_seconds`, `duxx_resp_remembers_total` and
  `duxx_resp_recalls_total` start counting, and failed commands count as
  `duxx_resp_errors_total{kind="command"}`. Alerts on the total of
  `duxx_resp_errors_total` across kinds will see the new kind. See
  [Metrics](../reference/metrics.md#metrics).
- **Pub/sub delivers every store's events.** Subscribers with broad
  patterns such as `PSUBSCRIBE *` now also receive trace, prompt,
  dataset, eval, replay and cost events. Narrow the pattern (for example
  `memory.*`) if a consumer expects only memory events. See
  [Pub/sub](../primitives/pubsub.md#what-is-published).
- **redis-py 8 works with the default client.** After `HELLO 3`, nil
  replies are sent as RESP3 nulls; in 0.5.0 redis-py 8 clients hung or
  timed out on any command that returned nil. Once every server is on
  0.5.1, you can drop `protocol=2` from client URLs; leaving it is
  harmless.
- **`DuxxDBClient.ping()`** in `duxxdb-integrations` returns `True` on a
  healthy server.
- **Embedder endpoints are configurable.** `OPENAI_BASE_URL`,
  `COHERE_BASE_URL` and `DUXX_EMBEDDER_DIM` are new and optional; without
  them the embedders behave as before. See
  [Embeddings](../concepts/embeddings.md#other-endpoints-and-dimensions).
- The packaged Compose file and Kubernetes manifest default to the
  `v0.5.0` image instead of `v0.2.2`. Set the image to the release you
  deploy.

## Upgrading from 0.4.x to 0.5.0

0.5.0 brings together the 0.4.x releases (lean rows, index repair on
open, the `words` tokenizer) and the features developed after 0.4.0
(metadata, filters, erasure, batch and idempotent writes, key-scoped
recall). Read these notes before you upgrade.

### Recall is scoped to the key (breaking)

`RECALL`, `RECALL.FILTER`, gRPC `Recall`, the MCP `recall` tool and
`recall` in the Python, Node and Rust APIs now return only memories
stored under the key you pass. In 0.4.x the key was ignored and recall
searched every memory in the store.

- If your application stored memories under several keys and recalled
  them together, store them under one key, or call each key separately
  and merge the results. In embedded Rust,
  `MemoryStore::recall_all_keys(query_text, query_vec, k)` searches
  across keys.
- If you filtered results by key on the client, that filter now has
  nothing to remove; it can stay.
- The key still isn't an access boundary: a client with `read` access
  can recall any key. Keep tenants that must not see each other's data
  in separate stores. See [Memory](../primitives/memory.md#keys-and-isolation).

### `HELLO` and RESP3 clients

`HELLO` now follows `HELLO [protover [AUTH user token] [SETNAME name]]`.
`HELLO 3` replies with a RESP3 map, `HELLO 2` or no version with the
flat array, and other versions with `NOPROTO`. The reply also carries
`duxx_protocol` (`1`). redis-py 8 and other clients that default to
RESP3 now complete the handshake without `protocol=2`, but 0.5.0 still
sends nil replies in RESP2 form, which redis-py 8 can't read: any command
that returns nil hangs or times out. Keep `protocol=2` with redis-py 8
against 0.5.0, or upgrade to 0.5.1. See
[RESP commands](../reference/resp-commands.md#hello).

### `--storage dir:` also persists the other primitives

With `--storage dir:<path>` (or `DUXX_STORAGE=dir:<path>`) and no
`--phase7-storage`, `duxx-server` now stores traces, prompts, datasets,
evals, replay and cost under `<path>/phase7`. In 0.4.x they stayed in
memory unless `--phase7-storage` was set.

- If you already set `--phase7-storage` or `DUXX_PHASE7_STORAGE`,
  nothing changes.
- Otherwise, expect a new `phase7` directory and more disk writes: each
  change to those primitives is a redb transaction. Snapshots of the
  `dir:` store include it.
- To keep the 0.4.x behaviour, pass `--phase7-storage memory`.

### Existing `dir:` stores

Existing `dir:` stores open unchanged; there is nothing to migrate.
0.5.0 stores more fields in each memory row (`kind`, `tags`, `provenance`
and the usage counters). Rows written by earlier versions don't have them
and load with no metadata and zero usage counters. New rows are written
in the new layout beside the old ones. Take a snapshot before upgrading
anyway.

Going back also works: a 0.4.x binary reads rows written by 0.5.0 and
ignores the new fields.

### Optional: the compact vector index

`DUXX_VECTOR_INDEX=compact` switches a persistent store to a vector
index that uses about a tenth of the memory per point. It's off by
default. When you turn it on, the existing `hnsw_rs` files are left in
place and the compact index is built from the rows on the next start,
which takes time proportional to the number of memories. Turning it off
again goes back to the `hnsw_rs` files and adds the rows they're
missing. See [Vector index](../concepts/hybrid-recall.md#vector-index).

### Carried over from 0.4.1 to 0.4.3

These work as they did in 0.4.3. If you upgrade from 0.4.0, they're new:

| Feature | Since |
|---|---|
| `DUXX_LEAN_ROWS=1`: keep row text and embeddings on disk rather than in RAM, for persistent stores. In 0.5.0 lean rows also keep `kind`, `tags`, `provenance` and the usage counters in memory. | 0.4.1 |
| Opening a store repairs stale indexes instead of re-adding every row | 0.4.2 |
| `DUXX_TEXT_TOKENIZER=words`: keep Indian-script words whole; the text index is rebuilt once when the setting changes | 0.4.3 |

### New in 0.5.0

| Feature | Where |
|---|---|
| Idempotent, batch and metadata writes | `REMEMBER.IDEM`, `REMEMBER.BATCH`, `REMEMBER.META`; gRPC `RememberBatch` and `RememberRequest` fields; Python and Rust |
| Structured recall filters and keyset scan | `RECALL.FILTER`, `MEMORY.SCAN`; gRPC `Recall` filter fields and `Scan` |
| Erasure by id, key or age, and retention windows | `FORGET`, `FORGET.KEY`, `FORGET.OLDER`; gRPC `Erase`; MCP `forget_by_key`; Python and Rust `set_retention` |
| Automatic compaction threshold | `--auto-compact-ratio` / `DUXX_AUTO_COMPACT_RATIO` |
| Usage-reinforced retention | Eviction under a row cap favours recalled memories |
| Compact vector index | `DUXX_VECTOR_INDEX`, `DUXX_VECTOR_EF` |
| More `INFO` fields | `vector_index`, `vector_index_bytes`, `row_map_bytes` |
| Command-schema version | `duxx_protocol` in `HELLO`, `protocol_version` in gRPC `Stats`, `duxxProtocol` in MCP `initialize` |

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
  This is still the case in 0.5.0.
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
