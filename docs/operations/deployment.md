# Deployment

DuxxDB is a single-node engine. Every deployment below runs one
`duxx-server` process (RESP on TCP) against one data directory, optionally
alongside `duxx-grpc` and `duxx-mcp`. There is no built-in replication or
clustering in this repository, so plan for availability with restarts,
backups and snapshots (see [Backup and restore](backup-restore.md)).

All packaging files referenced here live under `packaging/` in the
repository. The full option list is in
[Server configuration](../reference/server-config.md).

## What every production deployment needs

Whatever the packaging, a production `duxx-server` should run with:

| Setting | Why |
|---|---|
| `DUXX_STORAGE=dir:/var/lib/duxxdb` | Full persistence: rows, the tantivy text index and the HNSW vector index under one directory. Without it, data lives in memory and is lost on exit. |
| `DUXX_PHASE7_STORAGE=dir:/var/lib/duxxdb/phase7` | Persists trace, prompt, dataset, eval, replay and cost primitives. Since 0.5.0 this is the default when `DUXX_STORAGE=dir:/var/lib/duxxdb` is set, so the line is only needed for 0.4.x servers or a different path. |
| `DUXX_TOKEN` or `DUXX_AUTH_KEYS` | Without either, the server accepts unauthenticated clients and logs a warning. |
| `DUXX_METRICS_ADDR` | Enables the Prometheus `/metrics` and `/health` listener. Disabled by default. |
| `--addr 0.0.0.0:6379` | The default listen address is `127.0.0.1:6379`, which is unreachable from outside a container or host. |

The default embedder is `hash:32`, a deterministic toy embedder that is
useful for tests but not for semantic recall. For real workloads set
`DUXX_EMBEDDER` to an OpenAI or Cohere spec and provide the matching API
key, or compute embeddings in your application.

## Docker

The repository `Dockerfile` is a two-stage build: a `rust:1-bookworm`
builder (with `protobuf-compiler` for the gRPC crate) and a
`debian:bookworm-slim` runtime that contains `duxx-server`, `duxx-grpc`,
`duxx-mcp`, `duxx-export` and `duxx-snapshot` in `/usr/local/bin`, plus
`tini` and `redis-cli`.

Image facts:

- Runs as the non-root user `duxxdb` (UID 10001) with working directory
  `/var/lib/duxxdb`.
- Exposes ports 6379 (RESP) and 9100 (metrics).
- Entrypoint is `tini -- duxx-server`; the default command is
  `--addr 0.0.0.0:6379`.
- A `HEALTHCHECK` runs `redis-cli PING`. `PING` is allowed before `AUTH`,
  so the check works with authentication enabled.
- Defaults: `DUXX_EMBEDDER=hash:32`, `RUST_LOG=info`. No storage is
  configured by default, so a bare `docker run` is in-memory only.

Build and run with persistence, auth and metrics:

```bash
docker build -t duxxdb:local .

docker run -d --name duxxdb \
  -p 6379:6379 -p 9100:9100 \
  -v duxxdb-data:/var/lib/duxxdb \
  -e DUXX_STORAGE=dir:/var/lib/duxxdb \
  -e DUXX_PHASE7_STORAGE=dir:/var/lib/duxxdb/phase7 \
  -e DUXX_TOKEN="<your-token>" \
  -e DUXX_METRICS_ADDR=0.0.0.0:9100 \
  duxxdb:local

redis-cli -a "<your-token>" PING
```

Generate a token with `openssl rand -hex 32`.

!!! note "Published images"
    The release workflow (`.github/workflows/release.yml`) pushes a
    multi-arch (amd64 and arm64) image for each release tag to
    `ghcr.io/bankyresearch/duxxdb:<tag>` and moves `:latest`. The compose
    file and Kubernetes manifest default to
    `ghcr.io/bankyresearch/duxxdb:v0.5.0` (files from the v0.5.0 tag and
    earlier still name `v0.2.2`). Set `DUXX_IMAGE` (Compose) or edit the
    `image:` line (Kubernetes) to the release you have tested, rather
    than `latest`.

## Docker Compose

`packaging/docker/docker-compose.yml` runs `duxx-server` with a named
volume, authentication, metrics, resource limits and an optional
Prometheus sidecar.

```bash
cp packaging/docker/.env.example packaging/docker/.env
# Edit packaging/docker/.env and set at least DUXX_TOKEN
docker compose -f packaging/docker/docker-compose.yml up -d

# With the Prometheus sidecar (scrapes duxxdb:9100 every 15s, UI on :9090)
docker compose -f packaging/docker/docker-compose.yml --profile metrics up -d
```

What the compose file sets:

- `DUXX_STORAGE=dir:/var/lib/duxxdb` and
  `DUXX_PHASE7_STORAGE=dir:/var/lib/duxxdb/phase7` on the `duxxdb-data`
  named volume.
- `DUXX_TOKEN` is required: compose refuses to start if it is unset.
  `DUXX_AUTH_KEYS` and `DUXX_AUDIT_LOG` are passed through if set in
  `.env`.
- `DUXX_METRICS_ADDR=0.0.0.0:9100`, published on `DUXX_METRICS_PORT`
  (default 9100).
- All `DUXX_MAX_*` resource limits, with the defaults listed in
  [Security](security.md#resource-limits).
- `--addr 0.0.0.0:6379 --drain-secs 30`, `stop_grace_period: 35s`.
- CPU and memory limits of 2 CPUs and 2 GiB. Raise them for real
  workloads.

Day-two commands:

| Task | Command |
|---|---|
| Stop and keep data | `docker compose down` |
| Stop and delete the data volume | `docker compose down -v` |
| Roll forward to a new image | `docker compose pull && docker compose up -d` |
| Follow logs | `docker compose logs -f duxxdb` |
| Open a client inside the container | `docker compose exec duxxdb redis-cli -a "$DUXX_TOKEN"` |

`docker compose down -v` destroys the named volume and every memory in
it. Take a snapshot first if you need the data.

To enable TLS, mount certificates into the container and add
`DUXX_TLS_CERT`, `DUXX_TLS_KEY` and, for mutual TLS,
`DUXX_TLS_CLIENT_CA` to the `environment` block. See
[Security](security.md#tls-and-mutual-tls).

## Shutdown signal

`duxx-server` shuts down gracefully on `SIGINT` (Ctrl+C) or `SIGTERM`: it
stops accepting connections, drains in-flight ones for `--drain-secs`
(default 30), then commits the text index and writes the HNSW dump, so
the next start can skip the index rebuild. `duxx-grpc` stops and saves
its indexes on the same signals; it has no drain window. On Windows,
both react to Ctrl+C, Ctrl+Break, closing the console window, logoff and
system shutdown. Windows allows only a few seconds after a close, logoff
or shutdown event, so a long drain may be cut short there.

`SIGTERM` is what `docker stop`, Compose, systemd and Kubernetes send, so
the packaged files need no extra settings. Keep the orchestrator's grace
period longer than `--drain-secs`; the packaged files do
(`stop_grace_period: 35s` in Compose, `TimeoutStopSec=45s` in the systemd
unit, `terminationGracePeriodSeconds: 45` in Kubernetes).

!!! note "Fixed in 0.5.1"
    0.5.0 and earlier handled only `SIGINT` (Ctrl+C on Windows). `SIGTERM`
    ended the process without the drain or the index save. Rows written
    to `dir:` or `redb:` storage were on disk either way, but the indexes
    were repaired or rebuilt from the rows on the next start. Upgrading
    fixes it. On 0.5.0, send `SIGINT` instead: `docker run --stop-signal
    SIGINT` (or `stop_signal: SIGINT` in Compose), `KillSignal=SIGINT` in
    a systemd drop-in (`systemctl edit duxxdb`), or a custom image with
    `STOPSIGNAL SIGINT` for Kubernetes.

## Kubernetes

`packaging/k8s/duxxdb.yaml` contains a ConfigMap, a ClusterIP Service, a
headless Service and a single-replica StatefulSet. Keep `replicas: 1`:
the engine is single-node and each pod owns its own volume.

```bash
kubectl create namespace duxxdb
kubectl -n duxxdb create secret generic duxxdb-token \
  --from-literal=token="$(openssl rand -hex 32)"
kubectl -n duxxdb apply -f packaging/k8s/duxxdb.yaml

kubectl -n duxxdb get pods
kubectl -n duxxdb port-forward svc/duxxdb 6379:6379
redis-cli -p 6379 -a "$(kubectl -n duxxdb get secret duxxdb-token \
  -o jsonpath='{.data.token}' | base64 -d)" PING
```

What the manifest sets up:

- Configuration from the `duxxdb-config` ConfigMap (storage, embedder,
  metrics address, `DUXX_MAX_*` limits, `RUST_LOG`). `DUXX_TOKEN` comes
  from the `duxxdb-token` Secret.
- A 10 GiB `ReadWriteOnce` volume claim mounted at `/var/lib/duxxdb`.
- Liveness probe: HTTP `GET /health` on port 9100. Readiness probe:
  `redis-cli PING` on 6379.
- Pod annotations `prometheus.io/scrape`, `prometheus.io/port: "9100"`
  and `prometheus.io/path: /metrics`.
- Non-root (UID/GID 10001), read-only root filesystem, all capabilities
  dropped, no privilege escalation.
- Requests of 250m CPU and 256 MiB, limits of 2 CPUs and 2 GiB.
- `terminationGracePeriodSeconds: 45`, longer than `--drain-secs 30`.

Pin the image to the version you have tested instead of the tag in the
file. To expose the gRPC server as well, add a second container running
`duxx-grpc` against its own storage directory; `duxx-grpc` and
`duxx-server` should not open the same `dir:` path at the same time.

## systemd

`packaging/systemd/duxxdb.service` runs
`/usr/bin/duxx-server --addr 0.0.0.0:6379 --drain-secs 30` as the
`duxxdb` user and reads everything else from
`/etc/duxxdb/duxx.env` (`EnvironmentFile=`).

The unit restarts on failure (`Restart=on-failure`, `RestartSec=2s`),
raises `LimitNOFILE` to 65536 and applies a sandbox: `ProtectSystem=strict`
with only `/var/lib/duxxdb` writable, `NoNewPrivileges`,
`PrivateTmp`, `PrivateDevices`, `MemoryDenyWriteExecute` and related
flags (systemd 232 or newer).

`packaging/systemd/duxx.env` is the configuration template. It sets
`DUXX_STORAGE`, `DUXX_PHASE7_STORAGE`, `DUXX_EMBEDDER=hash:32`,
`DUXX_METRICS_ADDR=127.0.0.1:9100` and `RUST_LOG=info`, and leaves
`DUXX_TOKEN` empty for you (or the `.deb` post-install script) to fill.

If you write the audit log under `/var/log/duxxdb`, add that path to
`ReadWritePaths=` in a drop-in, because `ProtectSystem=strict` makes the
rest of the filesystem read-only:

```ini
# sudo systemctl edit duxxdb
[Service]
ReadWritePaths=/var/lib/duxxdb /var/log/duxxdb
```

Manual install from a release tarball:

```bash
sudo install -m 0755 duxx-server duxx-grpc duxx-mcp duxx-export duxx-snapshot /usr/bin/
sudo useradd --system --home /var/lib/duxxdb --shell /usr/sbin/nologin duxxdb
sudo install -d -o duxxdb -g duxxdb -m 0750 /var/lib/duxxdb
sudo install -d /etc/duxxdb
sudo install -m 0640 -g duxxdb packaging/systemd/duxx.env /etc/duxxdb/duxx.env
sudo install -m 0644 packaging/systemd/duxxdb.service /lib/systemd/system/
# set DUXX_TOKEN in /etc/duxxdb/duxx.env, then:
sudo systemctl daemon-reload
sudo systemctl enable --now duxxdb
journalctl -u duxxdb -f
```

## Debian package (.deb)

Each release publishes an amd64 package, for example
`duxx-server_0.5.0-1_amd64.deb` on the
[v0.5.0 release page](https://github.com/bankyresearch/duxxdb/releases/tag/v0.5.0).
Verify it against `duxxdb-v0.5.0-SHA256SUMS` before installing.

```bash
sha256sum -c --ignore-missing duxxdb-v0.5.0-SHA256SUMS
sudo apt install ./duxx-server_0.5.0-1_amd64.deb
```

The package:

- Installs `duxx-server`, `duxx-grpc`, `duxx-mcp`, `duxx-export` and
  `duxx-snapshot` into `/usr/bin`.
- Installs the systemd unit and `/etc/duxxdb/duxx.env` (marked as a
  conffile, so upgrades keep your edits).
- Creates the `duxxdb` system user and `/var/lib/duxxdb` (mode 0750).
- Generates a random `DUXX_TOKEN` if the env file still has an empty
  `DUXX_TOKEN=` line, and locks the file to mode 0640.
- Enables the unit but does not start it, and restarts it after upgrades.
- Depends on `adduser` and `redis-tools`.

After installing:

```bash
sudo systemctl start duxxdb
sudo systemctl status duxxdb
redis-cli -a "$(sudo grep ^DUXX_TOKEN /etc/duxxdb/duxx.env | cut -d= -f2)" PING
```

To build the package yourself: `cargo install cargo-deb`, then
`cargo build --release -p duxx-server -p duxx-grpc -p duxx-mcp -p duxx-coldtier`
and `cargo deb -p duxx-server --no-build`.

## Production checklist

Before you put real data in:

- [ ] Persistent storage: `DUXX_STORAGE=dir:...` and
      `DUXX_PHASE7_STORAGE=dir:...` on a durable volume.
- [ ] Authentication: `DUXX_TOKEN` set to a random value of at least 32
      bytes, or role keys in `DUXX_AUTH_KEYS`. Give applications `read` or
      `write` keys and keep `admin` keys for operators.
- [ ] Network: bind to a private interface or put the server behind a
      firewall. Enable TLS (`DUXX_TLS_CERT` and `DUXX_TLS_KEY`) when
      traffic leaves the host.
- [ ] Metrics: `DUXX_METRICS_ADDR` set, bound to a private address, and
      scraped by Prometheus. `/metrics` has no authentication.
- [ ] Audit log: `DUXX_AUDIT_LOG` on durable storage and shipped to your
      log system.
- [ ] Resource limits: review the `DUXX_MAX_*` values and
      `DUXX_MAX_MEMORIES` for your workload.
- [ ] Embedder: a real embedder instead of `hash:32`, with its API key
      provided through a secret, not a command-line flag.
- [ ] Backups: scheduled `duxx-snapshot create` of a quiesced copy and a
      tested restore. See [Backup and restore](backup-restore.md).
- [ ] Shutdown: grace period longer than `--drain-secs`, and the
      shutdown signal chosen deliberately (see [Shutdown signal](#shutdown-signal)).
- [ ] Versions: binaries, image tag and client libraries pinned to the
      same release. See [Upgrading](upgrading.md).
- [ ] Logs: `RUST_LOG=info` (or `warn`) and log rotation in place.

## Next steps

- [Monitoring](monitoring.md)
- [Security](security.md)
- [Troubleshooting](troubleshooting.md)
