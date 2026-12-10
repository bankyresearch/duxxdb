# Monitoring

`duxx-server` exposes four signals you can watch:

- a Prometheus text endpoint at `/metrics`,
- a liveness endpoint at `/health`,
- logs, controlled by `RUST_LOG`,
- an optional JSON-lines security audit log.

`duxx-grpc` adds the standard gRPC health service. The metric catalogue is
in [Metrics reference](../reference/metrics.md).

## Enable the metrics listener

The metrics listener is off by default. Turn it on with `--metrics-addr` or
`DUXX_METRICS_ADDR`. It is a separate plain-HTTP listener, independent of
the RESP port:

```bash
duxx-server --addr 0.0.0.0:6379 \
  --storage dir:/var/lib/duxxdb \
  --metrics-addr 127.0.0.1:9100
```

The listener serves three paths:

| Path | Response |
|---|---|
| `/metrics` | Prometheus text exposition format, `200` |
| `/health` | Body `ok`, `200`, as long as the process is running |
| anything else | `404 not found` |

The endpoint has no authentication and no TLS, even when the RESP port has
both. Bind it to a private interface (`127.0.0.1` or a cluster-internal
address) and do not publish it to the internet.

Check it:

```bash
curl -s http://127.0.0.1:9100/health
# ok
curl -s http://127.0.0.1:9100/metrics | grep -v '^#'
```

## Metrics

All metric names start with `duxx_resp_`. The full catalogue, with types
and labels, is in the [Metrics reference](../reference/metrics.md). For
operations, what matters is when each one is updated.

**Reliable:**

- `duxx_resp_connections_total` (counter): connections accepted.
- `duxx_resp_active_connections` (gauge): connections open now.
- `duxx_resp_errors_total{kind}` (counter): `kind="conn"` counts
  connections that ended with an error; `kind="conn_limit"` counts
  connections rejected by `--max-connections`; `kind="command"` counts
  commands that returned an error reply.
- `duxx_resp_commands_total{cmd}` (counter) and
  `duxx_resp_command_duration_seconds{cmd}` (histogram): every command,
  by name. Unknown, unauthenticated, denied and malformed requests are
  grouped under the fixed labels `(unknown)`, `(unauthenticated)`,
  `(denied)` and `(invalid)`; `(invalid)` also covers commands rejected
  on a connection in subscribe mode.
- `duxx_resp_remembers_total` and `duxx_resp_recalls_total` (counters):
  successful `REMEMBER*` and `RECALL*` calls.

**Refreshed only at certain moments:** `duxx_resp_memory_count`,
`duxx_resp_session_count`, `duxx_resp_memory_compactions` and
`duxx_resp_memory_tombstone_ratio` are updated when a new connection is
accepted, and the compaction gauges also after `COMPACT`
(`crates/duxx-server/src/lib.rs`, around lines 620 to 627). With
long-lived pooled connections they can lag well behind the real values.

!!! note "Changed in 0.5.1"
    In 0.5.0 and earlier, `duxx_resp_commands_total`,
    `duxx_resp_command_duration_seconds`, `duxx_resp_remembers_total` and
    `duxx_resp_recalls_total` were registered but never incremented, so
    they always read zero. On those versions, measure request rate and
    latency on the client side.

### Prometheus scrape config

`packaging/docker/prometheus.yml` scrapes the Compose service:

```yaml
scrape_configs:
  - job_name: duxxdb
    static_configs:
      - targets: ["duxxdb:9100"]
```

The Kubernetes manifest annotates the pod with `prometheus.io/scrape`,
`prometheus.io/port: "9100"` and `prometheus.io/path: /metrics` for
annotation-based discovery.

### Suggested alerts

| Condition | Expression (sketch) |
|---|---|
| Target down | `up{job="duxxdb"} == 0` |
| Near the connection cap | `duxx_resp_active_connections > 0.8 * <your DUXX_MAX_CONNECTIONS>` |
| Connections being rejected | `rate(duxx_resp_errors_total{kind="conn_limit"}[5m]) > 0` |
| Many connection errors | `rate(duxx_resp_errors_total{kind="conn"}[5m]) > <baseline>` |
| Many failed commands | `rate(duxx_resp_errors_total{kind="command"}[5m]) > <baseline>` |
| Slow recall | `histogram_quantile(0.99, sum by (le) (rate(duxx_resp_command_duration_seconds_bucket{cmd="RECALL"}[5m]))) > 0.05` |
| Index bloat after deletes (approximate; the gauge lags) | `duxx_resp_memory_tombstone_ratio > 0.3`; run `COMPACT`, or set `--auto-compact-ratio` |
| Approaching the memory cap (approximate; the gauge lags) | `duxx_resp_memory_count > 0.9 * <your DUXX_MAX_MEMORIES>` |

## Health checks

### RESP server

There are two ways to check `duxx-server`:

- **HTTP `/health`** on the metrics listener returns `ok` whenever the
  process is up. It does not check storage. Use it for liveness.
- **RESP `PING`** on the main port returns `PONG`. `PING` is one of the
  commands allowed before `AUTH`, so it works with authentication enabled
  and confirms the RESP listener is accepting connections. Use it for
  readiness.

```bash
redis-cli -h 127.0.0.1 -p 6379 PING
```

The Docker image `HEALTHCHECK` and the Kubernetes readiness probe both use
`redis-cli PING`; the Kubernetes liveness probe uses `GET /health`.

### gRPC server

`duxx-grpc` registers the standard `grpc.health.v1.Health` service. It
answers without authentication, so orchestrators can probe it directly.
The service reports `SERVING` for `duxx.v1.Duxx`.

```bash
grpcurl -plaintext 127.0.0.1:50051 grpc.health.v1.Health/Check
```

In Kubernetes 1.24 or newer you can use a native gRPC probe:

```yaml
livenessProbe:
  grpc:
    port: 50051
```

### MCP server

`duxx-mcp` speaks MCP over stdio and has no network listener. Its health is
the health of the agent process that launched it; watch its stderr log.

## Logging

All three servers use `tracing` with an `EnvFilter`. Set the level with
`RUST_LOG`; the default is `info`.

| Binary | Log destination |
|---|---|
| `duxx-server` | stdout |
| `duxx-grpc` | stdout |
| `duxx-mcp` | stderr (stdout carries the MCP protocol) |

Useful filters:

```bash
RUST_LOG=info                          # production default
RUST_LOG=warn                          # quieter
RUST_LOG=debug                         # troubleshooting, verbose
RUST_LOG=info,hnsw_rs=warn,tantivy=warn   # hide index-library chatter
RUST_LOG=duxx_server=debug,info        # debug only the server crate
```

At `info`, the dependencies `hnsw_rs` and `tantivy` log index details on
every open (HNSW parameters, `save metas`). The
`info,hnsw_rs=warn,tantivy=warn` filter removes most of that.

Log lines worth watching for:

| Message | Meaning |
|---|---|
| `starting duxx-server version=... storage=...` | Startup, with the effective configuration |
| `opened memory store rows=... vectors_loaded=... text_rebuilt=...` | Store opened; `vectors_loaded` came from the HNSW dump, `vectors_added` had to be rebuilt |
| `running without authentication` | No token or role keys are set (warning) |
| `authentication ENABLED` / `security audit log ENABLED` | Security features active |
| `TLS termination ENABLED` / `mTLS termination ENABLED` | TLS active |
| `N connections did not close within Ns drain window` | Shutdown drain timed out (warning) |
| `metrics endpoint stopped` | The metrics listener failed, for example the port was taken (warning) |

Logs are human-readable text with ANSI colour codes. If your log shipper
needs plain text, strip the escape codes in the pipeline.

## Audit log

Set `--audit-log PATH` or `DUXX_AUDIT_LOG=PATH` to append one JSON object
per line for security-relevant events. The parent directory is created if
missing. An example from a v0.4.3 server:

```json
{"command":"AUTH","detail":null,"outcome":"error","principal":"unauthenticated","role":null,"surface":"resp","tenant":null,"ts_unix_ns":1796900452050106100}
{"command":"AUTH","detail":null,"outcome":"ok","principal":"admin","role":"admin","surface":"resp","tenant":null,"ts_unix_ns":1796900452050434100}
{"command":"REMEMBER","detail":null,"outcome":"ok","principal":"admin","role":"admin","surface":"resp","tenant":null,"ts_unix_ns":1796900452056667600}
{"command":"CLIENT","detail":"unauthenticated","outcome":"denied","principal":"unauthenticated","role":null,"surface":"resp","tenant":null,"ts_unix_ns":1796900419938528900}
```

| Field | Meaning |
|---|---|
| `ts_unix_ns` | Event time, nanoseconds since the Unix epoch |
| `surface` | Protocol surface, `resp` for the RESP server |
| `principal` | Authenticated principal name; `admin` for the single `DUXX_TOKEN`, `unauthenticated` before `AUTH` |
| `role` | `read`, `write` or `admin`, or `null` before `AUTH` |
| `tenant` | Tenant label from the role key, if one was given; recorded only |
| `command` | RESP command name |
| `outcome` | `ok`, `error` or `denied` |
| `detail` | Reason for a denial, when there is one |

What gets recorded: every `AUTH` attempt, every write or admin command
(success or failure), and every denied command. Successful read commands
such as `RECALL` are not recorded.

The server only appends; it does not rotate the file. Use `logrotate` with
`copytruncate`, or restart the server after moving the file, and ship the
file to your log system. See [Security](security.md#audit-log) for how the
audit log fits with role keys.
