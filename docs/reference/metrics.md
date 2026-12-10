# Metrics and health

`duxx-server` can expose Prometheus metrics and a plain health endpoint. `duxx-grpc` exposes the standard gRPC health service. `duxx-mcp` has neither, because it runs as a child process of an MCP client.

For dashboards, alerts and logs, see [Monitoring](../operations/monitoring.md).

## Turning the endpoint on

The metrics endpoint is off by default. Start the server with `--metrics-addr` (or `DUXX_METRICS_ADDR`) to serve it on a separate HTTP listener:

```bash
duxx-server --addr 127.0.0.1:6379 --metrics-addr 127.0.0.1:9100
```

| Path | Response |
|---|---|
| `/metrics` | Prometheus text exposition format. |
| `/health` | `200 OK` with body `ok`. |
| anything else | `404` with body `not found`. |

The endpoint has no authentication or TLS of its own. Bind it to a private interface, or protect it at the network level.

```bash
curl -s http://127.0.0.1:9100/health
# ok
```

## Metrics

All metric names start with `duxx_resp_`. They describe the RESP server process. The **Updated** column says when the server changes each value, as of 0.5.1.

| Metric | Type | Labels | Meaning | Updated |
|---|---|---|---|---|
| `duxx_resp_connections_total` | counter | — | TCP connections accepted since start. | on each accepted connection |
| `duxx_resp_active_connections` | gauge | — | Connections open now. | on connect and disconnect |
| `duxx_resp_errors_total` | counter | `kind` | Errors by kind: `conn` (a connection ended with an error), `conn_limit` (a connection was refused by `--max-connections`) and `command` (a command returned an error reply). | when those happen |
| `duxx_resp_memory_count` | gauge | — | Memories in the store. | when a connection is accepted |
| `duxx_resp_session_count` | gauge | — | Sessions tracked. | when a connection is accepted |
| `duxx_resp_memory_compactions` | gauge | — | Index compactions performed, manual and automatic. | on connect and after `COMPACT` |
| `duxx_resp_memory_tombstone_ratio` | gauge | — | `(indexed - live) / live`. A rising value means deleted rows are waiting for compaction. | on connect and after `COMPACT` |
| `duxx_resp_commands_total` | counter | `cmd` | Commands processed, by name, including those that failed. | on every command |
| `duxx_resp_command_duration_seconds` | histogram | `cmd` | Per-command latency. Buckets 100 µs to 100 ms. | on every command |
| `duxx_resp_remembers_total` | counter | — | Successful `REMEMBER`, `REMEMBER.IDEM`, `REMEMBER.META` and `REMEMBER.BATCH` calls (one per call, not per row). | on each such call |
| `duxx_resp_recalls_total` | counter | — | Successful `RECALL` and `RECALL.FILTER` calls. | on each such call |

The `cmd` label is the upper-cased command name, for example `RECALL`, for commands the server ran, including those that returned an error such as a wrong argument count. Requests that never reach a command share fixed labels, so a client can't create an unbounded number of series:

| `cmd` value | Meaning |
|---|---|
| `(unknown)` | The command name isn't a DuxxDB command. |
| `(unauthenticated)` | Rejected with `NOAUTH` before `AUTH`. |
| `(denied)` | Rejected with `NOPERM` because the principal's role doesn't allow it. |
| `(invalid)` | Malformed request, for example an empty array or a command name that isn't a string, or a command rejected on a connection in subscribe mode. |

Every error reply, including these, also counts as `duxx_resp_errors_total{kind="command"}`.

!!! note "Changed in 0.5.1"
    In 0.5.0 and earlier, `duxx_resp_commands_total`, `duxx_resp_command_duration_seconds`, `duxx_resp_remembers_total` and `duxx_resp_recalls_total` were registered but never updated, so they always read 0, and `duxx_resp_errors_total` had no `command` kind.

The store-size gauges are refreshed only when a new client connects, so with long-lived connection pools they can lag behind. For current counts, run `INFO` or the gRPC `Stats` RPC.

Useful queries:

```promql
# New connections per second
rate(duxx_resp_connections_total[5m])

# Connections refused by --max-connections
increase(duxx_resp_errors_total{kind="conn_limit"}[1h])

# Compaction backlog
duxx_resp_memory_tombstone_ratio > 0.2

# Commands per second, by command
sum by (cmd) (rate(duxx_resp_commands_total[5m]))

# p99 RECALL latency
histogram_quantile(0.99, sum by (le) (rate(duxx_resp_command_duration_seconds_bucket{cmd="RECALL"}[5m])))

# Share of commands that failed
sum(rate(duxx_resp_errors_total{kind="command"}[5m])) / sum(rate(duxx_resp_commands_total[5m]))
```

## gRPC health

`duxx-grpc` serves `grpc.health.v1.Health`. `Check` needs no token. With [`grpc_health_probe`](https://github.com/grpc-ecosystem/grpc-health-probe):

```bash
grpc_health_probe -addr=127.0.0.1:50051
```

The server doesn't enable gRPC reflection, so tools such as grpcurl need the `.proto` files passed with `-proto`.

Kubernetes can use it directly as a gRPC probe:

```yaml
livenessProbe:
  grpc:
    port: 50051
```

The `Stats` RPC also reports memory count, sessions, dimension and version; see [gRPC API](grpc-api.md#statsrequest-and-statsresponse).

## INFO

On the RESP port, `INFO` returns the server name, version, memory count, session count and embedding dimension, plus how the memory store is laid out in RAM: `lean_rows`, `text_tokenizer`, `vector_index`, `vector_index_bytes` and `row_map_bytes`. The field list is in [RESP commands](resp-commands.md#command-info-quit). It works on any connection a client can open, so it's a quick check when the metrics endpoint is off.
