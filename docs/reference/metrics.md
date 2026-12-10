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

All metric names start with `duxx_resp_`. They describe the RESP server process. The **Updated** column says when the server actually changes each value, as of 0.5.0.

| Metric | Type | Labels | Meaning | Updated |
|---|---|---|---|---|
| `duxx_resp_connections_total` | counter | — | TCP connections accepted since start. | on each accepted connection |
| `duxx_resp_active_connections` | gauge | — | Connections open now. | on connect and disconnect |
| `duxx_resp_errors_total` | counter | `kind` | Errors by kind: `conn` (a connection ended with an error) and `conn_limit` (a connection was refused by `--max-connections`). | when those happen |
| `duxx_resp_memory_count` | gauge | — | Memories in the store. | when a connection is accepted |
| `duxx_resp_session_count` | gauge | — | Sessions tracked. | when a connection is accepted |
| `duxx_resp_memory_compactions` | gauge | — | Index compactions performed, manual and automatic. | on connect and after `COMPACT` |
| `duxx_resp_memory_tombstone_ratio` | gauge | — | `(indexed - live) / live`. A rising value means deleted rows are waiting for compaction. | on connect and after `COMPACT` |
| `duxx_resp_commands_total` | counter | `cmd` | Commands processed, by name. | **not updated yet** |
| `duxx_resp_command_duration_seconds` | histogram | `cmd` | Per-command latency. Buckets 100 µs to 100 ms. | **not updated yet** |
| `duxx_resp_remembers_total` | counter | — | `REMEMBER` calls. | **not updated yet** |
| `duxx_resp_recalls_total` | counter | — | `RECALL` calls. | **not updated yet** |

!!! warning "Partial instrumentation"
    The last four metrics are registered and exported, but the server never increments them, so they always read 0. The store-size gauges are refreshed only when a new client connects, so with long-lived connection pools they can lag behind. For current counts, run `INFO` or the gRPC `Stats` RPC.

Useful queries with the metrics that are updated:

```promql
# New connections per second
rate(duxx_resp_connections_total[5m])

# Connections refused by --max-connections
increase(duxx_resp_errors_total{kind="conn_limit"}[1h])

# Compaction backlog
duxx_resp_memory_tombstone_ratio > 0.2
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
