# gRPC

`duxx-grpc` serves the `duxx.v1.Duxx` service: memory operations, stats and a streaming change feed, with typed messages in any language that has gRPC code generation. It doesn't cover the other primitives; use [RESP](resp.md) for those. Message-level details are in the [gRPC API reference](../reference/grpc-api.md).

## Run the server

```bash
duxx-grpc --addr 127.0.0.1:50051 --embedder hash:32 --token "$DUXX_TOKEN"
```

| Flag | Default | Meaning |
|---|---|---|
| `--addr` | `127.0.0.1:50051` | Listen address. |
| `--embedder` | `hash:32` | Embedder spec; see [Embeddings](../concepts/embeddings.md). |
| `--storage` | in memory | Only `dir:<path>` is supported. |
| `--token` | none | Require `authorization: Bearer <token>` on every call. |
| `--tls-cert`, `--tls-key`, `--tls-client-ca` | none | TLS, and mutual TLS with a client CA. |

The full list is in [Server configuration](../reference/server-config.md#duxx-grpc). Run `duxx-grpc` and `duxx-server` against **different** `dir:` paths; they can't share one directory.

## Generate a client

The proto is `crates/duxx-grpc/proto/duxx.proto`. The server doesn't enable reflection, so tools need the file. For Python:

```bash
pip install grpcio grpcio-tools
python -m grpc_tools.protoc -I crates/duxx-grpc/proto \
    --python_out=. --grpc_python_out=. crates/duxx-grpc/proto/duxx.proto
```

## Call it

```python
import grpc
import duxx_pb2 as pb
import duxx_pb2_grpc as rpc

channel = grpc.insecure_channel("127.0.0.1:50051")
stub = rpc.DuxxStub(channel)
auth = [("authorization", "Bearer " + TOKEN)]

stub.Remember(pb.RememberRequest(key="alice", text="Prefers email over phone"), metadata=auth)
for hit in stub.Recall(pb.RecallRequest(key="alice", query="contact preference", k=3), metadata=auth).hits:
    print(hit.id, round(hit.score, 4), hit.text)
```

This prints `1 0.0164 Prefers email over phone` (recorded against a 0.4.3 server; 0.5.0 ranks this example the same way). A call without the header fails with `UNAUTHENTICATED`. Leave `embedding` empty to have the server embed the text with its configured embedder, or send your own vector of the server's dimension.

## Stream changes

`Subscribe` returns a server stream of `ChangeEvent`s. The pattern is a glob on `<table>.<key>`:

```python
for event in stub.Subscribe(pb.SubscribeRequest(pattern="memory.*"), metadata=auth):
    print(event.channel, event.kind, event.row_id)
```

Events are delivered only while the stream is open; there's no replay of missed events. See [Pub/sub](../primitives/pubsub.md).

## Health checks

`grpc.health.v1.Health/Check` is always served and needs no token, so load balancers and Kubernetes `grpc` probes work without credentials. See [Metrics and health](../reference/metrics.md#grpc-health).
