# Pub/sub change streams

DuxxDB can tell you when memories change, so another process can react
without polling: refresh a cache, update a UI, or start a background
job when a user's memory grows.

There are three layers:

- **`ChangeBus`** (crate `duxx-reactive`) is an in-process broadcast
  channel. Each store owns one and publishes a `ChangeEvent` for each
  change.
- **`duxx-server`** exposes the memory store's events over RESP with
  Redis-style `SUBSCRIBE` and `PSUBSCRIBE`.
- **`duxx-grpc`** exposes the same events as the server-streaming
  `Subscribe` RPC.

## What is published

Only **memory** events reach subscribers on the servers.

| Event field | Meaning |
|---|---|
| `table` | `memory` |
| `key` | The memory's key, for example `alice` |
| `row_id` | The memory id |
| `kind` | `insert` for a new memory, `delete` when a memory is removed (forget, erasure, retention, or eviction by the row cap) |

The event is routed on channel `<table>.<key>`, for example
`memory.alice`. Events carry ids, not text; call `RECALL` or
`MEMORY.SCAN` (unreleased, on master) if you need the content.

The trace, prompt, dataset, eval, replay and cost registries also
publish events on their own buses (channels such as `trace.<trace_id>`
or `prompt.<name>`), but `duxx-server` and `duxx-grpc` do not forward
them. A `PSUBSCRIBE trace.*` is accepted and stays silent. To consume
those events, use the registry's `subscribe()` method in Rust.

Events are delivered live only. There is no history or replay: a
subscriber that connects later, or falls too far behind (the bus keeps
1024 events), misses them.

## RESP

`SUBSCRIBE channel` matches either the exact channel (`memory.alice`)
or the table name: `SUBSCRIBE memory` receives every memory event.
`PSUBSCRIBE pattern` matches channels with a glob: `*` matches any run
of characters, `?` one character, and `\` escapes the next character.
Character classes (`[abc]`) are not supported.

Each command takes exactly one channel or pattern; send several
commands to subscribe to more. While subscribed, a connection accepts
only `SUBSCRIBE`, `UNSUBSCRIBE`, `PSUBSCRIBE`, `PUNSUBSCRIBE`, `PING`
and `QUIT`.

=== "redis-cli"

    ```text
    $ redis-cli -p 6379 PSUBSCRIBE 'memory.alice*'
    1) "psubscribe"
    2) "memory.alice*"
    3) (integer) 1
    1) "pmessage"
    2) "memory.alice*"
    3) "memory.alice"
    4) "{\"table\":\"memory\",\"key\":\"alice\",\"row_id\":4,\"kind\":\"insert\"}"
    ```

    In a second terminal: `redis-cli -p 6379 REMEMBER alice Alice moved to Lisbon`.

=== "Python (redis-py)"

    ```python
    import json
    import redis

    r = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True, protocol=2)
    p = r.pubsub()
    p.psubscribe("memory.alice*")      # one user's memories
    p.subscribe("memory")              # or every memory event

    for msg in p.listen():
        if msg["type"] in ("message", "pmessage"):
            event = json.loads(msg["data"])
            print(msg["channel"], event["kind"], event["row_id"])
    ```

    The payload is JSON:
    `{"table":"memory","key":"alice","row_id":4,"kind":"insert"}`. With
    redis-py 8 or later, pass `protocol=2`.

=== "gRPC"

    ```text
    duxx.v1.Duxx/Subscribe  {"pattern": "memory.alice*"}
    ```

    The server streams `ChangeEvent` messages with `table`, `key`,
    `row_id`, `kind` (`INSERT`, `UPDATE`, `DELETE`) and `channel`. An
    empty pattern matches every event. Slow consumers skip events they
    fall behind on. See the [gRPC reference](../reference/grpc-api.md).

=== "Rust"

    ```rust
    use duxx_memory::MemoryStore;
    use duxx_reactive::ChangeKind;

    let store = MemoryStore::new(384);
    let mut rx = store.subscribe();             // tokio broadcast receiver
    tokio::spawn(async move {
        while let Ok(event) = rx.recv().await {
            if event.kind == ChangeKind::Insert {
                println!("{} row {}", event.channel(), event.row_id);
            }
        }
    });
    ```

    `TraceStore`, `PromptRegistry`, `DatasetRegistry`, `EvalRegistry`,
    `ReplayRegistry` and `CostLedger` have the same `subscribe()`
    method.

The embedded Python and Node bindings do not expose change events.

## Security

When the server requires authentication, a connection must `AUTH`
before it can subscribe. See [Security](../operations/security.md).

## See also

- [Memory](memory.md)
- [RESP surface](../surfaces/resp.md) and [gRPC surface](../surfaces/grpc.md)
