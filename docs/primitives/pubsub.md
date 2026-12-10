# Pub/sub change streams

DuxxDB can tell you when its data changes, so another process can react
without polling: refresh a cache, update a UI, start a background job
when a user's memory grows, or alert when a tenant nears its budget.

There are three layers:

- **`ChangeBus`** (crate `duxx-reactive`) is an in-process broadcast
  channel. Each store owns one and publishes a `ChangeEvent` for each
  change.
- **`duxx-server`** exposes the events of every store (memory, traces,
  prompts, datasets, evals, replay and cost) over RESP with Redis-style
  `SUBSCRIBE` and `PSUBSCRIBE`.
- **`duxx-grpc`** exposes the memory store's events as the
  server-streaming `Subscribe` RPC.

## What is published

Every event is a JSON object with four fields:

| Event field | Meaning |
|---|---|
| `table` | The store, for example `memory` or `prompt` (see below) |
| `key` | What changed within the store, for example the memory key `alice` |
| `row_id` | A number whose meaning depends on the store; `0` where it has none |
| `kind` | `insert`, `update` or `delete` |

The event is routed on channel `<table>.<key>`, for example
`memory.alice`. Events carry ids, not content; read the record (for
example with `RECALL`, `MEMORY.SCAN` or `PROMPT.GET`) if you need it.

`duxx-server` publishes these events:

| Channel | `row_id` | Published when |
|---|---|---|
| `memory.<key>` | The memory id | `insert`: a memory is stored. `delete`: a memory is removed (forget, erasure, retention, or eviction by the row cap). |
| `trace.<trace_id>` | `0` | `insert`: the first span of a trace is recorded. `update`: a later span is recorded or a span is closed. |
| `prompt.<name>` | The version (`0` for an untag) | `insert`: `PROMPT.PUT`. `update`: `PROMPT.TAG`, `PROMPT.UNTAG`. `delete`: `PROMPT.DELETE`. |
| `dataset.<name>` | The version (`0` for create and untag) | `insert`: `DATASET.ADD` (and `DATASET.FROM_RECALL`). `update`: `DATASET.CREATE`, `DATASET.TAG`, `DATASET.UNTAG`. `delete`: `DATASET.DELETE`. |
| `eval.<run_id>` | `0` | `insert`: `EVAL.START`. `update`: `EVAL.SCORE`, `EVAL.COMPLETE`, `EVAL.FAIL`. |
| `replay.<trace_id>` | The invocation index | `insert`: `REPLAY.CAPTURE`. |
| `replay.<run_id>` | The invocation index, or `0` | `insert`: `REPLAY.START`. `update`: `REPLAY.STEP`, `REPLAY.RECORD`, `REPLAY.COMPLETE`, `REPLAY.FAIL`. |
| `cost.<tenant>` | `0` | `insert`: `COST.RECORD`. `update`: `COST.SET_BUDGET`. `delete`: `COST.DELETE_BUDGET`. |
| `cost.alerts.<tenant>` | `0` | `update`: a `COST.RECORD` leaves the tenant at `warning` or `exceeded`. |

!!! note "Changed in 0.5.1"
    In 0.5.0 and earlier, `duxx-server` forwarded only memory events. The
    other stores published on their own buses, but a `PSUBSCRIBE
    prompt.*` was accepted and stayed silent. The gRPC `Subscribe` RPC
    still carries only memory events.

Events are delivered live only. There is no history or replay: a
subscriber that connects later, or falls too far behind (the bus keeps
1024 events), misses them.

## RESP

`SUBSCRIBE channel` matches either the exact channel (`memory.alice`)
or the table name: `SUBSCRIBE memory` receives every memory event, and
`SUBSCRIBE cost.alerts` every budget alert. `SUBSCRIBE cost` receives
ledger and budget events but not alerts, whose table is `cost.alerts`;
`PSUBSCRIBE cost.*` receives both.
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

    r = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
    p = r.pubsub()
    p.psubscribe("memory.alice*")      # one user's memories
    p.subscribe("memory")              # or every memory event
    p.subscribe("cost.alerts")         # budget warnings for any tenant

    for msg in p.listen():
        if msg["type"] in ("message", "pmessage"):
            event = json.loads(msg["data"])
            print(msg["channel"], event["kind"], event["row_id"])
    ```

    The payload is JSON:
    `{"table":"memory","key":"alice","row_id":4,"kind":"insert"}`.
    Against a server before 0.5.1 (0.4.x or 0.5.0) with redis-py 8 or
    later, pass `protocol=2`.

=== "gRPC"

    ```text
    duxx.v1.Duxx/Subscribe  {"pattern": "memory.alice*"}
    ```

    The server streams `ChangeEvent` messages with `table`, `key`,
    `row_id`, `kind` (`INSERT`, `UPDATE`, `DELETE`) and `channel`. An
    empty pattern matches every event. `duxx-grpc` serves only the
    memory store, so only `memory.<key>` events arrive here. Slow consumers skip events they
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
