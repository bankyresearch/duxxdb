# Traces

`TraceStore` (crate `duxx-trace`) records what an agent did, one
operation at a time. It stores **spans** (a single operation such as an
LLM call or a tool call), grouped into **traces** (one agent turn) and
optionally into **threads** (a multi-turn conversation).

```text
Thread "conv-42"            a conversation
├── Trace "turn-1"          one agent turn
│   └── Span "agent.run"      root span
│       ├── Span "llm.call"
│       └── Span "tool.web_search"
└── Trace "turn-2"
```

The span fields follow OpenTelemetry and OpenInference naming, so you can
copy attributes such as `llm.model_name` straight from an OTel exporter.
There is no OTLP ingest endpoint; you write spans through the APIs
below.

## Data model

| Field | Meaning |
|---|---|
| `trace_id` | The trace (turn) this span belongs to. You choose the ids. |
| `span_id` | Span id, unique across all traces. Recording an existing id again replaces that span but keeps it indexed under its original trace, so never reuse span ids. |
| `parent_span_id` | Parent span, or none for a root span. |
| `thread_id` | Optional conversation id. |
| `name` | Operation name, for example `llm.call`. |
| `kind` | `internal` (default), `server`, `client`, `producer` or `consumer`. |
| `start_unix_ns`, `end_unix_ns` | Nanosecond timestamps. No end means the span is still open. |
| `status` | `unset` (default, in flight), `ok` or `error`. Put the error text in `attributes["error.message"]`. |
| `attributes` | Free-form JSON object. |

A thread groups traces, not spans: if any span of a trace carries a
`thread_id`, the whole trace belongs to that thread, and a thread query
returns every span of every such trace.

## Queries

| Query | Returns |
|---|---|
| get trace | every span in one trace |
| subtree | a span and everything under it |
| thread | every span of every trace in a thread |
| search | spans matching a filter (server only) |

Search filters, all optional: `name_prefix`, `since` and `until`
(compared with `start_unix_ns`), `status`, `trace_id`, `kind`, and
`limit` (`0` = no limit). Search is a linear scan over all spans.

## Usage

=== "Python"

    ```python
    import time
    import duxxdb

    traces = duxxdb.TraceStore()      # in memory; see Persistence below
    now = time.time_ns()
    traces.record_span("turn-1", "s-root", "agent.run",
                       thread_id="conv-42", kind="server", start_unix_ns=now)
    traces.record_span("turn-1", "s-llm", "llm.call", parent_span_id="s-root",
                       kind="client", start_unix_ns=now + 1_000,
                       attributes={"llm.model_name": "gpt-4o-mini"})
    traces.close_span("s-llm", now + 900_000, "ok")
    traces.close_span("s-root", now + 1_000_000)     # status defaults to "ok"

    for s in traces.get_trace("turn-1"):
        print(s.name, s.parent_span_id, s.kind, s.status)
    print([s.name for s in traces.subtree("s-root")])
    print([s.name for s in traces.thread("conv-42")])
    ```

    `record_span(trace_id, span_id, name, parent_span_id=None,
    thread_id=None, kind="internal", start_unix_ns=0, end_unix_ns=None,
    status="unset", attributes=None)`. Note that `start_unix_ns`
    defaults to `0` here, so pass a real timestamp. The native class has
    no search method; use the server for that.

=== "Python (server)"

    ```python
    import time
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379")
    client.trace.record("turn-1", "s-root", "agent.run",
                        thread_id="conv-42", kind="server")
    client.trace.record("turn-1", "s-llm", "llm.call", parent_span_id="s-root",
                        kind="client", attributes={"llm.model_name": "gpt-4o-mini"})
    client.trace.close("s-llm", time.time_ns(), "ok")

    spans = client.trace.get("turn-1")
    errors = client.trace.search({"name_prefix": "llm.", "status": "error", "limit": 50})
    ```

    `ServerClient` wraps `redis-py`. Against a server before 0.5.1
    (0.4.x or 0.5.0) with redis-py 8 or later, add `?protocol=2` to the
    URL (or pass `redis_client=redis.Redis(..., protocol=2)`); 0.5.1 and
    later work with the default RESP3 connection. Here `start_unix_ns`
    defaults to the server's current time.

=== "RESP"

    ```text
    TRACE.RECORD turn-1 s-root - agent.run - - - - server conv-42
    TRACE.RECORD turn-1 s-llm s-root llm.call '{"llm.model_name":"gpt-4o-mini"}' - - - client
    TRACE.CLOSE s-llm <end_unix_ns> ok
    TRACE.GET turn-1
    TRACE.SUBTREE s-root
    TRACE.THREAD conv-42
    TRACE.SEARCH '{"name_prefix":"llm.","status":"ok","limit":10}'
    ```

    `TRACE.RECORD trace_id span_id parent_span_id name [attrs_json]
    [start_ns] [end_ns] [status] [kind] [thread_id]`. Use `-` for an
    absent value: `-` (or `null`) as the parent marks a root span, and
    omitted or unparsable `start_ns` means "now". `TRACE.CLOSE span_id
    end_ns [status]` defaults the status to `ok`. Both reply `OK`.
    The read commands reply with an array of span JSON objects.

=== "Rust"

    ```rust
    use duxx_trace::{Span, SpanKind, SpanStatus, TraceSearch, TraceStore};

    let store = TraceStore::new();
    let mut span = Span::open("llm.call", "turn-1".to_string());
    span.kind = SpanKind::Client;
    let id = span.span_id.clone();
    store.record_span(span)?;
    store.close_span(&id, end_ns, SpanStatus::Ok)?;

    let errors = store.search(&TraceSearch {
        status: Some(SpanStatus::Error),
        ..Default::default()
    });
    ```

    `Span::open` generates a span id and sets the start time.
    `TraceStore::search` does not apply `limit` itself; the server
    truncates the results.

## Persistence

By default traces are kept in memory. To persist them:

- Python: `duxxdb.TraceStore(storage="redb:./traces.redb")`.
- Server: `duxx-server --phase7-storage dir:./phase7` (one redb file per primitive) or
  `DUXX_PHASE7_STORAGE`. This one setting persists traces, prompts,
  datasets, evaluations, replays and the cost ledger.

See [Persistence](../concepts/persistence.md).

## Live span events

Every recorded or closed span publishes a change event on channel
`trace.<trace_id>`. On `duxx-server`, `PSUBSCRIBE trace.*` receives them;
in Rust, `TraceStore::subscribe()` returns a receiver for them. In 0.5.0
and earlier `duxx-server` did not forward trace events (fixed in 0.5.1).
See [Pub/sub](pubsub.md).

## See also

- [Replay](replay.md), which re-runs a recorded trace
- [Cost](cost.md), which can link entries to a `trace_id`
- Duxx AI [tracing guide](https://duxx-ai.readthedocs.io/en/latest/guides/tracing/)
- [RESP commands](../reference/resp-commands.md) and
  [Python API](../reference/python-api.md)
