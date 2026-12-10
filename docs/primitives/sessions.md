# Sessions

`SessionStore` (crate `duxx-memory`, module `session`) is a small
key/value store for per-conversation working state: the current turn
buffer, in-flight tool calls, scratch flags. Values expire on their own
when a conversation goes quiet.

Use sessions for state that only matters while a conversation is
active. For facts that should be found again later by meaning, use
[Memory](memory.md).

## Data model

| Field | Meaning |
|---|---|
| session id | Any string, for example a conversation id. |
| value | Opaque bytes. Store JSON, MessagePack, or anything else. |
| TTL | Sliding expiry. The default is 1800 seconds (30 minutes). |

The TTL is *sliding*: every successful `get` resets the clock, so an
active session never expires. A `put` replaces the value and also
resets the clock. A read of an expired entry returns nothing and removes
the entry. `purge_expired()` removes all expired entries at once and
returns how many it removed.

Sessions are held in memory only. They are not written to disk and are
lost when the process stops.

## Usage

=== "Python"

    ```python
    import json
    import duxxdb

    sessions = duxxdb.SessionStore(ttl_secs=900)   # default 1800 (30 minutes)
    sessions.put("conv-42", json.dumps({"step": 2, "cart": ["sku-1"]}).encode())

    raw = sessions.get("conv-42")     # bytes, or None if missing or expired
    state = json.loads(raw) if raw is not None else {}

    sessions.delete("conv-42")        # True if it existed
    print(len(sessions), sessions.purge_expired())
    ```

=== "RESP"

    ```text
    127.0.0.1:6379> SET conv-42 "{\"step\":2}"
    OK
    127.0.0.1:6379> GET conv-42
    "{\"step\":2}"
    127.0.0.1:6379> DEL conv-42
    (integer) 1
    127.0.0.1:6379> GET conv-42
    (nil)
    ```

    In `duxx-server`, `SET`, `GET` and `DEL` operate on the session
    store, with the default 30-minute sliding TTL. They take exactly one
    key (and one value for `SET`); Redis options such as `EX` or `NX`
    and multi-key `DEL` are not supported. The `sessions` field of
    `INFO` reports how many entries the store holds.

    From Python, use any Redis client (against a server before 0.5.1
    with redis-py 8 or later, add `protocol=2`; on 0.5.0 a `GET` of a
    missing key otherwise hangs):

    ```python
    import redis

    r = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
    r.set("conv-42", '{"step":2}')
    print(r.get("conv-42"))
    ```

=== "Node"

    ```js
    const { SessionStore } = require('duxxdb');

    const sessions = new SessionStore(900);      // ttlSecs defaults to 1800
    sessions.put('conv-42', Buffer.from(JSON.stringify({ step: 2 })));
    const buf = sessions.get('conv-42');         // Buffer, or null
    sessions.delete('conv-42');
    console.log(sessions.len, sessions.purgeExpired());
    ```

=== "MCP"

    ```json
    {"name": "session_set", "arguments": {"session_id": "conv-42", "value": "{\"step\":2}"}}
    {"name": "session_get", "arguments": {"session_id": "conv-42"}}
    ```

    `session_set` returns `{"ok":true}`. `session_get` returns
    `{"value":"{\"step\":2}"}`, or `{"value":null}` when the session is
    missing or expired. MCP has no delete tool; entries expire after 30
    minutes without a read.

=== "Rust"

    ```rust
    use duxx_memory::SessionStore;
    use std::time::Duration;

    let sessions = SessionStore::with_ttl(Duration::from_secs(900)); // SessionStore::new() = 30 min
    sessions.put("conv-42", b"{\"step\":2}".to_vec());
    sessions.put_with_ttl("conv-43", b"{}".to_vec(), Duration::from_secs(60));
    let value: Option<Vec<u8>> = sessions.get("conv-42");
    ```

    Only the Rust API offers a per-entry TTL (`put_with_ttl`).

## Expiry in the servers

`duxx-server` and `duxx-mcp` never call `purge_expired`. An expired
entry is dropped when someone reads it; until then it still counts in
`INFO` and still uses memory. If you create many short sessions that
are never read again, delete them explicitly with `DEL`.

## See also

- [Memory](memory.md) and [Tool cache](tool-cache.md)
- [RESP surface](../surfaces/resp.md) and [RESP commands](../reference/resp-commands.md)
- [MCP tools](../reference/mcp-tools.md)
