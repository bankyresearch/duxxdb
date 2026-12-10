# RESP (Redis protocol)

`duxx-server` speaks RESP2, the Redis wire protocol. Any Redis client or `redis-cli` can connect, and DuxxDB's own commands (`REMEMBER`, `RECALL`, `PROMPT.*`, `COST.*` and so on) are sent as ordinary commands. It's the only network surface that reaches every primitive. Every command is listed in [RESP commands](../reference/resp-commands.md).

!!! note "Redis-compatible protocol, not a Redis replacement"
    DuxxDB implements the Redis wire format and a few Redis commands (`PING`, `HELLO`, `AUTH`, `SET`, `GET`, `DEL`, `PSUBSCRIBE`, `INFO`). It doesn't implement Redis data structures such as lists, hashes or sorted sets.

## Run the server

```bash
duxx-server --addr 127.0.0.1:6379 \
  --embedder hash:32 \
  --storage dir:./data/duxx \
  --phase7-storage dir:./data/phase7
```

- `--storage` makes memories durable. Without it, they're in memory only.
- `--phase7-storage` makes traces, prompts, datasets, evals, replay and cost durable.
- `--embedder` chooses how the server embeds text. `hash:32` needs nothing but has no semantic understanding; use `openai:` or `cohere:` for real recall quality. See [Embeddings](../concepts/embeddings.md).

Get the binary from the [GitHub releases](https://github.com/bankyresearch/duxxdb/releases) or run it in Docker; see [Installation](../getting-started/installation.md). For production flags (auth, TLS, limits, metrics), see [Server configuration](../reference/server-config.md) and [Deployment](../operations/deployment.md).

## Try it with redis-cli

```text
$ redis-cli -p 6379
127.0.0.1:6379> REMEMBER alice "Prefers email over phone"
(integer) 1
127.0.0.1:6379> RECALL alice "contact preference" 3
1) 1) (integer) 1
   2) "0.016393"
   3) "Prefers email over phone"
127.0.0.1:6379> SET session:conv-1 "{\"step\":2}"
OK
```

`RECALL` returns `[id, score, text]` rows, best first, from the memories stored under the given key. Changed in 0.5.0: in 0.4.x the key didn't restrict recall, and every memory was searched. The key isn't an access boundary, so run separate servers for tenants that must not see each other's data. See [Memory](../primitives/memory.md#keys-and-isolation).

## Client libraries

Use your language's Redis client and send DuxxDB commands through its generic command method. The server answers `HELLO 3` with a RESP3 map and, from 0.5.1, sends nil replies on that connection as RESP3 nulls, so clients that negotiate RESP3 by default work without extra settings; every other reply uses RESP2 types, which RESP3 clients accept. Pub/sub messages are still sent as RESP2 arrays, not RESP3 push frames. Older servers need RESP2 clients: a 0.4.x server only speaks RESP2, so a client that sends `HELLO 3` gets a RESP2 reply and fails; a 0.5.0 server answers `HELLO 3` but still sends nil as the RESP2 `$-1`, which redis-py 8 can't read, so commands that return nil hang or time out.

| Language | Client | Send a command | Notes |
|---|---|---|---|
| Python | redis-py | `r.execute_command("RECALL", "alice", "query", 5)` | Against a server before 0.5.1, create with `protocol=2` (or `?protocol=2` in the URL). redis-py 8 defaults to RESP3 and otherwise fails with `'list' object has no attribute 'get'` on 0.4.x, or hangs on nil replies on 0.5.0. `protocol=2` also works with 0.5.1. |
| Python | `duxxdb.ServerClient` | `client.prompts.get("support")` | Typed wrapper over redis-py; same `protocol=2` rule for servers before 0.5.1. See [Python](python.md#serverclient). |
| Node.js | node-redis | `await client.sendCommand(["RECALL", "alice", "query", "5"])` | |
| Node.js | ioredis | `await redis.call("RECALL", "alice", "query", 5)` | |
| Go | go-redis | `rdb.Do(ctx, "RECALL", "alice", "query", 5)` | Against a 0.4.x server, set `Protocol: 2` in `redis.Options` if your version defaults to RESP3. |
| Any | redis-cli | `RECALL alice "query" 5` | |

```python
import redis

r = redis.Redis(host="localhost", port=6379, decode_responses=True)
r.execute_command("REMEMBER", "alice", "Prefers email over phone")
for mem_id, score, text in r.execute_command("RECALL", "alice", "contact preference", 3):
    print(mem_id, score, text)
```

## Authentication

Start the server with `--token` (one shared token) or `--auth-key principal:token:role` (several principals with roles). Clients then send `AUTH <token>` first, which redis-py does when you pass `password=`. Before `AUTH`, only `PING`, `HELLO`, `AUTH` and `QUIT` are allowed. Roles and the commands each allows are described in [Security](../operations/security.md).

```python
r = redis.Redis(host="localhost", port=6379, password=TOKEN)
```

A wrong token fails with `AuthenticationError: invalid token`. A command sent before `AUTH` fails with `Authentication required.`.

## TLS

Pass `--tls-cert` and `--tls-key` to serve TLS, and connect with `rediss://` or `redis-cli --tls`. Plain and TLS connections aren't served on the same port.

## Change feed

`PSUBSCRIBE memory.*` streams a JSON event for each memory insert and delete. Prompts, datasets, evals, traces, replay and cost publish on their own channels (`prompt.*`, `cost.alerts.*` and so on); before 0.5.1 only memory events were delivered. See [Pub/sub](../primitives/pubsub.md).
