# Security

This page describes the security controls in the open-source
`duxx-server`, `duxx-grpc` and `duxx-mcp` binaries and how to configure
them. Every flag and environment variable below was checked against the
argument parsers in `crates/duxx-server/src/main.rs` and
`crates/duxx-grpc/src/main.rs`. For the complete option list see
[Server configuration](../reference/server-config.md).

!!! warning "Defaults are for local development"
    Out of the box `duxx-server` has no authentication, no TLS, no
    connection cap and no rate limit, and listens on `127.0.0.1:6379`.
    Before binding to any other address, turn on authentication and, if
    traffic leaves the host, TLS.

## Summary of controls

| Control | `duxx-server` (RESP) | `duxx-grpc` | `duxx-mcp` |
|---|---|---|---|
| Shared token | `--token` / `DUXX_TOKEN` | `--token` / `DUXX_TOKEN` (Bearer) | not applicable (stdio) |
| Role-based API keys | `--auth-key` / `DUXX_AUTH_KEYS` | no | no |
| Audit log | `--audit-log` / `DUXX_AUDIT_LOG` | no | no |
| TLS | `--tls-cert`, `--tls-key` | `--tls-cert`, `--tls-key` | no |
| Mutual TLS | `--tls-client-ca` | `--tls-client-ca` | no |
| RESP protocol limits | `--max-*` / `DUXX_MAX_*` | no | no |
| Connection cap | `--max-connections` | no | no |
| Per-connection rate cap | `--max-commands-per-sec` | no | no |

## Token authentication

Set one shared token:

```bash
export DUXX_TOKEN="$(openssl rand -hex 32)"
duxx-server --addr 0.0.0.0:6379 --storage dir:/var/lib/duxxdb
```

Clients then send `AUTH <token>` (or `AUTH <user> <token>`; the user name
is ignored) before other commands:

```bash
redis-cli -a "$DUXX_TOKEN" PING
```

```python
import redis
r = redis.Redis(host="db.internal", port=6379, password="<your-token>", protocol=2)
```

Behaviour once authentication is on:

- Before `AUTH`, only `AUTH`, `PING`, `QUIT` and `HELLO` are allowed.
  Anything else returns `NOAUTH Authentication required.`
- A wrong token returns `WRONGPASS invalid token`.
- Tokens are compared in constant time.
- The single token authenticates as principal `admin` with role `admin`.
- An empty `DUXX_TOKEN` is a startup error
  (`--token / DUXX_TOKEN must not be empty`). A token shorter than 16
  characters starts but logs a warning.
- `AUTH` sent to a server without authentication returns
  `ERR Client sent AUTH, but no password is set`.

Prefer the environment variable over `--token` on the command line, which
is visible in process listings.

## Role-based API keys

Give each application its own key and the least privilege it needs:

```bash
export DUXX_AUTH_KEYS="ingest:<token-1>:write,dashboard:<token-2>:read,ops:<token-3>:admin"
duxx-server --addr 0.0.0.0:6379 --storage dir:/var/lib/duxxdb
```

Each entry is `principal:token:role[:tenant]`. Separate entries with
commas in `DUXX_AUTH_KEYS`, or repeat `--auth-key` on the command line
(the flag takes precedence; the variable is read only when no
`--auth-key` is given). Tokens cannot contain `:` or `,`. If `DUXX_TOKEN`
is also set, it is added as an extra `admin` key.

| Role | Allowed |
|---|---|
| `read` | Connection commands and read commands: `GET`, `RECALL`, `TRACE.GET`, `PROMPT.GET`, `PROMPT.SEARCH`, `DATASET.GET`, `EVAL.GET`, `REPLAY.GET_SESSION`, `COST.QUERY` and the other read-only `*.GET`, `*.LIST`, `*.SEARCH` commands |
| `write` | Everything `read` can do, plus writes: `SET`, `DEL`, `REMEMBER`, `COMPACT`, `TRACE.RECORD`, `PROMPT.PUT`, `DATASET.ADD`, `EVAL.SCORE`, `REPLAY.RECORD`, `COST.RECORD` and similar |
| `admin` | Every command, including any command not classified as read or write |

A principal that is not allowed to run a command gets
`NOPERM role '<role>' cannot execute <COMMAND>`, and the denial is
written to the audit log.

Additional role names are accepted and mapped onto these levels:

| Name | Effective permissions |
|---|---|
| `owner`, `root` | `admin` |
| `developer`, `dev`, `service`, `service-account`, `rw`, `readwrite` | `write` |
| `observer`, `viewer`, `ro`, `readonly` | `read` |
| `evaluator` | Reads, plus running evals and writing datasets only. Cannot write or delete memories, or edit prompts. |

An unknown role name is a startup error.

!!! warning "The tenant field is a label only"
    The optional `tenant` part of a key is recorded in audit events. It does
    **not** isolate data in this repository. Since 0.5.0, `RECALL` returns
    only memories stored under the key it's given, but the key is chosen by
    the client, so any principal with `read` access can recall any key and
    therefore every memory in the store. (In 0.4.x, `RECALL` ignored the key
    altogether.) Run separate `duxx-server` instances (separate
    data directories) for data that must stay apart. Tenant isolation is a
    feature of the managed DuxxDB Cloud service, not of this engine.

## Audit log

```bash
duxx-server --audit-log /var/log/duxxdb/audit.jsonl ...
# or
DUXX_AUDIT_LOG=/var/log/duxxdb/audit.jsonl
```

The server appends one JSON object per line for every `AUTH` attempt,
every write or admin command, every denied command (`NOAUTH` or `NOPERM`)
and every rate-limit disconnect (`command: "RATE_LIMIT"`). Successful
reads are not logged. Each record has `ts_unix_ns`, `surface`,
`principal`, `tenant`, `role`, `command`, `outcome` (`ok`, `error` or
`denied`) and `detail`. Command arguments, values and tokens are not
written. See [Monitoring](monitoring.md#audit-log) for an example and
rotation advice.

The audit log covers the RESP server only. `duxx-grpc` and `duxx-mcp` do
not write one.

## TLS and mutual TLS

`duxx-server` and `duxx-grpc` can terminate TLS themselves, using PEM
files:

```bash
duxx-server --addr 0.0.0.0:6379 \
  --tls-cert /etc/duxxdb/tls/server.crt \
  --tls-key  /etc/duxxdb/tls/server.key
```

| Flag | Variable | Meaning |
|---|---|---|
| `--tls-cert PATH` | `DUXX_TLS_CERT` | PEM certificate chain |
| `--tls-key PATH` | `DUXX_TLS_KEY` | PEM private key; must be given with the certificate |
| `--tls-client-ca PATH` | `DUXX_TLS_CLIENT_CA` | PEM CA bundle; when set, clients must present a certificate signed by it (mutual TLS) |

Startup fails with `TLS requires BOTH --tls-cert and --tls-key` if only one
is given, and with
`--tls-client-ca / DUXX_TLS_CLIENT_CA requires TLS cert and key` if the CA
is set without them. The log shows `TLS termination ENABLED` or
`mTLS termination ENABLED`.

Clients connect with TLS enabled:

```bash
redis-cli --tls --cacert ca.crt -h db.example.internal -p 6379 -a "<your-token>" PING
# with mutual TLS add: --cert client.crt --key client.key
```

```python
r = redis.Redis(host="db.example.internal", port=6379, password="<your-token>",
                ssl=True, ssl_ca_certs="ca.crt", protocol=2)
```

Mutual TLS authenticates the connection, not the principal: clients still
need `AUTH` when a token or role keys are configured. Use both.

The metrics listener (`/metrics`, `/health`) is always plain HTTP. Keep it
on a private interface.

## gRPC authentication

`duxx-grpc` supports a single shared token. Clients send it as gRPC
metadata `authorization: Bearer <token>`; requests without it are rejected
with `UNAUTHENTICATED`. The `grpc.health.v1.Health` service is always
reachable without a token. An empty token is a startup error; without a
token, the server logs `running without authentication`.

```bash
DUXX_TOKEN="<your-token>" duxx-grpc --addr 0.0.0.0:50051 --storage dir:/var/lib/duxxdb-grpc
```

Role keys, the audit log, resource limits and rate caps are not available
on `duxx-grpc`. If you need them, expose the RESP server instead.

## MCP

`duxx-mcp` talks to its parent process over stdin and stdout and opens no
network port, so it has no authentication of its own. Its security is the
security of the agent host that launches it. It only reads
`DUXX_EMBEDDER` (and the embedder API keys).

## Resource limits

These settings protect the RESP server from oversized or abusive input.
Every limit must be a positive integer; zero or an unparsable value is a
startup error.

| Flag | Variable | Built-in default | Effect |
|---|---|---|---|
| `--max-bulk-bytes N` | `DUXX_MAX_BULK_BYTES` | 16777216 (16 MiB) | Largest bulk string (`bulk string too large`) |
| `--max-array-items N` | `DUXX_MAX_ARRAY_ITEMS` | 4096 | Most items in one array (`array too large`) |
| `--max-line-bytes N` | `DUXX_MAX_LINE_BYTES` | 65536 (64 KiB) | Longest line before CRLF (`line too large`) |
| `--max-input-buffer-bytes N` | `DUXX_MAX_INPUT_BUFFER_BYTES` | 33554432 (32 MiB) | Most unprocessed bytes buffered per connection |
| `--max-nesting-depth N` | `DUXX_MAX_NESTING_DEPTH` | 64 | Deepest nested array (`RESP nesting too deep`) |
| `--max-connections N` | `DUXX_MAX_CONNECTIONS` | unlimited | New connections above the cap are closed immediately and counted in `duxx_resp_errors_total{kind="conn_limit"}` |
| `--max-commands-per-sec N` | `DUXX_MAX_COMMANDS_PER_SEC` | unlimited | Per connection; exceeding it returns `ERR rate limit exceeded (max N commands/sec)` and closes the connection |
| `--max-memories N` | `DUXX_MAX_MEMORIES` | unlimited | Caps stored memories; on overflow the memory with the lowest decayed importance is evicted |

The packaged Compose, Kubernetes and systemd configurations set
`DUXX_MAX_CONNECTIONS=10000` and `DUXX_MAX_COMMANDS_PER_SEC=1000` (the
systemd file has them commented out). The rate cap is per connection, so
a client with a pool of N connections can send up to N times the cap.

`--max-memories` is a capacity control, not a security boundary: with it
set, a client with `write` access can push older memories out by writing
new ones.

## Secrets handling

- Generate tokens with `openssl rand -hex 32`.
- Keep `DUXX_TOKEN`, `DUXX_AUTH_KEYS`, `OPENAI_API_KEY` and
  `COHERE_API_KEY` in a secret store or a file readable only by the
  service user (the `.deb` sets `/etc/duxxdb/duxx.env` to mode 0640).
- Do not pass tokens with `--token` or `--auth-key` in shared
  environments, where command lines are visible to other users.
- Rotate a token by changing the setting and restarting the server.
  There is no online key reload.

## Network exposure

- Do not expose RESP, gRPC, metrics or health endpoints to the public
  internet without authentication and TLS.
- Bind metrics to `127.0.0.1` or a cluster-internal address.
- In Kubernetes, use a `NetworkPolicy` so only your application pods can
  reach port 6379.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub
private vulnerability reporting, or open a private security advisory on
[bankyresearch/duxxdb](https://github.com/bankyresearch/duxxdb/security).
Include the affected version, commit or image tag, a short impact
summary, reproduction steps or a minimal proof of concept, and whether
the issue is already public.

The maintainers aim to acknowledge reports within 3 business days.
Coordinated disclosure is expected: public details wait until a fixed
release or mitigation guidance is available. Security fixes target the
latest released minor version, so pin a release tag and upgrade promptly
when a security release is published. The full policy is in
[`SECURITY.md`](https://github.com/bankyresearch/duxxdb/blob/master/SECURITY.md).
