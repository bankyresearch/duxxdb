# Troubleshooting

Start with the server log. Run with `RUST_LOG=info` (the default) or
`RUST_LOG=debug` for more detail; see [Monitoring](monitoring.md#logging).
The messages below are quoted from the source and, where marked, were
reproduced with the v0.4.3 release binaries. Behaviour that changed in 0.5.0 is noted.

## Connecting

### redis-py: `'list' object has no attribute 'get'`

Reproduced with redis-py 8.2 against v0.4.3. redis-py 8 and later default
to RESP3 and send `HELLO 3` on connect. A 0.4.x server replies with RESP2,
and the client fails while reading the handshake. Upgrade the server to
0.5.1 or later, or ask for RESP2:

```python
import redis
r = redis.Redis(host="localhost", port=6379, password="<your-token>", protocol=2)
```

### redis-py: `TimeoutError: Timeout reading from ...`, or a command that never returns

Seen in CI with a default redis-py 8 client against 0.5.0, on
`ServerClient.cost.get_budget()` for a tenant with no budget. A 0.5.0
server answers `HELLO 3`, but it still sends a nil reply as the RESP2
`$-1`, which redis-py 8's RESP3 parser can't read. The client waits until
its socket timeout, or forever if none is set. Any command that can reply
nil is affected, for example getting a missing prompt, budget or run.
Fixed in 0.5.1, which sends nulls as RESP3 `_` after `HELLO 3`. Against a
0.5.0 server, connect with `protocol=2` as above.

### redis-py: `Authentication required.` on connect without a password

Reproduced with redis-py 8.2. When authentication is enabled, redis-py
sends `CLIENT SETINFO` during the handshake, which the server rejects
before `AUTH` (`NOAUTH`). Pass `password=` so the client authenticates
first. If you need an unauthenticated connection for `PING` only, pass
`lib_name=None, lib_version=None` to skip `CLIENT SETINFO`. Each rejected
attempt is also written to the audit log as a denied `CLIENT` command.

### `NOAUTH Authentication required.`

The server has a token or role keys configured and the client has not
sent `AUTH`. Only `AUTH`, `PING`, `QUIT` and `HELLO` work before `AUTH`.
Configure the client's password, or `redis-cli -a <token>`.

### `WRONGPASS invalid token`

The token does not match `DUXX_TOKEN` or any key in `DUXX_AUTH_KEYS`.
Check for stray whitespace or quotes in the env file. Tokens in
`DUXX_AUTH_KEYS` cannot contain `:` or `,`.

### `ERR Client sent AUTH, but no password is set`

The client sends a password but the server has no authentication
configured. Either remove the password from the client or set
`DUXX_TOKEN` on the server.

### `NOPERM role 'read' cannot execute REMEMBER`

The key used to authenticate has a role that does not allow the command.
Use a key with the `write` role, or `admin` for administrative commands.
See [Security](security.md#role-based-api-keys).

### `ERR rate limit exceeded (max N commands/sec)` and then a disconnect

The connection sent more than `DUXX_MAX_COMMANDS_PER_SEC` commands in one
second. The server sends the error and closes the connection. Raise the
limit, spread load over more connections, or batch work. The packaged
configurations set 1000.

### Connections refused or closed immediately

- **Wrong address.** The default `--addr` is `127.0.0.1:6379`, which is
  not reachable from other hosts or from outside a container. Use
  `--addr 0.0.0.0:6379` and firewall the port.
- **Connection cap.** Above `DUXX_MAX_CONNECTIONS`, new connections are
  dropped without a reply and the log shows
  `connection rejected: max connections reached`. Check
  `duxx_resp_errors_total{kind="conn_limit"}`.
- **TLS mismatch.** A plain client against a TLS server, or the reverse,
  fails during the handshake. With `DUXX_TLS_CLIENT_CA` set, clients also
  need a certificate.

### `bulk string too large`, `array too large`, `line too large`, `RESP nesting too deep`

A request exceeded a protocol limit. Defaults are 16 MiB per bulk
string, 4096 array items, 64 KiB per line and nesting depth 64. Raise the
matching `DUXX_MAX_*` setting if the request is legitimate. See
[Security](security.md#resource-limits).

## Starting the server

| Message | Cause and fix |
|---|---|
| `--token / DUXX_TOKEN must not be empty` | `DUXX_TOKEN` is set but empty. The packaged `duxx.env` ships with `DUXX_TOKEN=`; the `.deb` fills it in, a manual install does not. Set a value or remove the line. |
| `auth key entry must be principal:token:role[:tenant], got ...` | Malformed `DUXX_AUTH_KEYS` entry; check separators and that tokens contain no `:`. |
| `unknown role "..."; expected ...` | Unsupported role name in a key. |
| `TLS requires BOTH --tls-cert and --tls-key` | Only one of the two was set. |
| `--tls-client-ca / DUXX_TLS_CLIENT_CA requires TLS cert and key` | Mutual TLS needs server TLS too. |
| `storage spec must be 'kind:path' ...` / `unknown storage kind: ...` | `DUXX_STORAGE` must be `memory:_`, `redb:<file>` or `dir:<dir>`. |
| `single-file redb mode is not yet supported for --phase7-storage` | Use `--phase7-storage dir:<dir>` or `memory`. |
| `unknown embedder kind: ...` / `bad embedder spec: ...` | `DUXX_EMBEDDER` must be `hash:<dim>`, `openai:<model>` or `cohere:<model>`. |
| `OPENAI_API_KEY not set: the openai embedder needs it in the server's environment` (or the `COHERE_API_KEY` equivalent; before 0.5.1 just `OPENAI_API_KEY not set`) | Set the key in the environment of the server process. For a local server that ignores the key (with `OPENAI_BASE_URL` or `COHERE_BASE_URL`), set any value. |
| `DUXX_EMBEDDER_DIM must be a positive integer, got ...` | `DUXX_EMBEDDER_DIM` is zero or not a number. Set it to the model's vector size, or unset it. |
| `... must be a positive integer` / `... must be greater than zero` | A `DUXX_MAX_*` value is empty, zero or not a number. |
| `unknown arg: ...` | The flag does not exist in this build. Check `duxx-server --help`; some flags, such as `--auto-compact-ratio`, are new in 0.5.0 (see [Upgrading](upgrading.md#upgrading-from-04x-to-050)). |
| Address already in use | Another process holds the port. Pick another `--addr` or `--metrics-addr`. A taken metrics port logs `metrics endpoint stopped` and the RESP server keeps running. |
| Permission denied on the data directory | The service user cannot write the directory. `chown -R duxxdb:duxxdb /var/lib/duxxdb`; with the systemd sandbox, add extra paths to `ReadWritePaths=`. |

## Data and recall

### Slow start after a restart

The log line `opened memory store rows=... vectors_loaded=... vectors_added=... text_rebuilt=...`
tells you what happened. If `vectors_added` is large or `text_rebuilt=true`,
the indexes were rebuilt from rows because the previous shutdown did not
write them out. That happens after a crash, a hard kill (`SIGKILL`, or
an orchestrator grace period shorter than `--drain-secs`), or, on 0.5.0
and earlier, a `SIGTERM`: those versions saved the indexes only on
`SIGINT`/Ctrl+C (fixed in 0.5.1; see
[Deployment](deployment.md#shutdown-signal)). Rows keep their embeddings,
so a rebuild doesn't call the embedder. Changing `DUXX_VECTOR_INDEX` or `DUXX_TEXT_TOKENIZER`
also makes the next start fill the affected index from the rows.

### Results come back from other keys

In 0.4.x, `RECALL <key> <query> <k>` searches all memories in the store;
the key argument does not filter results. Reproduced with v0.4.3: after
`REMEMBER alice "blue-shoes"` and `REMEMBER bob "green hat"`,
`RECALL bob hat 2` returned both. Since 0.5.0 recall is scoped to the key,
so upgrade the server, or filter by key in your application.

### Recall stopped returning memories from other keys

Since 0.5.0, `RECALL` returns only memories stored under the key you pass.
Code that stored memories under several keys and recalled them together
needs to store them under one key, or use `recall_all_keys` in embedded
Rust. See [Upgrading](upgrading.md#upgrading-from-04x-to-050).

### Recall quality is poor

The default embedder `hash:32` is a deterministic test embedder with no
semantic understanding. Set `DUXX_EMBEDDER` to an OpenAI or Cohere model,
or pass embeddings computed by your application. See
[Hybrid recall](../concepts/hybrid-recall.md).

### `vector dim mismatch: expected N, got M`

The store was created with one embedding dimension and is now receiving
vectors of another, usually after changing `DUXX_EMBEDDER`. An existing
store keeps its dimension. Restore the previous embedder, or create a new
data directory and re-ingest.

### Deleted data still affects results, or the index keeps growing

Deletes leave tombstones in the indexes until compaction. Watch
`duxx_resp_memory_tombstone_ratio` and run `COMPACT`, or set
`--auto-compact-ratio 0.20` (or `DUXX_AUTO_COMPACT_RATIO`) to compact
automatically.

### Data gone after restart

The server ran without persistent storage. `DUXX_STORAGE` unset or
`memory:` keeps everything in RAM. Set it to a `dir:` path on a persistent
volume; since 0.5.0 that also persists traces, prompts, datasets, evals,
replay and cost under `<path>/phase7`. On a 0.4.x server, or with
`DUXX_PHASE7_STORAGE=memory`, those stay in memory unless
`DUXX_PHASE7_STORAGE` names a `dir:` path. In Docker, also
mount a volume at that path.

### Snapshot fails with `os error 33` on Windows

`duxx-snapshot create` was run while the server had the store open. Stop
the server first. See [Backup and restore](backup-restore.md).

### `snapshot output already exists and is not empty` / `restore target is not empty`

Use a new snapshot directory for each snapshot. For restores, pass
`--force` to move the existing target aside to `<target>.pre-restore-<ts>`.

### `exported 0 memories`

`duxx-export` was pointed at an empty or wrong directory. Check the path.
If the store uses an embedder other than `hash:32`, also pass `--dim` with
that embedder's dimension.

## Metrics look wrong

`duxx_resp_commands_total`, `duxx_resp_command_duration_seconds`,
`duxx_resp_remembers_total` and `duxx_resp_recalls_total` always read 0
on 0.5.0 and earlier, which never updated them; 0.5.1 counts every
command. Requests that don't reach a command are counted under fixed
`cmd` labels such as `(unknown)` and `(invalid)`, not under the name the
client sent. `duxx_resp_memory_count` refreshes only when a new
connection is accepted. See [Monitoring](monitoring.md#metrics).

## Building from source on Windows

The Windows release binaries are built for the `x86_64-pc-windows-msvc`
target. To build yourself, you need Rust 1.85 or newer (some dependencies use the
2024 edition) and `protoc` for the gRPC crate
(`winget install Google.Protobuf`).

Two toolchain routes work:

- **MSVC (default):** install Visual Studio Build Tools with the C++
  workload and a Windows SDK, then build from a "Developer" shell or use
  `scripts/build.bat`, which sources `vcvars64.bat`.
- **GNU, without admin rights:** `rustup toolchain install stable-x86_64-pc-windows-gnu`,
  `rustup default stable-x86_64-pc-windows-gnu`, install
  `winget install BrechtSanders.WinLibs.POSIX.MSVCRT`, then build through
  `scripts/build.sh` (Git Bash), which puts MinGW, cargo and protoc on
  `PATH`: `scripts/build.sh build --release`.

| Symptom | Cause | Fix |
|---|---|---|
| `link: extra operand` | Git Bash's `/usr/bin/link` shadows MSVC `link.exe` | Use a Developer PowerShell, or the GNU route |
| `LNK1181: cannot open input file 'kernel32.lib'` | Windows SDK missing or `vcvars64.bat` not loaded | Install the SDK, or use `scripts/build.bat` |
| `error calling dlltool 'dlltool.exe': program not found` or `dlltool: CreateProcess` | GNU toolchain without a full MinGW | Install WinLibs as above |
| `Could not find protoc` from `duxx-grpc` | `protoc` not on `PATH` | Install protobuf, or set `PROTOC` to the full path of `protoc.exe` |
| `cargo: command not found` after installing | `PATH` not reloaded | Open a new terminal |
| `scripts/build.sh`: `WinLibs MinGW not found at ...` | The script expects the winget install location | Install WinLibs with winget, or edit `MINGW_BIN` |
