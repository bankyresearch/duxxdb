# Node.js / TypeScript

The Node binding (`bindings/node`) embeds DuxxDB's memory, tool cache and session store in a Node process through napi-rs. It's smaller than the Python package: it has no registries, no persistence and no server client. For every method, see the [Node.js API reference](../reference/node-api.md).

!!! warning "Build from source"
    The binding isn't on npm. You build it from the repository.

## Build

You need Node.js 14 or newer and a Rust toolchain.

```bash
git clone https://github.com/bankyresearch/duxxdb
cd duxxdb/bindings/node
npm install        # installs @napi-rs/cli
npm run build      # produces index.js, index.d.ts and a platform .node file
npm test           # runs the smoke test
```

Then `npm link` in `bindings/node`, and `npm link duxxdb` in your project.

| Platform | Status |
|---|---|
| Linux x86_64 | Builds as is. |
| macOS x86_64 and arm64 | Builds as is. |
| Windows, MSVC toolchain | Builds once the Windows SDK is installed. |
| Windows, GNU toolchain | Doesn't link: napi-build needs `libnode.dll.a`, which the rustup MinGW toolchain doesn't ship. Use `rustup default stable-x86_64-pc-windows-msvc`. |

## Use it

```ts
import { MemoryStore, SessionStore, version } from "duxxdb";

console.log(`duxxdb ${version()}`);

const store = new MemoryStore(1536);           // must match your embedding model
const id = store.remember("alice", "Prefers email over phone", await embed("Prefers email over phone"));
const hits = store.recall("alice", "contact preference", await embed("contact preference"), 5);
for (const h of hits) console.log(h.score.toFixed(4), h.text);

const sessions = new SessionStore(1800);
sessions.put("conv-1", Buffer.from(JSON.stringify({ step: 2 })));
```

`embed` stands for your embedding call. The store throws if a vector's length differs from the dimension you constructed it with. A self-contained version with a toy embedder is in [the API reference](../reference/node-api.md#example).

## Needs more than memory?

For prompts, datasets, evals, replay, cost, traces, documents or durable storage from Node, run [`duxx-server`](resp.md) and use any Redis client (`node-redis`, `ioredis`) to send DuxxDB commands, for example:

```ts
import { createClient } from "redis";
const client = createClient({ url: "redis://localhost:6379" });
await client.connect();
await client.sendCommand(["REMEMBER", "alice", "Prefers email over phone"]);
const rows = await client.sendCommand(["RECALL", "alice", "contact preference", "5"]);
```
