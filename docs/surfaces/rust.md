# Rust

The Rust crates are the engine itself, so embedding them gives you every primitive with no server and no serialization. The crates aren't on crates.io; depend on them by git tag.

## Add the dependency

```toml
[dependencies]
duxx-memory = { git = "https://github.com/bankyresearch/duxxdb", tag = "v0.5.0" }
anyhow = "1"
```

Add other crates the same way as you need them, for example `duxx-prompts`, `duxx-trace` or `duxx-embed`. The workspace map is in [Rust crates](../reference/rust-crates.md).

!!! note "Windows builds"
    The workspace builds with the MSVC toolchain, or with the GNU toolchain plus a full MinGW-w64 install (`scripts/build.sh` expects WinLibs). The `rustup` GNU toolchain alone lacks `dlltool.exe` and fails to link.

## Store and recall memories

```rust
use duxx_memory::MemoryStore;

fn embed(text: &str) -> Vec<f32> {
    // Use a real embedding model in production; see the Embeddings page.
    let mut v = vec![0.0f32; 32];
    for tok in text.to_lowercase().split_whitespace() {
        let h = tok.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
        v[(h % 32) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.iter().map(|x| x / n).collect()
}

fn main() -> anyhow::Result<()> {
    let store = MemoryStore::new(32);
    store.remember("user_42", "Order #9910 arrived broken, I want a refund", embed("order arrived broken refund"))?;
    store.remember("user_42", "My favourite colour is blue", embed("favourite colour blue"))?;

    let query = "refund for broken order";
    for hit in store.recall("user_42", query, &embed(query), 3)? {
        println!("{:.4}  {}", hit.score, hit.memory.text);
    }
    Ok(())
}
```

The repository ships a fuller version of this as an example:

```bash
cargo run -p duxx-cli --example chatbot_memory
```

## Persistence

`MemoryStore::new` keeps everything in memory. For durable storage, open a directory:

```rust
let store = MemoryStore::open_at(32, 100_000, "./data/memory")?;
```

Rows, the BM25 index and the HNSW graph are all kept in the directory, so a clean restart doesn't rebuild the indexes. See [Persistence and snapshots](../concepts/persistence.md).

## Real embeddings

`duxx-embed` provides the same embedders the servers use. OpenAI and Cohere need the `http` feature and an API key in the environment:

```toml
duxx-embed = { git = "https://github.com/bankyresearch/duxxdb", tag = "v0.5.0", features = ["http"] }
```

See [Embeddings](../concepts/embeddings.md) for the provider list and dimensions.

## Other primitives

Each primitive is its own crate with the same embedded style. For their concepts and the operations they support, see [Agent primitives](../primitives/index.md). For signatures, run `cargo doc --workspace --no-deps --open`.
