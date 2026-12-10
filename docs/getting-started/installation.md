# Installation

Pick the route that matches how you'll use DuxxDB. The current release is **0.4.3** (18 November 2026).

| You want | Install |
|---|---|
| DuxxDB inside a Python program | `pip install duxxdb` |
| A server any language can reach | A release binary, the Debian package or the Docker image |
| A memory for Claude Desktop or another MCP client | The `duxx-mcp` binary from a release |
| DuxxDB inside a Rust program | A git dependency |
| DuxxDB inside a Node program | Build `bindings/node` from source |

## Python

```bash
pip install duxxdb
```

Prebuilt wheels include the compiled engine, so no Rust toolchain is needed. Add `redis` if you'll use `ServerClient` against a server:

```bash
pip install duxxdb redis
```

Check it:

```bash
python -c "import duxxdb; print(duxxdb.__version__)"
```

## Release binaries

Each [GitHub release](https://github.com/bankyresearch/duxxdb/releases) has archives with `duxx-server`, `duxx-grpc`, `duxx-mcp`, `duxx-snapshot` and `duxx-export`:

| Platform | Asset |
|---|---|
| Linux x86_64 | `duxxdb-v0.4.3-x86_64-linux.tar.gz` |
| Linux arm64 | `duxxdb-v0.4.3-aarch64-linux.tar.gz` |
| macOS Apple silicon | `duxxdb-v0.4.3-aarch64-macos.tar.gz` |
| Windows x86_64 | `duxxdb-v0.4.3-x86_64-windows.zip` |
| Debian / Ubuntu (server only) | `duxx-server_0.4.3-1_amd64.deb` |

There's no Intel macOS build; build from source there. Verify downloads against `duxxdb-v0.4.3-SHA256SUMS`:

```bash
sha256sum -c duxxdb-v0.4.3-SHA256SUMS --ignore-missing
```

On Linux and macOS, the install script picks the right archive and installs the binaries:

```bash
curl -fsSL https://raw.githubusercontent.com/bankyresearch/duxxdb/master/packaging/scripts/install.sh | sh
```

Set `DUXX_VERSION=v0.4.3` to pin a version, or `DUXX_INSTALL_DIR=$HOME/bin` to choose where it installs. Read the script before piping it to a shell if your policies require it.

The Debian package installs `duxx-server` with a systemd unit; see [Deployment](../operations/deployment.md).

## Docker

```bash
docker run -d --name duxxdb -p 6379:6379 ghcr.io/bankyresearch/duxxdb:v0.4.3
```

The image runs `duxx-server` with no persistence. For a volume, a token and metrics, see [Deployment](../operations/deployment.md#docker). Images are published for amd64 and arm64.

## Rust

The crates aren't on crates.io. Add them by git tag:

```toml
[dependencies]
duxx-memory = { git = "https://github.com/bankyresearch/duxxdb", tag = "v0.4.3" }
```

See [Rust](../surfaces/rust.md).

## From source

```bash
git clone https://github.com/bankyresearch/duxxdb
cd duxxdb
cargo build --release -p duxx-server -p duxx-grpc -p duxx-mcp -p duxx-coldtier
```

Building needs a recent stable Rust (the Dockerfile uses 1.85 or newer) and `protoc` for `duxx-grpc`. On Windows, use the MSVC toolchain, or the GNU toolchain with a full MinGW-w64 install. The binaries are in `target/release`.

!!! info "Which branch?"
    Releases 0.4.1 to 0.4.3 are cut from the `release/0.4.x` branch. `master` carries unreleased features (metadata, filters, batch insert, erasure commands) and lacks some 0.4.x fixes. Build from a tag unless you need something from `master`. See [Changelog](../project/changelog.md).

## Node.js

Build from `bindings/node`; see [Node.js / TypeScript](../surfaces/node.md).
