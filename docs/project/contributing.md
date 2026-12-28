# Contributing

Contributions are welcome: bug reports, fixes, tests, documentation and
features. This page covers how to build, test and submit changes, and how
to work on these docs. The full guide is
[`CONTRIBUTING.md`](https://github.com/bankyresearch/duxxdb/blob/master/CONTRIBUTING.md)
in the repository, and participation is covered by the
[Code of Conduct](https://github.com/bankyresearch/duxxdb/blob/master/CODE_OF_CONDUCT.md).

All contributions to this repository are licensed under Apache-2.0. See
[Licensing](licensing.md).

## Prerequisites

| Platform | Install |
|---|---|
| Debian / Ubuntu | `build-essential pkg-config protobuf-compiler` |
| Fedora / RHEL | `gcc make pkgconf protobuf-compiler` |
| macOS | Xcode command-line tools (`xcode-select --install`), `brew install protobuf` |
| Windows (MSVC) | Visual Studio Build Tools with the C++ workload and a Windows SDK, plus `protoc` |
| Windows (GNU, no admin) | Git for Windows, WinLibs MinGW, `protoc`; build through `scripts/build.sh` |

Plus a current stable Rust from [rustup](https://rustup.rs/). The root
`Cargo.toml` declares `rust-version = "1.75"`, but some dependencies use the
2024 edition, which needs Rust 1.85 or newer; the Docker build uses the
latest stable. `protoc` is needed by the `duxx-grpc` build script.

Windows toolchain problems and their fixes are listed in
[Troubleshooting](../operations/troubleshooting.md#building-from-source-on-windows).

```bash
git clone https://github.com/bankyresearch/duxxdb.git
cd duxxdb
rustup component add clippy rustfmt
```

## Build and test

These are the commands CI runs on Linux, macOS and Windows:

```bash
cargo build --workspace --all-targets --exclude duxxdb-py --exclude duxxdb-analytics-py
cargo test  --workspace --exclude duxxdb-py --exclude duxxdb-analytics-py
```

The Python crates (`duxxdb-py` and `duxxdb-analytics-py`) are excluded
because they link against Python; CI builds and tests them separately.

On Windows with the GNU toolchain, use the wrapper, which sets up `PATH`:

```bash
scripts/build.sh test --workspace --exclude duxxdb-py --exclude duxxdb-analytics-py
```

With MSVC, `scripts\build.bat` loads the Visual Studio environment first.

Run one crate's tests, or one test:

```bash
cargo test -p duxx-server
cargo test -p duxx-memory
cargo test -p duxx-server -- auth_rejects_wrong_token --nocapture
```

Release binaries:

```bash
cargo build --release -p duxx-server -p duxx-grpc -p duxx-mcp -p duxx-coldtier
# target/release/duxx-server, duxx-grpc, duxx-mcp, duxx-export, duxx-snapshot
```

## Checks every pull request must pass

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --exclude duxxdb-py --exclude duxxdb-analytics-py
```

CI also runs `cargo audit` for known vulnerabilities in dependencies, and
the Python facade unit tests in `bindings/python`.

If you change `duxx-memory`, `duxx-index` or `duxx-query`, run
`cargo bench -p duxx-bench` before and after and include the numbers in
the pull request. Regressions of more than 5 percent need a justification.
See [Benchmarks](../benchmarks/index.md).

## Pull requests

1. Fork the repository and branch from `master`, for example
   `duxx-server/streaming-recall`.
2. Add or update tests with the change.
3. Keep pull requests small and focused.
4. Run the checks above.
5. Open the pull request using the template; its checklist is what
   reviewers use.

Commit messages follow Conventional Commits:
`<type>(<scope>): <summary>`, with types such as `feat`, `fix`, `perf`,
`refactor`, `docs`, `test` and `chore`.

### Adding a command

A command usually touches every surface:

1. Implement the logic in the core crate (usually `duxx-memory`) with unit
   tests.
2. Add the RESP command in `crates/duxx-server/src/lib.rs`, and classify
   it as read, write or admin in `crates/duxx-server/src/security.rs`.
   Unclassified commands require `admin`.
3. Add the RPC to `crates/duxx-grpc/proto/duxx.proto` and implement it.
4. Add the MCP tool in `crates/duxx-mcp/src/lib.rs`.
5. Document it in these docs (see below).

## Reporting bugs and security issues

Open a GitHub issue with the version (`duxx-server --help` prints it), your
platform, the configuration and the steps to reproduce. Report security
vulnerabilities privately; see
[Security](../operations/security.md#reporting-a-vulnerability).

## Working on these docs

The documentation site is built with MkDocs and the Material theme. Pages
live under `docs/`, and the navigation is defined in `mkdocs.yml` at the
repository root.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r docs/requirements.txt
mkdocs serve
```

`mkdocs serve` serves the site at `http://127.0.0.1:8000` and reloads on
changes. Before opening a pull request, check that the build has no
warnings:

```bash
mkdocs build --strict
```

Conventions for these pages:

- Use relative links between pages (`../operations/security.md`).
- Check every flag, environment variable and command against the source,
  and say when something is new in a release, or differs on `master`
  from the latest release.
- Use placeholders such as `<your-token>` for secrets.
- Give performance numbers only with their hardware, dataset and
  configuration.

The site is published on Read the Docs.
