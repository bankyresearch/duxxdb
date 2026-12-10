# Licensing

## This repository: Apache-2.0

Everything in the [duxxdb repository](https://github.com/bankyresearch/duxxdb)
is licensed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
That covers every crate (`duxx-core`, `duxx-storage`, `duxx-index`,
`duxx-query`, `duxx-memory`, `duxx-server`, `duxx-grpc`, `duxx-mcp`,
`duxx-coldtier` and the rest), the Python and Node bindings, the
integrations and the release binaries.

Apache-2.0 is a permissive license. You may:

- use DuxxDB for any purpose, including commercial products and running
  it as a hosted service,
- modify it and distribute modified versions,
- include it in proprietary software.

When you redistribute DuxxDB, in source or binary form, you must:

- include a copy of the `LICENSE` file,
- keep the attribution notices in the `NOTICE` file, in a place where
  notices for your distribution normally appear,
- mark files you modified as changed.

The license includes an express patent grant from contributors. It does
not grant rights to use the DuxxDB name or marks beyond describing where
your software comes from (Apache-2.0 section 6).

This summary is not legal advice; the
[`LICENSE`](https://github.com/bankyresearch/duxxdb/blob/master/LICENSE)
file is the authoritative text.

## The NOTICE file

The repository's
[`NOTICE`](https://github.com/bankyresearch/duxxdb/blob/master/NOTICE)
file carries the copyright and attribution notice (Bankatesh Choudhary /
iChancellor's AI) and lists the main third-party components (redb, tantivy,
hnsw_rs, Apache Arrow and Parquet, Tokio and Tonic, Rustls, PyO3, napi-rs).
Apache-2.0 section 4(d) requires redistributions to keep it. Use of the
DuxxDB, Duxx Stack and related names is covered separately by
[`TRADEMARK.md`](https://github.com/bankyresearch/duxxdb/blob/master/TRADEMARK.md).

Each dependency is licensed under its own terms. To list them for a
build, run `cargo tree` or a license tool such as `cargo deny` or
`cargo about`.

## Open core: the engine and DuxxDB Cloud

DuxxDB follows an open-core model, described in
[`LICENSING.md`](https://github.com/bankyresearch/duxxdb/blob/master/LICENSING.md):

| | This repository | DuxxDB Cloud |
|---|---|---|
| What it is | The single-node engine: hybrid retrieval, agent primitives (memory, tool cache, sessions), the Phase 7 registries, RESP, gRPC and MCP servers, auth and role keys, TLS, metrics, snapshots, Parquet export | A managed service and enterprise layer built on the Apache crates: multi-tenancy, control plane, replication and high availability, a web console |
| License | Apache-2.0 | Source-available, BUSL-1.1, in a separate repository |
| Where | `github.com/bankyresearch/duxxdb` | Not in this repository |

Nothing in this documentation depends on DuxxDB Cloud. Features that
belong to the managed product are described here only to make clear that
this engine does not provide them. For a commercial license or the hosted
service, contact the maintainers.

The 0.2.3 and v0.3.0 releases briefly contained parts of the managed layer
in this repository. They were moved out in v0.4.0. See the [Changelog](changelog.md).

## Contributions

Contributions to this repository are accepted under Apache-2.0: by
submitting a pull request you agree that your contribution is licensed
under the same terms. See [Contributing](contributing.md).
