# Architecture

DuxxDB is one engine with several ways in. The engine is a set of Rust crates; the servers and bindings are thin layers over it.

```mermaid
flowchart TB
  subgraph Access
    RESP["duxx-server<br/>RESP2 over TCP/TLS"]
    GRPC["duxx-grpc<br/>gRPC"]
    MCP["duxx-mcp<br/>MCP over stdio"]
    PY["Python binding<br/>(PyO3)"]
    NODE["Node binding<br/>(napi-rs)"]
  end
  subgraph Primitives
    MEM["Memory / Tool cache / Sessions<br/>duxx-memory"]
    P7["Traces · Prompts · Datasets · Eval · Replay · Cost<br/>duxx-trace … duxx-cost"]
    DOCS["Documents<br/>duxx-docs"]
    BUS["Change feed<br/>duxx-reactive"]
  end
  subgraph Engine
    Q["Hybrid query: RRF fusion<br/>duxx-query"]
    IDX["HNSW vectors + tantivy BM25<br/>duxx-index"]
    EMB["Embedders<br/>duxx-embed"]
    ST["Storage: memory or redb<br/>duxx-storage"]
  end
  RESP --> MEM & P7 & DOCS & BUS
  GRPC --> MEM & BUS
  MCP --> MEM
  PY --> MEM & P7
  NODE --> MEM
  MEM --> Q --> IDX
  P7 --> IDX
  MEM & P7 --> ST
  MEM & P7 --> EMB
```

## Layers

**Storage.** Rows live in a `Storage` implementation: in memory, or in a [redb](https://github.com/cberner/redb) file (an embedded, ACID key-value store). Rows are the source of truth; the indexes can always be rebuilt from them.

**Indexes.** Each store keeps two indexes over its rows: an HNSW graph for vector similarity (cosine distance; `hnsw_rs` by default, or the int8 [compact graph](hybrid-recall.md#vector-index) with `DUXX_VECTOR_INDEX=compact`) and a tantivy inverted index for BM25 keyword search. In a `dir:` store, both are saved to disk on a clean shutdown.

**Query.** `duxx-query` runs both searches and fuses them with Reciprocal Rank Fusion. See [Hybrid recall](hybrid-recall.md).

**Primitives.** Each agent primitive is its own crate with its own data model, built on the layers above: memory, tool cache and sessions in `duxx-memory`; traces, prompts, datasets, eval, replay and cost in their own crates (developed together as "Phase 7", hence `--phase7-storage`); documents in `duxx-docs`. Writes publish change events on an in-process bus.

**Access.** `duxx-server` exposes every primitive as RESP commands. `duxx-grpc` exposes memory and the change feed. `duxx-mcp` exposes memory, sessions and the tool cache as MCP tools. The Python and Node bindings call the crates directly inside your process.

## Process model

Each server is a single process with an async (tokio) runtime. All data for a process lives in that process: there's no clustering, replication or sharding in the open-source servers. Two processes don't share data unless they open the same directory, and a data directory should be opened by only one process at a time. Scale reads by running independent instances with their own data, and plan backups with [snapshots](persistence.md#snapshots).

Replication, multi-tenancy and a control plane are features of the managed service, not of this repository. See [Roadmap](../project/roadmap.md).
