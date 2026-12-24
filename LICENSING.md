# DuxxDB Licensing & Commercial Model

**Copyright © 2026 Bankatesh Choudhary / iChancellor's AI**

DuxxDB uses an **open-core** licensing model designed to give developers and startups zero-friction open-source adoption at the engine layer while providing clear, legally enforceable enterprise governance and commercial licensing at the managed-services layer.

## 1. Open-Source Engine Core (Apache License 2.0)

Every crate, binding, and integration in this repository (`bankyresearch/duxxdb`) is open source under the **[Apache License, Version 2.0](LICENSE)**:

```text
duxx-core   duxx-storage  duxx-index   duxx-query    duxx-memory   duxx-reactive
duxx-embed  duxx-trace    duxx-prompts duxx-datasets duxx-eval     duxx-replay
duxx-cost   duxx-docs     duxx-token   duxx-coldtier duxx-grpc     duxx-mcp
duxx-server duxx-cli      duxx-bench   duxx-analytics bindings/*  integrations/*
```

`duxx-server` is the complete Apache-2.0 single-node agent database: hybrid vector + BM25 + structured retrieval, agent-native primitives (`MEMORY`, `TOOL_CACHE`, `SESSION`, `TRACE`, `PROMPTS`, `DATASETS`, `EVAL`, `REPLAY`, `COST`), RESP/gRPC/MCP/Python/Node surfaces, token auth, RBAC, TLS/mTLS, Prometheus metrics, and Parquet export.

### Mandatory Attribution & Credit (Apache 2.0 §4(d))

Commercial and non-commercial adopters may embed, self-host, and build on DuxxDB under Apache 2.0, **subject to preserving the [`NOTICE`](NOTICE) file and copyright/attribution credits** required under Section 4(d) of the Apache License, Version 2.0:

> *Powered by DuxxDB (The Duxx Stack) — Bankatesh Choudhary / iChancellor's AI*

Use of the **DuxxDB**, **Duxx Stack**, **DxVerb**, **Gaelxe**, and **iChancellor's AI** names and marks is governed separately by [`TRADEMARK.md`](TRADEMARK.md).

## 2. Commercial & Enterprise Layer (BUSL-1.1 / Commercial License)

The **managed-services and enterprise control plane**—**DuxxDB Cloud** (`bankyresearch/duxxdb-cloud`)—is licensed separately under the **Business Source License 1.1 (`BUSL-1.1`)** (source-available; converts to Apache 2.0 four years after each version's publication). It builds on these Apache-2.0 crates and provides:

* Physical per-workspace multi-tenant isolation (`duxx-tenant`)
* Durable PostgreSQL control plane, OIDC SSO, SCIM 2.0, and usage-based billing (`duxx-control`)
* Raft consensus replication, quorum commit, and automatic failover (`duxx-cluster`)
* Customer-managed encryption keys (AES-256-GCM CMK) & SHA-256 hash-chained audit logs
* **Duxx Kavach** enterprise AI guardrails, PII detection, and compliance reporting
* Pull-based zero-inbound **BYOC** and verifiable **Sovereign air-gapped** deployments
* Governed ranking catalog quality gates & Cloud Console / Studio UI

A **paid Commercial Business License** from **Bankatesh Choudhary / iChancellor's AI** is required for:

1. Offering **DuxxDB Cloud** (or any derivative thereof) to third parties as a hosted, managed, cloud, or "as-a-service" offering.
2. Commercial OEM redistribution of enterprise control-plane components.
3. Enterprise production SLAs, dedicated support, compliance attestations, custom integrations, and commercial trademark permissions.

The managed B2B agent platform built on the Duxx Stack is also available commercially through **DxVerb**, and live India-first agentic search is operated at **Gaelxe** (`https://gaelxe.com`).

## 3. Commercial Inquiries & Contributing

* **Commercial / Enterprise Licensing:** `research@ichancellors.com` (Bankatesh Choudhary / iChancellor's AI)
* **Contributing:** All contributions submitted to this repository are licensed under Apache-2.0. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
