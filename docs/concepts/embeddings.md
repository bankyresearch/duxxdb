# Embeddings

An embedding is a vector of floats that represents a text's meaning. DuxxDB uses embeddings for the vector half of [hybrid recall](hybrid-recall.md), for semantic search in prompts and datasets, for tool-cache near hits and for failure and cost clustering. Recall quality depends more on the embedder than on anything else you configure.

## Who computes them

| Where | Who embeds |
|---|---|
| `duxx-server`, `duxx-grpc`, `duxx-mcp` | The server, with the embedder named by `--embedder` / `DUXX_EMBEDDER`. You send text. On gRPC you may send your own vector instead. |
| Python and Node `MemoryStore`, `ToolCache` | You. Pass a list of floats whose length equals `dim`. |
| Python registries (`PromptRegistry`, `DatasetRegistry`, `EvalRegistry`, `CostLedger`) | The registry, always with the built-in hash embedder of size `dim`. |
| Rust | You choose: compute vectors yourself or use a `duxx_embed::Embedder`. |

## Embedder specs

| Spec | Dimension | Notes |
|---|---|---|
| `hash:<dim>` | `<dim>` | Built in, the default (`hash:32`). Hashes words into buckets. Deterministic and free, but it has no notion of meaning: "car" and "automobile" don't match. Use it for tests and demos. |
| `openai:text-embedding-3-small` | 1536 | Calls `https://api.openai.com/v1/embeddings` with `OPENAI_API_KEY`. |
| `openai:text-embedding-3-large` | 3072 | |
| `openai:<other>` | assumed 1536 | The dimension isn't queried; a model with a different size fails. |
| `cohere:embed-english-v3.0` | 1024 | Calls `https://api.cohere.ai/v1/embed` with `COHERE_API_KEY`. |
| `cohere:embed-english-light-v3.0` | 384 | |
| `cohere:<other>` | assumed 1024 | |

The endpoints are fixed. Azure OpenAI, OpenAI-compatible gateways and local embedding servers aren't supported by the servers. To use them, embed in your application and use the embedded API or send vectors over gRPC.

The release binaries include the OpenAI and Cohere providers. A server started with an `openai:` or `cohere:` spec and no API key exits at start-up with `OPENAI_API_KEY not set` or `COHERE_API_KEY not set`.

## Costs and latency

With a remote embedder, every `REMEMBER`, `RECALL` and semantic search makes one HTTP call to the provider, in line with the command. Expect the provider's latency (tens to hundreds of milliseconds) on those commands, and per-token charges from the provider. The built-in hash embedder adds microseconds.

## Changing embedders

Vectors from different models, or of different sizes, aren't comparable. A persistent store keeps the vectors it was built with, so:

- Reopen a store only with an embedder of the same dimension and, for meaningful results, the same model.
- To switch models, export the texts (for example with [`duxx-export`](../reference/cli-tools.md) or `MEMORY.SCAN` on `master`) and re-insert them into a new store started with the new embedder.
