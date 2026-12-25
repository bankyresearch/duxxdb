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
| `openai:text-embedding-3-small` | 1536 | Calls `<base>/embeddings` with `OPENAI_API_KEY`; the base is `https://api.openai.com/v1` unless `OPENAI_BASE_URL` is set. |
| `openai:text-embedding-3-large` | 3072 | |
| `openai:<other>` | assumed 1536 | The dimension isn't queried; set `DUXX_EMBEDDER_DIM` for a model with a different size. |
| `cohere:embed-english-v3.0` | 1024 | Calls `<base>/embed` with `COHERE_API_KEY`; the base is `https://api.cohere.ai/v1` unless `COHERE_BASE_URL` is set. |
| `cohere:embed-english-light-v3.0` | 384 | |
| `cohere:<other>` | assumed 1024 | Set `DUXX_EMBEDDER_DIM` for a model with a different size. |

### Other endpoints and dimensions

These environment variables, read by the server at start-up, adjust the `openai:` and `cohere:` embedders:

| Variable | Meaning |
|---|---|
| `OPENAI_BASE_URL` | Base URL of an OpenAI-compatible embeddings API, for example `http://localhost:8000/v1`. Requests go to `<base>/embeddings`. A trailing `/` is ignored. |
| `COHERE_BASE_URL` | Base URL of a Cohere-compatible API. Requests go to `<base>/embed`. |
| `DUXX_EMBEDDER_DIM` | The vector size, for models whose name doesn't give it. Must be a positive integer; otherwise the server exits at start-up. Overrides the size in the table above. |

With these, the servers can use a self-hosted server such as vLLM or Ollama, a gateway or a proxy, as long as it accepts the provider's request format. The API key is still required and is sent as a bearer token; for a local server that ignores it, set any value. For example:

```bash
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=unused DUXX_EMBEDDER_DIM=768 \
  duxx-server --embedder openai:nomic-embed-text --storage dir:./data/duxx
```

!!! note "New in 0.5.1"
    In 0.5.0 and earlier the endpoints were fixed to `api.openai.com` and `api.cohere.ai`, and the dimension came only from the model name. To use another embedding service with those versions, embed in your application and use the embedded API or send vectors over gRPC.

The release binaries include the OpenAI and Cohere providers. A server started with an `openai:` or `cohere:` spec and no API key exits at start-up with `OPENAI_API_KEY not set: the openai embedder needs it in the server's environment` (or the same message for `COHERE_API_KEY` and `cohere`). Before 0.5.1 the message was only `OPENAI_API_KEY not set` or `COHERE_API_KEY not set`.

## Costs and latency

With a remote embedder, every `REMEMBER`, `RECALL` and semantic search makes one HTTP call to the provider, in line with the command. Expect the provider's latency (tens to hundreds of milliseconds) on those commands, and per-token charges from the provider. The built-in hash embedder adds microseconds.

## Changing embedders

Vectors from different models, or of different sizes, aren't comparable. A persistent store keeps the vectors it was built with, so:

- Reopen a store only with an embedder of the same dimension and, for meaningful results, the same model.
- To switch models, export the texts (for example with [`duxx-export`](../reference/cli-tools.md) or `MEMORY.SCAN`) and re-insert them into a new store started with the new embedder.
