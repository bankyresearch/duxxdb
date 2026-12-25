# Prompts

`PromptRegistry` (crate `duxx-prompts`) keeps system prompts and
templates as versioned records instead of strings scattered through
code. Every change creates a new version, old versions stay available,
and a tag such as `prod` points at the version your agents should use.
Moving the tag ships a new prompt without a code change.

## Data model

Prompts are identified by name. Each `put` adds a version.

| Field | Meaning |
|---|---|
| `name` | Prompt name, for example `support-greeting`. |
| `version` | Assigned by the registry: 1, 2, 3, and so on per name. Never reused, even after a delete. |
| `content` | The prompt text. |
| `tags` | Tags currently pointing at this version. |
| `metadata` | Free-form JSON object (author, model, notes). Empty object if not given. |
| `created_at_unix_ns` | Creation time. |

A tag points at exactly one version of a name. Tagging another version
with the same tag moves it. Any non-empty string works as a tag;
`prod`, `staging` and `experimental` are the usual ones.

```text
"support-greeting"
├── v1  "Hello, how can I help?"
├── v2  "Hi! How may I assist you today?"     tag: prod
└── v3  "Hey there, what's up?"               tag: staging
```

## Operations

| Operation | Python | RESP | Notes |
|---|---|---|---|
| Add a version | `put(name, content, metadata=None)` | `PROMPT.PUT name content [metadata_json]` | Returns the new version. |
| Read | `get(name, version_or_tag=None)` | `PROMPT.GET name [version\|tag]` | Latest when omitted; a number is a version, anything else a tag. |
| All versions | `list(name)` | `PROMPT.LIST name` | Ascending by version. |
| All names | `names()` | `PROMPT.NAMES` | Sorted. |
| Tag | `tag(name, version, tag)` | `PROMPT.TAG name version tag` | Moves an existing tag. |
| Untag | `untag(name, tag)` | `PROMPT.UNTAG name tag` | Returns whether the tag existed. |
| Delete a version | `delete(name, version)` | `PROMPT.DELETE name version` | Hard delete. |
| Search | `search(query, k=10)` | `PROMPT.SEARCH query [k]` | Semantic search across all prompts. |
| Diff | `diff(name, version_a, version_b)` | `PROMPT.DIFF name version_a version_b` | Line diff. |

The diff prefixes each line with a space (unchanged), `-` (only in
`version_a`) or `+` (only in `version_b`).

## Usage

=== "Python"

    ```python
    import duxxdb

    reg = duxxdb.PromptRegistry()        # dim=32, in memory
    v1 = reg.put("support-greeting", "Hello, how can I help?")
    v2 = reg.put("support-greeting", "Hi! How may I assist you today?",
                 metadata={"author": "dana"})
    reg.tag("support-greeting", v2, "prod")

    prompt = reg.get("support-greeting", "prod")
    print(prompt.version, prompt.content, prompt.metadata)
    print(reg.get("support-greeting", 1).content)     # by version
    print(reg.diff("support-greeting", 1, 2))
    ```

    `get` returns `None` if nothing matches. `diff` raises if either
    version is missing.

    `PromptRegistry(dim=32, storage=None)`: `storage="redb:./prompts.redb"`
    persists to disk. The embedded registry always uses the built-in
    hash embedder, which matches on shared words rather than meaning, so
    `search` here is a rough catalog lookup. For model-based search,
    use the server with a real embedder.

=== "Python (server)"

    ```python
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379")
    v = client.prompts.put("support-greeting", "Hi! How may I assist you today?",
                           metadata={"author": "dana"})
    client.prompts.tag("support-greeting", v, "prod")
    prompt = client.prompts.get("support-greeting", "prod")
    hits = client.prompts.search("greet the customer", k=5)
    ```

    Against a server before 0.5.1 (0.4.x or 0.5.0) with redis-py 8 or
    later, add `?protocol=2` to the URL. Search hits from `ServerClient` are flat (`name`, `version`, `score`,
    `content`); hits from the native `PromptRegistry` have `prompt` and
    `score`.

=== "RESP"

    ```text
    > PROMPT.PUT support-greeting "Hello, how can I help?"
    (integer) 1
    > PROMPT.PUT support-greeting "Hi! How may I assist you today?" '{"author":"dana"}'
    (integer) 2
    > PROMPT.TAG support-greeting 2 prod
    OK
    > PROMPT.GET support-greeting prod
    "{\"name\":\"support-greeting\",\"version\":2,\"content\":\"Hi! How may I assist you today?\",\"tags\":[\"prod\"],\"metadata\":{\"author\":\"dana\"},\"created_at_unix_ns\":...}"
    > PROMPT.SEARCH "greet the customer" 3
    1) 1) "support-greeting"
       2) (integer) 1
       3) "0.200000"
       4) "Hello, how can I help?"
    ...
    > PROMPT.DIFF support-greeting 1 2
    "-Hello, how can I help?\n+Hi! How may I assist you today?\n"
    ```

    `PROMPT.GET` and `PROMPT.LIST` return prompts as JSON strings, or
    nil when not found. `PROMPT.SEARCH` returns
    `[name, version, score, content]` per hit; `k` defaults to 10.
    `metadata_json` may be `-` for none.

=== "Rust"

    ```rust
    use duxx_embed::HashEmbedder;
    use duxx_prompts::PromptRegistry;
    use std::sync::Arc;

    let reg = PromptRegistry::new(Arc::new(HashEmbedder::new(32)));
    let v = reg.put("support-greeting", "Hi! How may I assist you today?",
                    serde_json::json!({}))?;
    reg.tag("support-greeting", v, "prod")?;
    let prod = reg.get_by_tag("support-greeting", "prod");
    ```

    Use `PromptRegistry::open(embedder, backend)` for a persistent
    backend. `get`, `get_by_tag` and `get_latest` are separate methods.

## Search results

Search returns up to `k` prompts, best match first.

The `score` is the cosine similarity between the query and the prompt
content, clamped to 0–1: higher is closer, and an exact match scores
about 1.0.

!!! note "Changed in 0.5.1"
    0.5.0 and earlier reported `1 − similarity` here, so an exact match
    scored about 0.0 and an unrelated prompt near 1.0. The order of the
    results was already best first. If you sorted by `score` ascending or
    compared it with a threshold tuned against those values, flip the
    comparison when you upgrade. See
    [Upgrading](../operations/upgrading.md#upgrading-from-050-to-051).

## Persistence

In-memory by default. Server: `--phase7-storage dir:./phase7` (or
`DUXX_PHASE7_STORAGE`) persists prompts together with the other
registries. See [Traces](traces.md#persistence) and
[Persistence](../concepts/persistence.md).

## See also

- [Evaluation](eval.md): runs can record `prompt_name` and
  `prompt_version`, so you can compare prompt versions.
- [Cost](cost.md): cost entries can be attributed to a prompt version.
- Duxx AI [self-improving agents guide](https://duxx-ai.readthedocs.io/en/latest/guides/self-improving/)
- [RESP commands](../reference/resp-commands.md) and
  [Python API](../reference/python-api.md)
