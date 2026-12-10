# Datasets

`DatasetRegistry` (crate `duxx-datasets`) stores versioned sets of test
cases for evaluating agents: questions with expected answers, past
failures, golden examples. Each `add` creates a new immutable version,
rows can be split into `train`, `eval`, `test` or any other name, and a
tag such as `golden` marks the baseline your eval runs should use.

## Data model

A dataset has a name and a list of versions. Each version holds **only
the rows passed to that `add` call**; versions are snapshots, not
appends to the previous version.

| Dataset field | Meaning |
|---|---|
| `name` | Dataset name. |
| `version` | 1, 2, 3, ... per name. Never reused after a delete. |
| `rows` | The rows of this version. |
| `schema` | JSON hint set by `create`. Not enforced. |
| `tags` | Tags pointing at this version. |
| `metadata` | Free-form JSON for this version. |
| `created_at_unix_ns` | Creation time. |

| Row field | Meaning |
|---|---|
| `id` | Row id. Generated (a UUID) if you omit it. |
| `text` | The text that is embedded for search, usually the input or question. Required. |
| `data` | Free-form JSON payload, for example the expected output. |
| `split` | Split name. Empty string means no split. |
| `annotations` | Free-form JSON: labels, reviewer notes, scores. |

`create(name, schema)` registers a name with a schema hint. It is
optional (`add` works on any name) and calling it again replaces the
schema while keeping every version. Tags work as for
[prompts](prompts.md): a tag points at one version and moves when you
tag another.

## Operations

| Operation | Python | RESP |
|---|---|---|
| Register a name | `create(name, schema=None)` | `DATASET.CREATE name [schema_json]` |
| Add a version | `add(name, rows, metadata=None)` | `DATASET.ADD name rows_json [metadata_json]` |
| Read | `get(name, version_or_tag=None)` | `DATASET.GET name [version\|tag]` |
| All versions | `list(name)` | `DATASET.LIST name` |
| All names | `names()` | `DATASET.NAMES` |
| Tag / untag | `tag(name, version, tag)`, `untag(name, tag)` | `DATASET.TAG name version tag`, `DATASET.UNTAG name tag` |
| Delete a version | `delete(name, version)` | `DATASET.DELETE name version` |
| Sample rows | `sample(name, version, n, split=None)` | `DATASET.SAMPLE name version n [split]` |
| Count rows | `size(name, version, split=None)` | `DATASET.SIZE name version [split]` |
| List splits | `splits(name, version)` | `DATASET.SPLITS name version` |
| Search rows | `search(query, k=10, name_filter=None)` | `DATASET.SEARCH query [k] [name_filter]` |
| Rows from memory recall | server only | `DATASET.FROM_RECALL key query k dataset_name [split]` |

`sample` returns the first `n` matching rows in insertion order; it is
not random. `get` without a version returns the latest version.

## Usage

=== "Python"

    ```python
    import duxxdb

    ds = duxxdb.DatasetRegistry()            # dim=32, in memory
    ds.create("refunds", schema={"input": "str", "expected": "str"})
    v1 = ds.add("refunds", [
        {"id": "r1", "text": "Where is my refund?", "split": "eval",
         "data": {"expected": "refund_status"}},
        {"text": "Cancel my order", "split": "train"},
        "Do you ship to Canada?",             # a bare string becomes a row
    ], metadata={"source": "support-tickets-2024-05"})
    ds.tag("refunds", v1, "golden")

    golden = ds.get("refunds", "golden")
    print(golden.version, len(golden.rows))           # 1 3
    print(ds.splits("refunds", v1))                   # ['', 'eval', 'train']
    for row in ds.sample("refunds", v1, 10, split="eval"):
        print(row.id, row.text, row.data)
    hits = ds.search("refund status", k=3)            # (dataset, version, row_id, score, text)
    ```

    `DatasetRegistry(dim=32, storage=None)`; pass
    `storage="redb:./datasets.redb"` to persist. As with prompts, the
    embedded registry uses the built-in hash embedder, so `search`
    matches on shared words rather than meaning.

=== "Python (server)"

    ```python
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379")
    client.datasets.create("refunds")
    v = client.datasets.add("refunds", [{"text": "Where is my refund?", "split": "eval"}])
    client.datasets.tag("refunds", v, "golden")
    rows = client.datasets.sample("refunds", v, 10, split="eval")
    hits = client.datasets.search("refund status", k=5, name_filter="refunds")
    v2 = client.datasets.from_recall("alice", "refund", 20, "refunds", split="eval")
    ```

    Search hits are `DatasetHit(dataset, version, row_id, score, text)`.
    Against a server before 0.5.1 (0.4.x or 0.5.0) with redis-py 8 or
    later, add `?protocol=2` to the URL.

=== "RESP"

    ```text
    > DATASET.CREATE refunds '{"input":"str"}'
    OK
    > DATASET.ADD refunds '[{"id":"r1","text":"Where is my refund?","split":"eval"},{"text":"Cancel my order","split":"train"}]' '{"source":"tickets"}'
    (integer) 1
    > DATASET.TAG refunds 1 golden
    OK
    > DATASET.SAMPLE refunds 1 5 eval
    1) "{\"id\":\"r1\",\"text\":\"Where is my refund?\",\"data\":null,\"split\":\"eval\",\"annotations\":null}"
    > DATASET.SPLITS refunds 1
    1) "eval"
    2) "train"
    > DATASET.SEARCH "refund status" 3 refunds
    1) 1) "refunds"
       2) (integer) 1
       3) "r1"
       4) "0.353553"
       5) "Where is my refund?"
    ...
    ```

    `DATASET.GET` and `DATASET.LIST` return datasets as JSON strings.
    `DATASET.SEARCH` returns `[dataset, version, row_id, score, text]`
    per hit; `k` defaults to 10 and `-` skips the name filter.

=== "Rust"

    ```rust
    use duxx_datasets::{DatasetRegistry, DatasetRow};
    use duxx_embed::HashEmbedder;
    use std::sync::Arc;

    let reg = DatasetRegistry::new(Arc::new(HashEmbedder::new(32)));
    let v = reg.add("refunds", vec![
        DatasetRow::new("Where is my refund?").with_split("eval"),
    ], serde_json::json!({}))?;
    reg.tag("refunds", v, "golden")?;
    ```

## Building a dataset from memory

`DATASET.FROM_RECALL key query k dataset_name [split]` runs a memory
recall on the server and stores every hit as a row in a new version of
`dataset_name`, returning that version. Each row's `annotations` record
where it came from: `source` (`"memory.recall"`), `memory_id`, `key` and
`score`. Since 0.5.0 the recall is scoped to `key`, so every hit comes
from that key (see [Memory](memory.md#keys-and-isolation)). In 0.4.x hits
could come from any key.

## Search results

Search returns up to `k` rows, best match first.

The `score` is the cosine similarity between the query and the row
text, clamped to 0–1: higher is closer, and an exact match scores about
1.0.

!!! note "Changed in 0.5.1"
    0.5.0 and earlier reported `1 − similarity` here, so an exact match
    scored about 0.0 and an unrelated row near 1.0. The order of the
    results was already best first. If you sorted by `score` ascending or
    compared it with a threshold tuned against those values, flip the
    comparison when you upgrade. See
    [Upgrading](../operations/upgrading.md#upgrading-from-050-to-051).

## Persistence

In-memory by default. Server: `--phase7-storage dir:./phase7` (or
`DUXX_PHASE7_STORAGE`). See [Traces](traces.md#persistence) and
[Persistence](../concepts/persistence.md).

## See also

- [Evaluation](eval.md), which scores runs against a dataset version
- Duxx AI [evaluation guide](https://duxx-ai.readthedocs.io/en/latest/guides/evaluation/)
- [RESP commands](../reference/resp-commands.md) and
  [Python API](../reference/python-api.md)
