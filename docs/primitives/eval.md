# Evaluation

`EvalRegistry` (crate `duxx-eval`) stores the results of evaluation runs
and analyzes them: summary statistics, run-to-run comparison to find
regressions, and grouping of failures by similarity.

DuxxDB does **not** run your model or your scorer. Your code runs
inference, scores each output (with exact match, an LLM judge, or
anything else), and records the score. DuxxDB keeps the records and
does the analysis.

## Data model

An **eval run** is one pass of a model (and optionally a prompt
version) over a [dataset](datasets.md) version, scored by one scorer.

| Run field | Meaning |
|---|---|
| `id` | Generated run id (32 hex characters). |
| `name` | Generated as `dataset_name:prompt_name:model` (`-` when there is no prompt). |
| `dataset_name`, `dataset_version` | What was evaluated. Not checked against the dataset registry. |
| `prompt_name`, `prompt_version` | Optional prompt under test. |
| `model`, `scorer` | Free-form labels. |
| `status` | `pending`, `running`, `completed` or `failed`. |
| `metadata` | Free-form JSON. |
| `summary` | Set when the run completes. |
| `created_at_unix_ns`, `completed_at_unix_ns` | Timestamps. |

A **score** belongs to one run and one dataset row:

| Score field | Meaning |
|---|---|
| `row_id` | Dataset row id. |
| `score` | Between 0 and 1. Values outside this range are rejected. |
| `output_text` | Optional model output. Used for failure clustering. |
| `notes` | Free-form JSON: judge reasoning, latency, tokens. |

### Lifecycle

1. `start` creates the run in `pending`.
2. The first `score` moves it to `running`.
3. `complete` computes and freezes the summary (`completed`), or `fail`
   marks it `failed` and replaces its metadata with
   `{"failure_reason": ...}`.

After `complete` or `fail`, further scores are rejected.

The **summary** has `total_scored`, `mean`, `p50`, `p90`, `p99`, `min`,
`max` and `pass_rate_50` (the share of rows scoring at least 0.5).

## Comparing runs

`compare(run_a, run_b)` matches scores by `row_id` and reports:

| Field | Meaning |
|---|---|
| `mean_delta`, `pass_rate_50_delta` | `b - a` |
| `regressed` | rows where `score_b < score_a`, with `score_a`, `score_b`, `delta` |
| `improved` | rows where `score_b > score_a` |
| `new_rows` | rows only in `run_b` |
| `dropped_rows` | rows only in `run_a` |

## Clustering failures

`cluster_failures(run_id, score_threshold=0.5, sim_threshold=0.8,
max_clusters=10)` takes the rows scoring below `score_threshold`, embeds
their `output_text`, and groups outputs whose cosine similarity is at
least `sim_threshold`. Each cluster has a representative row, its
members with their similarity, and the mean score. Clusters are sorted
by size, largest first.

Record `output_text` on every score if you want clustering to be
useful.

Each member's `similarity` is its cosine similarity to the
representative's output, from 0 to 1 (the representative itself is 1.0).
Raise `sim_threshold` for tighter clusters.

!!! note "Changed in 0.5.1"
    0.5.0 and earlier compared `sim_threshold` with `1 − similarity`
    instead of the similarity, and reported that value as the member's
    `similarity`. Identical failure outputs were never grouped, while
    dissimilar ones could be. From 0.5.1 clustering groups similar
    outputs as described above. The default `sim_threshold` (0.8) is
    unchanged. If you tuned the threshold against 0.5.0 results, review
    it. See
    [Upgrading](../operations/upgrading.md#upgrading-from-050-to-051).

## Usage

=== "Python"

    ```python
    import duxxdb

    evals = duxxdb.EvalRegistry()                    # dim=32, in memory

    run_id = evals.start("refunds", 1, "gpt-4o-mini", "exact_match",
                         prompt_name="refund-classifier", prompt_version=3)
    evals.score(run_id, "r1", 1.0, output_text="refund_status",
                notes={"latency_ms": 120})
    evals.score(run_id, "r2", 0.0, output_text="I cannot help")
    summary = evals.complete(run_id)
    print(summary.mean, summary.pass_rate_50)

    mean_d, pass_d, n_regressed, n_improved, n_new, n_dropped = evals.compare(run_id, other_run_id)
    for rep_row, rep_text, size, mean_score in evals.cluster_failures(run_id):
        print(size, rep_text)
    ```

    `start(dataset_name, dataset_version, model, scorer,
    prompt_name=None, prompt_version=None, metadata=None)` returns the
    run id. In the native binding `compare` returns a tuple of deltas and
    counts and `cluster_failures` returns
    `(representative_row_id, representative_text, member_count,
    mean_score)` tuples; use `ServerClient` (or Rust) for the full
    detail. `list(dataset_name=None, dataset_version=None)` lists all
    runs, or the runs for one dataset version (pass both). The embedded
    registry uses the built-in hash embedder for clustering.
    `storage="redb:./evals.redb"` persists runs.

=== "Python (server)"

    ```python
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379")
    ev = client.evals
    a = ev.start("refunds", 1, "gpt-4o-mini", "exact_match",
                 prompt_name="refund-classifier", prompt_version=3)
    ev.score(a, row_id="r1", score=1.0, output_text="refund_status")
    ev.score(a, row_id="r2", score=0.0, output_text="I cannot help")
    summary = ev.complete(a)

    cmp = ev.compare(a, b)            # b: another completed run
    for row in cmp.regressed:
        print(row["row_id"], row["score_a"], "->", row["score_b"])
    for cluster in ev.cluster_failures(b, sim_threshold=0.85):
        print(len(cluster.members), cluster.representative_text)
    ```

    Here `score` takes keyword arguments and `compare` returns an
    `EvalComparison` with the full row lists.

=== "RESP"

    ```text
    > EVAL.START refunds 1 refund-classifier 3 gpt-4o-mini exact_match
    "817fe975d34b47d4be88c950e95c8eab"
    > EVAL.SCORE 817fe975d34b47d4be88c950e95c8eab r1 0.0 "I cannot help" '{"latency_ms":120}'
    OK
    > EVAL.SCORE 817fe975d34b47d4be88c950e95c8eab r2 1.0 refund_status
    OK
    > EVAL.COMPLETE 817fe975d34b47d4be88c950e95c8eab
    "{\"total_scored\":2,\"mean\":0.5,\"p50\":1.0,\"p90\":1.0,\"p99\":1.0,\"min\":0.0,\"max\":1.0,\"pass_rate_50\":0.5}"
    > EVAL.CLUSTER_FAILURES 817fe975d34b47d4be88c950e95c8eab
    1) "{\"representative_row_id\":\"r1\",\"representative_text\":\"I cannot help\",\"members\":[...],\"mean_score\":0.0}"
    ```

    | Command | Syntax |
    |---|---|
    | `EVAL.START` | `dataset_name dataset_version prompt_name prompt_version model scorer [metadata_json]` (use `-` for no prompt) |
    | `EVAL.SCORE` | `run_id row_id score [output_text] [notes_json]` |
    | `EVAL.COMPLETE` | `run_id` (returns the summary JSON) |
    | `EVAL.FAIL` | `run_id reason` |
    | `EVAL.GET` | `run_id` |
    | `EVAL.SCORES` | `run_id` |
    | `EVAL.LIST` | `[dataset_name] [dataset_version]` |
    | `EVAL.COMPARE` | `run_a run_b` |
    | `EVAL.CLUSTER_FAILURES` | `run_id [score_threshold] [sim_threshold] [max_clusters]` |

=== "Rust"

    ```rust
    use duxx_eval::{EvalRegistry, EvalStart};

    let run_id = registry.start(EvalStart {
        dataset_name: "refunds".into(),
        dataset_version: 1,
        prompt_name: Some("refund-classifier".into()),
        prompt_version: Some(3),
        model: "gpt-4o-mini".into(),
        scorer: "exact_match".into(),
        metadata: serde_json::json!({}),
    });
    ```

    Build the registry with `EvalRegistry::new(embedder)` or
    `EvalRegistry::open(embedder, backend)`.

## Persistence

In-memory by default. Server: `--phase7-storage dir:./phase7` (or
`DUXX_PHASE7_STORAGE`). See [Traces](traces.md#persistence) and
[Persistence](../concepts/persistence.md).

## See also

- [Datasets](datasets.md) and [Prompts](prompts.md), which runs refer to
- [Replay](replay.md), to re-run a failing trace with a candidate fix
- Duxx AI [evaluation guide](https://duxx-ai.readthedocs.io/en/latest/guides/evaluation/)
  and [self-improving agents guide](https://duxx-ai.readthedocs.io/en/latest/guides/self-improving/)
- [RESP commands](../reference/resp-commands.md) and
  [Python API](../reference/python-api.md)
