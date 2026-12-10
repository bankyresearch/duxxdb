# Cost

`CostLedger` (crate `duxx-cost`) is an append-only ledger of model
usage: one entry per LLM call with tokens and dollars, tagged with a
tenant. On top of the ledger you get filtered queries, totals,
group-by aggregation, per-tenant budgets with warning thresholds, and
grouping of your most expensive requests by similarity.

DuxxDB has no pricing tables. You compute `cost_usd` for each call and
record it.

## Data model

| Entry field | Meaning |
|---|---|
| `id` | Generated entry id. |
| `tenant` | Who pays: a customer, team or project. |
| `model` | Model label. |
| `tokens_in`, `tokens_out` | Token counts. |
| `cost_usd` | Cost you computed. Must be zero or more. |
| `trace_id`, `run_id` | Optional links to a [trace](traces.md) or [eval run](eval.md). |
| `prompt_name`, `prompt_version` | Optional link to a [prompt](prompts.md) version. |
| `input_text` | Optional request text, used for clustering. |
| `metadata` | Free-form JSON. |
| `recorded_at_unix_ns` | Set when recorded. |

The RESP command `COST.RECORD` (and `ServerClient.cost.record`) cannot
set `trace_id`, `run_id`, `prompt_name` or `prompt_version`; put those
in `metadata` if you need them on the server. The native Python and Rust
APIs set them directly.

### Budgets

A tenant can have one budget:

| Field | Meaning |
|---|---|
| `period` | `daily` (24 h), `weekly` (7 days), `monthly` (30 days) or a custom number of seconds. |
| `amount_usd` | The cap. |
| `warn_pct` | Fraction of the cap at which status becomes `warning`. Default `0.8`. |
| `metadata` | Free-form JSON, for example who to notify. |

Periods are rolling windows ending now, not calendar periods. The status
of a tenant is:

| Status | Condition |
|---|---|
| `no_budget` | no budget set |
| `ok` | spent < `warn_pct` x amount |
| `warning` | `warn_pct` x amount <= spent < amount |
| `exceeded` | spent >= amount |

DuxxDB reports the status; it does not block calls. Check it before an
expensive call if you want to enforce the cap.

## Queries

| Operation | Native Python | RESP |
|---|---|---|
| Record | `record(tenant, model, tokens_in, tokens_out, cost_usd, trace_id=None, run_id=None, prompt_name=None, prompt_version=None, input_text="", metadata=None)` | `COST.RECORD tenant model tokens_in tokens_out cost_usd [input_text] [metadata_json]` |
| List entries | `query(tenant=None, model=None, prompt_name=None, since_unix_ns=None, until_unix_ns=None, limit=0)` | `COST.QUERY [filter_json]` |
| Total for a tenant | `total(tenant, since_unix_ns=None, until_unix_ns=None)` | `COST.TOTAL tenant [since_unix_ns] [until_unix_ns]` |
| Group | `aggregate(group_by, tenant=None, model=None, ...)` | `COST.AGGREGATE group_by [filter_json]` |
| Set budget | `set_budget(tenant, period, amount_usd, warn_pct=0.8, metadata=None)` | `COST.SET_BUDGET tenant period amount_usd [warn_pct] [metadata_json]` |
| Read / delete budget | `get_budget(tenant)`, `delete_budget(tenant)` | `COST.GET_BUDGET tenant`, `COST.DELETE_BUDGET tenant` |
| Budget status | `status(tenant)` | `COST.STATUS tenant` |
| All tenants at warning or over | no | `COST.ALERTS` |
| Cluster expensive requests | no | `COST.CLUSTER_EXPENSIVE [filter_json] [sim_threshold] [max_clusters] [top_n]` |

Entries come back newest first. `limit = 0` means no limit. The filter
JSON on RESP uses the same keys as the Python keyword arguments
(`tenant`, `model`, `prompt_name`, `since_unix_ns`, `until_unix_ns`,
`limit`). `group_by` is `tenant`, `model`, `prompt`, `day` (UTC) or
`none`. Each group reports `key`, `count`, `tokens_in`, `tokens_out`,
`total_usd` and `mean_usd`.

`COST.CLUSTER_EXPENSIVE` takes the `top_n` most expensive matching
entries (default 50), groups them by similarity of `input_text`
(`sim_threshold` default 0.7) and returns up to `max_clusters` (default
10) clusters, each with a representative entry, its members and their
total cost.

!!! warning "Known issue: clustering uses the inverted score (0.4.3 and 0.5.0)"
    Like eval failure clustering, it compares `sim_threshold` with the cosine *distance* rather than the similarity, so it groups dissimilar requests and splits near-identical ones. Treat the clusters as unreliable until this is fixed.

## Usage

=== "Python"

    ```python
    import duxxdb

    ledger = duxxdb.CostLedger()              # dim=32, in memory
    ledger.record("acme", "gpt-4o-mini", 1200, 300, 0.0009,
                  trace_id="turn-77", prompt_name="refund-classifier", prompt_version=3,
                  input_text="Where is my refund?", metadata={"user": "u-17"})
    ledger.record("acme", "gpt-4o", 5000, 900, 0.0215)

    print(ledger.total("acme"))                        # 0.0224
    for e in ledger.query(tenant="acme", limit=10):
        print(e.model, e.tokens_in, e.tokens_out, e.cost_usd)
    for key, count, t_in, t_out, total, mean in ledger.aggregate("model", tenant="acme"):
        print(key, count, total)

    ledger.set_budget("acme", "daily", 0.02, warn_pct=0.8)
    print(ledger.status("acme"))                       # exceeded
    ```

    `period` is `"daily"`, `"weekly"`, `"monthly"`, `"custom:<secs>"` or
    a bare number of seconds such as `"3600"`. The native `aggregate`
    returns `(key, count, tokens_in, tokens_out, total_usd, mean_usd)`
    tuples. `storage="redb:./costs.redb"` persists the ledger.

=== "Python (server)"

    ```python
    import json
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379?protocol=2")
    cost = client.cost
    cost.record("acme", "gpt-4o-mini", tokens_in=1200, tokens_out=300, cost_usd=0.0009,
                input_text="Where is my refund?", metadata={"trace_id": "turn-77"})
    print(cost.total("acme"))
    entries = cost.query({"tenant": "acme", "limit": 10})
    cost.set_budget("acme", "daily", 0.02, warn_pct=0.8)
    print(cost.status("acme"), cost.alerts())

    # aggregate() and cluster_expensive() do not parse the server's reply
    # correctly in duxxdb 0.4.3 and 0.5.0; read them with the raw client:
    groups = [json.loads(b) for b in client.raw.execute_command(
        "COST.AGGREGATE", "model", '{"tenant":"acme"}')]
    clusters = [json.loads(b) for b in client.raw.execute_command(
        "COST.CLUSTER_EXPENSIVE", '{"tenant":"acme"}')]
    ```

    In duxxdb 0.4.3 and 0.5.0, `cost.aggregate()` returns buckets whose
    `cost_usd` and `entries` are always 0, and `cost.cluster_expensive()`
    raises `TypeError`, because their dataclasses use different field
    names from the server's JSON.

=== "RESP"

    ```text
    > COST.RECORD acme gpt-4o-mini 1200 300 0.0009 "Where is my refund?" '{"user":"u-17"}'
    "1a143bb2cca849e4bfdab02e260224ab"
    > COST.TOTAL acme
    "0.022400"
    > COST.AGGREGATE model '{"tenant":"acme"}'
    1) "{\"key\":\"gpt-4o\",\"count\":1,\"tokens_in\":5000,\"tokens_out\":900,\"total_usd\":0.0215,\"mean_usd\":0.0215}"
    2) "{\"key\":\"gpt-4o-mini\",...}"
    > COST.SET_BUDGET acme daily 0.02 0.8
    OK
    > COST.STATUS acme
    "exceeded"
    > COST.ALERTS
    1) "{\"tenant\":\"acme\",\"status\":\"exceeded\",\"spent_usd\":0.0224,\"budget_usd\":0.02,\"period\":{\"kind\":\"daily\"},\"utilization\":1.12}"
    ```

    `COST.RECORD` returns the entry id. On RESP, `period` is `daily`,
    `weekly`, `monthly` or a number of seconds.

=== "Rust"

    ```rust
    use duxx_cost::{CostFilter, GroupBy};

    let buckets = ledger.aggregate(
        &CostFilter { tenant: Some("acme".into()), ..Default::default() },
        GroupBy::Model,
    );
    let alerts = ledger.alerts();
    ```

    Build the ledger with `CostLedger::new(embedder)` or
    `CostLedger::open(embedder, backend)`; record with
    `ledger.record(CostEntry { .. })`.

## Persistence

In-memory by default. Server: `--phase7-storage dir:./phase7` (or
`DUXX_PHASE7_STORAGE`). See [Traces](traces.md#persistence).

## See also

- [Traces](traces.md), [Prompts](prompts.md) and [Evaluation](eval.md),
  which ledger entries can reference
- [RESP commands](../reference/resp-commands.md) and
  [Python API](../reference/python-api.md)
