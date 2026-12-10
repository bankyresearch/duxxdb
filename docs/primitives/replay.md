# Replay

`ReplayRegistry` (crate `duxx-replay`) helps you reproduce an agent run
and try a fix. While the agent runs normally, you **capture** each LLM
and tool call under a trace id. Later you **replay** that sequence,
optionally swapping the model or prompt for some steps, record the new
outputs, and **diff** them against the originals.

Like [evaluation](eval.md), replay is storage only: DuxxDB never calls a
model. Your code executes each step and reports what it produced.

## Data model

A **session** is everything captured for one `trace_id`:

| Field | Meaning |
|---|---|
| `trace_id` | The source run. Usually the same id you use in [Traces](traces.md). |
| `invocations` | Captured calls in order. |
| `fingerprint` | SHA-256 over the inputs in order. Two sessions with the same fingerprint sent the same inputs. |

Each **invocation**:

| Field | Meaning |
|---|---|
| `idx` | Position in the session, assigned at capture. |
| `kind` | LLM call, tool call (with tool name), or other (with a label). |
| `span_id` | Optional link to a trace span. |
| `model`, `prompt_name`, `prompt_version` | Optional. |
| `input` | JSON: messages, tool arguments, and so on. |
| `output` | JSON: what came back. Optional. |
| `metadata` | Free-form JSON: tokens, latency. |

A **replay run** walks a session:

| Field | Meaning |
|---|---|
| `id` | Generated run id. |
| `source_trace_id` | The session being replayed. |
| `mode` | `live` (default), `stepped` or `cached`. |
| `overrides` | Per-step changes (server and Rust only). |
| `status` | `pending`, `running`, `completed` or `failed`. |
| `current_idx` | Next step to hand out. |
| `outputs` | New outputs recorded so far, by `idx`. |
| `replay_trace_id` | Optional trace produced by this replay. |

## The replay loop

1. `start` a run for a captured trace id. It fails if nothing was
   captured for that id.
2. Call `step` repeatedly. Each call returns the next invocation (with
   overrides applied) and advances the run. It returns nothing when the
   session is exhausted.
3. Execute the step yourself and `record` the output for that `idx`.
   Recording again overwrites.
4. `complete` the run (or `fail` it with a reason).
5. `diff` the source trace against the run: for every step you get the
   original output, the replay output and whether they differ.

The invocation returned by `step` still carries the original `output`,
so you can compare as you go.

### Overrides

An override targets one step (`at_idx`). Only the first override for a
given step is applied.

| Override (`kind`) | Effect on the step |
|---|---|
| `swap_model` (`model`) | Replaces `model`. |
| `swap_prompt` (`prompt_name`, `prompt_version`) | Replaces the prompt reference. |
| `set_temperature` (`temperature`) | Sets `input["temperature"]` when `input` is a JSON object. |
| `inject_output` (`output`) | Records this output for the step automatically. |
| `skip` | The step is not handed out; `step` moves on and records `null` for it. |

## Usage

=== "Python (server)"

    ```python
    from duxxdb.server import ServerClient

    client = ServerClient(url="redis://localhost:6379")
    rp = client.replay

    # 1. Capture while the agent runs.
    rp.capture("turn-77", {
        "idx": 0, "recorded_at_unix_ns": 0,
        "kind": {"kind": "llm_call"}, "model": "gpt-4o-mini",
        "prompt_name": "refund-classifier", "prompt_version": 3,
        "input": {"messages": [{"role": "user", "content": "Where is my refund?"}]},
        "output": {"text": "I cannot help"},
    })
    rp.capture("turn-77", {
        "idx": 0, "recorded_at_unix_ns": 0,
        "kind": {"kind": "tool_call", "tool": "lookup_order"},
        "input": {"order_id": 42}, "output": {"status": "refunded"},
    })

    # 2. Replay with prompt version 4 on the first step.
    run_id = rp.start("turn-77", mode="live", overrides=[
        {"at_idx": 0, "kind": {"kind": "swap_prompt",
                               "prompt_name": "refund-classifier", "prompt_version": 4}},
        {"at_idx": 1, "kind": {"kind": "inject_output", "output": {"status": "refunded"}}},
    ])
    while (inv := rp.step(run_id)) is not None:
        if inv.idx == 0:
            output = call_llm(inv.model, inv.prompt_name, inv.prompt_version, inv.input)
            rp.record(run_id, inv.idx, output)
    rp.complete(run_id)
    ```

    The invocation JSON must include `idx` and `recorded_at_unix_ns`;
    the server overwrites `idx` with the next position, so `0` is fine.
    `kind` is an object: `{"kind": "llm_call"}`,
    `{"kind": "tool_call", "tool": "..."}` or
    `{"kind": "other", "label": "..."}`. `record` wraps a non-dict,
    non-list output as `{"value": output}`.

    `diff()` returns a `ReplayDiff` with `differing_count` and one
    entry per invocation in `invocation_diffs`:

    ```python
    diff = rp.diff("turn-77", run_id)
    for step in diff.invocation_diffs:
        print(step["idx"], step["differs"], step["original_output"], step["replay_output"])
    ```

    `get_run()` returns a `ReplayRun` whose creation time is
    `created_at_unix_ns`.

    !!! note "Fixed in 0.5.1"
        In duxxdb 0.4.3 and 0.5.0, `ReplayDiff` read the steps into
        `per_step`, which was always empty, and `ReplayRun` read
        `started_at_unix_ns`, which was always 0. On those versions,
        read the diff with
        `json.loads(client.raw.execute_command("REPLAY.DIFF", trace_id, run_id))`.
        `per_step` and `started_at_unix_ns` remain as read-only aliases.

=== "Python"

    ```python
    import duxxdb

    replay = duxxdb.ReplayRegistry()          # storage=None: in memory
    replay.capture("turn-77", "llm_call",
                   {"messages": [{"role": "user", "content": "Where is my refund?"}]},
                   model="gpt-4o-mini", prompt_name="refund-classifier", prompt_version=3,
                   output={"text": "I cannot help"})
    replay.capture("turn-77", "tool_call:lookup_order", {"order_id": 42},
                   output={"status": "refunded"})

    run_id = replay.start("turn-77", mode="live")
    while (inv := replay.step(run_id)) is not None:
        replay.record_output(run_id, inv.idx, run_step(inv))
    replay.complete(run_id)
    ```

    In the native binding `kind` is a string: `"llm_call"`,
    `"tool_call:<tool>"` or `"other:<label>"`. `start` takes no
    overrides and there is no `diff` method; use the server or Rust for
    those.

=== "RESP"

    | Command | Syntax |
    |---|---|
    | `REPLAY.CAPTURE` | `trace_id invocation_json` (returns the assigned `idx`) |
    | `REPLAY.START` | `source_trace_id [mode] [overrides_json] [metadata_json]` (returns the run id) |
    | `REPLAY.STEP` | `run_id` (next invocation JSON, or nil when done) |
    | `REPLAY.RECORD` | `run_id invocation_idx output_json` |
    | `REPLAY.COMPLETE` | `run_id` |
    | `REPLAY.FAIL` | `run_id reason` |
    | `REPLAY.GET_SESSION` | `trace_id` |
    | `REPLAY.GET_RUN` | `run_id` |
    | `REPLAY.LIST_SESSIONS` | |
    | `REPLAY.LIST_RUNS` | `[source_trace_id]` |
    | `REPLAY.DIFF` | `source_trace_id replay_run_id` |
    | `REPLAY.SET_TRACE` | `run_id replay_trace_id` |

    ```text
    > REPLAY.START turn-77 live '[{"at_idx":0,"kind":{"kind":"swap_model","model":"gpt-4o"}}]'
    "1b27265d28044ed3b57942bc47e1e07a"
    ```

=== "Rust"

    ```rust
    use duxx_replay::{OverrideKind, ReplayMode, ReplayOverride, ReplayRegistry};

    let replay = ReplayRegistry::new();
    let run_id = replay.start(
        "turn-77".to_string(),
        ReplayMode::Live,
        vec![ReplayOverride { at_idx: 0, kind: OverrideKind::SwapModel { model: "gpt-4o".into() } }],
        serde_json::json!({}),
    )?;
    while let Some(inv) = replay.step(&run_id)? {
        replay.record_output(&run_id, inv.idx, run_step(&inv))?;
    }
    replay.complete(&run_id)?;
    let diff = replay.diff("turn-77", &run_id)?;
    ```

## Modes

`live` and `stepped` hand out steps for you to execute. In `cached` mode
`step` returns the captured invocations unchanged, which is useful for
walking through a recorded run in a UI; outputs are not recorded for
you.

## Persistence

In-memory by default. Python: `ReplayRegistry(storage="redb:./replay.redb")`.
Server: `--phase7-storage dir:./phase7` (or `DUXX_PHASE7_STORAGE`). See
[Traces](traces.md#persistence).

## See also

- [Traces](traces.md) and [Evaluation](eval.md)
- Duxx AI [self-improving agents guide](https://duxx-ai.readthedocs.io/en/latest/guides/self-improving/)
- [RESP commands](../reference/resp-commands.md)
