<div align="center">

# MASBench · Scheduling

**Find a meeting time across five private calendars**

[Run](#compare-configurations) · [Memory](#memory) · [Protocol](#protocol) · [Results](#inspect-the-negotiation)

</div>

Each of the five agents sees only its own calendar for the next five days. They exchange proposals to find 20 consecutive minutes when everyone is free. Each of the 200 scenarios has its own directory under [`meeting/minutes_10/5days/`](meeting/minutes_10/5days/).

<details>
<summary>Task illustration</summary>

<p align="center">
  <img src="assets/scheduling.png" width="290" alt="An example of proposing and confirming a time slot">
</p>

</details>

## Setup

Run all commands in `Scheduling/`. If you set up the full repository, keep that environment active.

<details>
<summary>Install this task on its own</summary>

Use Python 3.10+ and replace the three placeholders with your OpenAI-compatible endpoint, key and model ID.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export OPENAI_BASE_URL="https://your-endpoint.example/v1"
export OPENAI_API_KEY="your-api-key"
export MODEL="your-model-id"
```

</details>

Use `python run.py list` to see all built-in configurations. Add `--dry-run` to a run command to preview it without calling the model.

## Compare Configurations

| `--config` | Private calendar | What carries over | Negotiation |
| :--- | :--- | :--- | :--- |
| `base` | Busy intervals | Previous round of dialogue | Free text |
| `cross_round` | Busy intervals | Shared state | Free text |
| `memory` | Free intervals | Shared state | Free text |
| `memory_format` | Free intervals | Shared state | JSON proposals and votes |
| `memory_protocol` | Free intervals | Shared state and phase | Three phases |

Use the same five calendars to compare free-form and phased negotiation. Set `--instance` to another scenario directory to change calendars. The default limit is five rounds.

```bash
python run.py --model "$MODEL" --config memory \
  --instance meeting/minutes_10/5days/4/1 --output runs/memory
python run.py --model "$MODEL" --config memory_protocol \
  --instance meeting/minutes_10/5days/4/1 --output runs/memory_protocol
python run.py compare runs/memory runs/memory_protocol
```

To compare another pair, change `--config` and `--output` together. Keep the model, inputs, generation settings, round limit and `--run-id` fixed, and vary one mechanism. `delta` reports the second configuration minus the first.

## Memory

In `base`, members see the previous round of dialogue. In `cross_round`, they see a shared record of the negotiation. [`SharedMemory.update`](scheduling/mechanisms.py#L102) uses the public dialogue to track pending proposals, rejected slots and the leader’s next instruction. Participants receive this state at the start of the next round.

The `memory` configuration keeps this record and calls [`preprocess`](scheduling/mechanisms.py#L39) before negotiation. Each agent uses the model to find free intervals in its own calendar. The code checks those intervals against that calendar and keeps them private. Add `--parallel` to run these calls concurrently.

<details>
<summary>Compare recent dialogue, shared state and calendar preprocessing</summary>

The second comparison reuses `runs/memory` from above.

```bash
for config in base cross_round; do
  python run.py --model "$MODEL" --config "$config" \
    --instance meeting/minutes_10/5days/4/1 --output "runs/$config"
done
python run.py compare runs/base runs/cross_round
python run.py compare runs/cross_round runs/memory
```

</details>

<details>
<summary>Custom memory · Keep the three newest proposals</summary>

Limit the `cross_round` candidate list to its three most recent entries while keeping all rejections.

**1. Register the policy.** Add this entry to `CONDITIONS` in [`scheduling/evaluation/conditions.py`](scheduling/evaluation/conditions.py#L21).

```python
Condition("scheduling", "shortlist", "shortlist", "free", "broadcast"),
```

**2. Limit the shared list.** In [`scheduling/framework.py`](scheduling/framework.py#L15), insert this block inside `if stateful:`, immediately after the call to `memory.update(...)`. The [`SharedMemory`](scheduling/mechanisms.py#L87) class keeps rejected slots separately.

```python
if config.memory == "shortlist":
    memory.candidates = memory.candidates[-3:]
```

**3. Compare both policies.** Reuse `runs/cross_round` from the memory comparison above. In `log.txt`, inspect `candidate_slots` inside `state` after each round.

```bash
python run.py --model "$MODEL" --config shortlist \
  --instance meeting/minutes_10/5days/4/1 --output runs/shortlist
python run.py compare runs/cross_round runs/shortlist
```

</details>

## Protocol

`memory_format` puts proposals and votes in the same JSON message. `memory_protocol` separates negotiation into three phases. [`member_prompt`](scheduling/mechanisms.py#L139) defines the reply format for each phase, and [`run_meeting`](scheduling/framework.py#L15) broadcasts each reply to the other four members.

| Phase | What happens |
| :--- | :--- |
| `DISCUSS` | Members rank broad time blocks and the group narrows the search. |
| `COLLECT` | Members propose 20-minute windows. The program removes duplicates and rejected slots. |
| `VOTE` | Each member returns one binary vote per candidate. [`ratified`](scheduling/scoring.py#L87) checks that all five voted yes for the slot reported by the leader. |

<details>
<summary>Compare free text, JSON and phased negotiation</summary>

Reuse the two runs from [Compare Configurations](#compare-configurations) and add `memory_format`.

```bash
python run.py --model "$MODEL" --config memory_format \
  --instance meeting/minutes_10/5days/4/1 --output runs/memory_format
python run.py compare runs/memory runs/memory_format
python run.py compare runs/memory_format runs/memory_protocol
```

</details>

<details>
<summary>Custom protocol · Order candidates by day and start time</summary>

Vote on the same proposals in chronological order. Reuse the calendars and `runs/memory_protocol` from the comparison above.

**1. Register the protocol.** Add this entry to `CONDITIONS` in [`scheduling/evaluation/conditions.py`](scheduling/evaluation/conditions.py#L21).

```python
Condition("scheduling", "earliest", "availability_and_state", "earliest", "broadcast"),
```

**2. Reuse the three phases.** Change the `phased` test in [`run_meeting`](scheduling/framework.py#L15) and both tests in [`member_prompt`](scheduling/mechanisms.py#L139), including the one inside `memory.public(...)`. In all three places, use `config.protocol in ('phased', 'earliest')`.

**3. Order the choices before voting.** In `run_meeting`, insert this block immediately after `memory.update(...)` inside `if stateful:`. The local `phase` still identifies the round that just finished.

```python
if config.protocol == "earliest" and phase == "COLLECT":
    memory.candidates.sort()
```

Each candidate is a tuple of day, start and end time. In `log.txt`, read `candidate_slots` after `COLLECT` to interpret the vote positions in the next round.

```bash
python run.py --model "$MODEL" --config earliest \
  --instance meeting/minutes_10/5days/4/1 --output runs/earliest
python run.py compare runs/memory_protocol runs/earliest
```

</details>

## Inspect the negotiation

For the repository’s Quick Start example, replace `runs/memory_protocol` with `runs/quickstart` below.

Each run creates a subdirectory under `--output`. Read `log.txt` one line per round. The `phase` field identifies the current step, `messages` contains the proposals or votes, and `state` records the shared state after the round.

```bash
python - <<'PY'
import json
from pathlib import Path

for path in sorted(Path("runs/memory_protocol").glob("*/meta.json")):
    meta = json.loads(path.read_bytes())
    for line in path.with_name("log.txt").read_text(encoding="utf-8").splitlines():
        step = json.loads(line)
        print(step["round"], step["phase"], step["messages"])
        if step["state"]:
            print("Candidates:", json.loads(step["state"])["candidate_slots"])
    print(meta["final_conclusion"], meta["evaluation"]["status"])
PY
```

In `meta.json`, `completed` tells you whether the group reached an agreement. Check `evaluation.status` to see what happened to the proposed time.

| Status | Meaning |
| :--- | :--- |
| `ok` | The agreed time works for all five calendars. |
| `no_consensus` | The group did not agree on a time. |
| `no_slot` | The conclusion did not yield a valid time window. |
| `mismatch` | The selected time conflicts with a calendar. |

<details>
<summary>Summarize runs and export CSV files</summary>

```bash
python run.py summarize runs
python summarize_results.py --logs-root runs \
  --output result/summary.csv --raw-output result/runs.csv
```

Open `result/summary.csv` for results by configuration and `result/runs.csv` for individual runs. The `file` column gives the path to each source record.

</details>
