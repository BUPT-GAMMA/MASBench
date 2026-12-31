<div align="center">

# MASBench · Game

**Coordinate resource collection and delivery**

[Run](#compare-configurations) · [Memory](#memory) · [Routing](#routing) · [Protocol](#protocol) · [Results](#inspect-and-replay-a-run)

</div>

Each agent sees a small part of the map. Together, agents locate resources and deliver them to warehouses with limited capacity. Choose one of the 100 JSON maps in [`custom_map/`](custom_map/) with `--instance`.

<details>
<summary>Task illustration</summary>

<p align="center">
  <img src="assets/game.png" width="290" alt="Agents share locations and coordinate delivery">
</p>

</details>

## Setup

Run all commands in `Game/`. If you set up the full repository, keep that environment active.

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

| `--config` | Map memory | Recipient | Message |
| :--- | :--- | :--- | :--- |
| `base` | Off | None | Off |
| `memory` | On | None | Off |
| `memory_random` | On | Random teammate | Free text |
| `memory_gate` | On | Model decides whether to send and whom to contact | Free text |
| `memory_random_protocol` | On | Random teammate | Structured |
| `memory_gate_protocol` | On | Model decides whether to send and whom to contact | Structured |

Each sender can contact at most one teammate per round. Structured messages combine the sender’s state, observations and message text.

Compare the two routing policies on the same map. This example runs seven rounds. Omit `--rounds 7` for the default 50 rounds.

```bash
python run.py --model "$MODEL" --config memory_random \
  --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output runs/memory_random
python run.py --model "$MODEL" --config memory_gate \
  --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output runs/memory_gate
python run.py compare runs/memory_random runs/memory_gate
```

To compare another pair, change `--config` and `--output` together. Keep the model, inputs, generation settings, round limit and `--seed` fixed, and vary one mechanism. `delta` reports the second configuration minus the first.

The [mechanism interfaces](masbench/mechanisms/base.py) define how an agent remembers, chooses a recipient and writes a message. The [registry](masbench/mechanisms/registry.py#L187) combines these three implementations for each [configuration](framework/evaluation/conditions.py#L23).

## Memory

Both `base` and `memory` disable messaging. In `base`, agents use their current view without reading or updating a map from previous rounds.

[`StableFairMemoryMechanism`](masbench/mechanisms/stable_fair.py#L1611) tracks resources and warehouses in the [agent’s `known_map`](masbench/agent.py#L1889). Local observations and incoming reports can update a location. By default, the agent removes entries more than eight rounds after their last update. [`build_action_context`](masbench/mechanisms/stable_fair.py#L2311) supplies the remembered locations when the agent chooses an action.

<details>
<summary>Compare runs with and without map memory</summary>

```bash
for config in base memory; do
  python run.py --model "$MODEL" --config "$config" \
    --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output "runs/$config"
done
python run.py compare runs/base runs/memory
```

</details>

<details>
<summary>Custom memory · Expire map entries sooner</summary>

Try a `short_map` configuration that drops a location once its last update is more than two rounds old. Both `memory` and `short_map` keep messaging off.

**1. Register the configuration.** Add this entry to `CONDITIONS` in [`framework/evaluation/conditions.py`](framework/evaluation/conditions.py#L23).

```python
Condition("game", "short_map", "short_map", "free", "off", "stable_fair_short_map"),
```

**2. Change the retention period.** In [`masbench/mechanisms/registry.py`](masbench/mechanisms/registry.py#L187), define this function above `ensure_default_presets_registered`. It reuses the settings for `memory`.

```python
def short_map_config(raw):
    build = get_preset("stable_fair_memory_only").config_factory
    return build({**raw, "kb_ttl_rounds": 2})
```

Inside `ensure_default_presets_registered`, replace the `config_factory` argument of `register_preset` with this line.

```python
config_factory=short_map_config if spec.memory == "short_map" else factory,
```

**3. Compare retention periods.** Reuse `runs/memory` from the memory comparison above. Check `kb_ttl_rounds` in `meta_log.json` and follow a location in `memory_log_*.json` after it leaves the agent’s view.

```bash
python run.py --model "$MODEL" --config short_map \
  --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output runs/short_map
python run.py compare runs/memory runs/short_map
```

</details>

## Routing

[`StableFairRoutingMechanism.select_targets`](masbench/mechanisms/stable_fair.py#L2358) receives the eligible teammates for this round. `memory_random` samples one of them using the seed, round and sender. In `memory_gate`, the [routing policy](masbench/mechanisms/stable_fair.py#L4555) first asks the model to decide whether to send (`SEND`). A `yes` triggers a second call to select one teammate (`TO`).

<details>
<summary>Custom routing · Rotate through teammates</summary>

Create `memory_cycle` to rotate through eligible teammates in name order. Keep the map memory and free-text protocol from `memory_random`.

**1. Register a configuration.** Add this entry to `CONDITIONS` in [`framework/evaluation/conditions.py`](framework/evaluation/conditions.py#L23).

```python
Condition("game", "memory_cycle", "map", "free", "cycle", "stable_fair_cycle"),
```

**2. Select a recipient.** Create `masbench/mechanisms/cycle.py` using the [routing interface](masbench/mechanisms/base.py). Inherit the [existing routing class](masbench/mechanisms/stable_fair.py#L2345) to reuse its recipient context. Return an empty decision if no teammate is available.

```python
from .stable_fair import StableFairRoutingMechanism
from .types import RoutingDecision


class CycleRouting(StableFairRoutingMechanism):
    async def select_targets(self, ctx, candidates, memory_ctx):
        names = sorted({
            c.agent_name for c in candidates
            if c.agent_name and c.agent_name != ctx.agent_name
        })
        if self.disable_send or not names:
            return RoutingDecision()
        target = names[ctx.round_num % len(names)]
        meta = self._candidate_metadata(ctx, names)
        meta["route_strategy"] = "cycle"
        return self._addressed_message(target, meta)
```

**3. Connect the policy.** In [`masbench/mechanisms/registry.py`](masbench/mechanisms/registry.py#L187), add `from .cycle import CycleRouting` to the imports. Inside `ensure_default_presets_registered`, replace the `routing_cls` argument of `register_preset` with this line.

```python
routing_cls=CycleRouting if spec.routing == "cycle" else StableFairRoutingMechanism,
```

In [`framework/evaluation/results.py`](framework/evaluation/results.py#L258), add `"cycle": 1` beside `"random": 1` in the `expected` mapping inside `validate_record`. This tells the result reader to expect one recipient per sent message.

**4. Compare with random routing.** Reuse the `runs/memory_random` result from above. Check `recipients` in the game log to see the new policy in action.

```bash
python run.py --model "$MODEL" --config memory_cycle \
  --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output runs/memory_cycle
python run.py compare runs/memory_random runs/memory_cycle
```

</details>

## Protocol

Compare `memory_random` with `memory_random_protocol` to keep the recipient policy fixed. [`StableFairProtocolMechanism.compose`](masbench/mechanisms/stable_fair.py#L5274) sends free text in the first configuration. In the second, the program assembles the message from three fields.

| Field | Contents |
| :--- | :--- |
| `STATE` | The sender’s position, load, goal and intended action |
| `OBS_*` | Available observations about resources or warehouses |
| `MSG` | The model’s message to the selected teammate |

On the receiving side, [`parse_incoming`](masbench/mechanisms/stable_fair.py#L10807) extracts the message and the facts that memory can use.

<details>
<summary>Compare free text and structured messages for both routing policies</summary>

Reuse both free-text runs from [Compare Configurations](#compare-configurations).

```bash
for config in memory_random_protocol memory_gate_protocol; do
  python run.py --model "$MODEL" --config "$config" \
    --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output "runs/$config"
done
python run.py compare runs/memory_random runs/memory_random_protocol
python run.py compare runs/memory_gate runs/memory_gate_protocol
```

</details>

<details>
<summary>Custom protocol · Ask about a resource or warehouse</summary>

Create `memory_request` to ask a teammate for one missing detail. Reuse the map memory, random routing and free-text parser from `memory_random`.

**1. Register the protocol.** Add this entry to `CONDITIONS` in [`framework/evaluation/conditions.py`](framework/evaluation/conditions.py#L23).

```python
Condition("game", "memory_request", "map", "request", "random", "stable_fair_request"),
```

**2. Set the message instruction.** Create `masbench/mechanisms/request.py`. Extend the prompt for a randomly selected recipient and keep the one-line output format.

```python
from .stable_fair import StableFairProtocolMechanism


class RequestProtocol(StableFairProtocolMechanism):
    def _build_original_random_target_prompt(self, obs, target_name, target_info=None):
        prompt = super()._build_original_random_target_prompt(
            obs, target_name, target_info
        )
        rule = "Ask one specific question about a resource or warehouse."
        marker = "Output EXACTLY one line:"
        return prompt.replace(marker, rule + "\n" + marker, 1)
```

**3. Connect the protocol.** In [`masbench/mechanisms/registry.py`](masbench/mechanisms/registry.py#L187), add `from .request import RequestProtocol` to the imports. Inside `ensure_default_presets_registered`, replace the `protocol_cls` argument of `register_preset` with this line.

```python
protocol_cls=RequestProtocol if spec.protocol == "request" else StableFairProtocolMechanism,
```

**4. Compare the messages.** Reuse `runs/memory_random` from above. Look at `messages` in `game_log_*.json` to see which questions the agents actually asked.

```bash
python run.py --model "$MODEL" --config memory_request \
  --instance custom_map/15x15_v1.json --seed 42 --rounds 7 --output runs/memory_request
python run.py compare runs/memory_random runs/memory_request
```

</details>

## Inspect and replay a run

For the repository’s Quick Start example, replace `runs/memory_gate` with `runs/quickstart` below.

Each run gets a subdirectory under `--output`. For a quick look at the most recent `memory_gate` run, start the terminal replay.

```bash
python replay_interactive_latex.py runs/memory_gate --show-views
```

Use ← and → to step through rounds, `A` to toggle local views, `M` to toggle messages and `Q` to quit. To replay a particular run, pass its subdirectory instead of `runs/memory_gate`.

| File | What to look for |
| :--- | :--- |
| `game_log_*.json` | Positions, loads, messages and cumulative score at each round |
| `agent_log_*.json` | Each agent’s view, prompt, reply and action |
| `memory_log_*.json` | Memory snapshots by round and agent |
| `meta_log.json` | Map, active mechanisms and run settings |
| `benchmark_*.json` | Final result and deliveries by agent in `metadata.delivered_units` |

To find out when the score changed and who sent a message, inspect the round records directly.

```bash
python - <<'PY'
import json
from pathlib import Path

logs = Path("runs/memory_gate").glob("*/game_log_*.json")
path = max(logs, key=lambda p: p.stat().st_mtime)
for step in json.loads(path.read_bytes()):
    print("Round", step["round"], "score", step["score"])
    for msg in step["messages"]:
        print(msg["agent_name"], "->", msg["recipients"], msg["message"])
PY
```

<details>
<summary>Summarize runs and export CSV files</summary>

```bash
python run.py summarize runs
python summarize_results.py --logs-root runs \
  --output result/summary.csv --raw-output result/runs.csv
```

Open `result/summary.csv` for results by configuration and `result/runs.csv` for individual runs. The `file` column gives the path to each source record.

</details>
