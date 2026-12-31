<div align="center">

# MASBench · Reasoning

**Two agents, one question**

[Run](#compare-configurations) · [Protocol](#protocol) · [Results](#read-the-dialogue)

</div>

Alice and Bob each see a different set of passages. They take turns sharing clues until one of them submits a final answer or the turn limit is reached. The 300 questions are in [`data/reasoning/test.json`](data/reasoning/test.json).

<details>
<summary>Task illustration</summary>

<p align="center">
  <img src="assets/reasoning.png" width="290" alt="Alice and Bob combine clues from their private passages">
</p>

</details>

## Setup

Run all commands in `Reasoning/`. If you set up the full repository, keep that environment active.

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

| `--config` | What the agents exchange |
| :--- | :--- |
| `base` | Free-form dialogue followed by an answer in `<A>…</A>` |
| `protocol` | One public `MESSAGE` block per reply with tags for questions, facts and answers |

Use the same sampling seed to run both configurations on one question.

```bash
python run.py --model "$MODEL" --config base \
  --samples 1 --seed 42 --output runs/base
python run.py --model "$MODEL" --config protocol \
  --samples 1 --seed 42 --output runs/protocol
python run.py compare runs/base runs/protocol
```

Set `--samples` to the number of questions or omit it for all 300. `--rounds` limits individual turns, with 10 turns by default. Repeat an interrupted command with `--resume` to continue.

To compare another pair, change `--config` and `--output` together. Keep the model, inputs, generation settings, round limit and `--run-id` fixed, and vary one mechanism. `delta` reports the second configuration minus the first.

## Protocol

[`src/prompts.py`](src/prompts.py#L37) defines the prompt for each dialogue style. Alice and Bob receive the same question and different evidence. In `protocol`, agents ask for a missing detail with `<Q>`, return a fact with `<R>` and submit an answer with `<A>`.

In [`src/conversation.py`](src/conversation.py#L94), `public_parts` reads the public block. The partner receives the questions and facts. A valid answer ends the dialogue. To change the message tags, update both the prompt and the parser.

<details>
<summary>Custom protocol · Open with a fact and a question</summary>

Try a `fact_first` variant of `base`. Ask both agents to open with one fact and one question. This changes the prompt and keeps the free-text dialogue parser.

**1. Register the name.** Add this entry to `CONDITIONS` in [`src/evaluation/conditions.py`](src/evaluation/conditions.py#L21).

```python
Condition("reasoning", "fact_first", "dialogue", "fact_first", "partner"),
```

In [`src/run_asymmetric_agents.py`](src/run_asymmetric_agents.py#L29), add `"fact_first"` to both the `ConversationStyle` literal and the `choices` for `--chat-style`.

**2. Set the opening rule.** In [`src/framework.py`](src/framework.py#L24), import `Template` with `from string import Template`. Insert the following block just after the `template` assignment in `ReasoningFramework.evaluate`.

```python
if self.config.protocol == "fact_first":
    template = Template(
        template.template
        + "\nOn your first turn, share one relevant fact and ask one question."
    )
```

**3. Compare with free-form dialogue.** Reuse the `runs/base` output above and check the first two replies in `runs/fact_first/logs/`.

```bash
python run.py --model "$MODEL" --config fact_first \
  --samples 1 --seed 42 --output runs/fact_first
python run.py compare runs/base runs/fact_first
```

</details>

## Read the dialogue

For the repository’s Quick Start example, replace `runs/protocol` with `runs/quickstart` below.

Read the conversation in `runs/protocol/logs/`. The JSON file in `runs/protocol/results/` stores the question, each reply and the final answer in `samples`.

```bash
python - <<'PY'
import json
from pathlib import Path

for path in sorted(Path("runs/protocol/results").glob("run_*_results_*.json")):
    sample = json.loads(path.read_bytes())["samples"][0]
    print(sample["question"])
    for turn, reply in enumerate(sample["transcript"], 1):
        print(turn, reply)
    print("Answer:", sample["final_answer"])
PY
```

If `final_answer` is `null`, check the last entry in `transcript` for a missing or malformed answer tag.

<details>
<summary>Summarize runs and export CSV files</summary>

```bash
python run.py summarize runs
python summarize_results.py --logs-root runs \
  --output result/summary.csv --raw-output result/runs.csv
```

Open `result/summary.csv` for results by configuration and `result/runs.csv` for individual runs. The `file` column gives the path to each source record.

</details>

## Data source and license

The dataset in [`data/reasoning/test.json`](data/reasoning/test.json) follows the multi-hop format of [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018). Its questions, reference answers and passages are synthetic and drafted by an LLM. The dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is not an official HotpotQA release. See the [notice](data/reasoning/NOTICE) for details. The source code is licensed under [MIT](LICENSE).
