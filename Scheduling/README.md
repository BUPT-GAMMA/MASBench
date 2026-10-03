<div align="center">

# MASBench · Scheduling

**Private calendars. Shared constraints. A meeting everyone can attend.**

[Main README](../README.md) · [Reasoning](../Reasoning/README.md) · [Game](../Game/README.md)

</div>

<p align="center">
  <img src="../docs/assets/scheduling.png" alt="Scheduling task: agents with private calendars exchange proposals and votes to agree on a meeting window" width="370">
</p>

## Task and Data

Five agents negotiate a continuous **20-minute meeting** while each sees only its own calendar. Calendars span five days at 10-minute granularity. The task compares **memory** and **protocol** settings.

The release includes **200 scenarios** in `meeting/minutes_10/5days/`:

| Split | Feasible meeting windows | Scenarios |
| :--- | :--- | ---: |
| Simple | 4 or 5 | 100 |
| Complex | 2 or 3 | 100 |

A scenario directory, such as `meeting/minutes_10/5days/4/1/`, contains member schedules, metadata, and the reference solutions in `task_plans`. JSON files are sufficient for evaluation; Excel copies are optional.

Original scenario data and source code are licensed under [MIT](../LICENSE). Copyright (c) 2026 Qizhi Chu.

## Setup

Activate the shared environment from the [main installation guide](../README.md#1-install). From the repository root:

```bash
cd Scheduling
cp .env.example .env
```

Edit `.env`:

```dotenv
QWEN_OPENAI_API_KEY=your_api_key
QWEN_OPENAI_BASE=https://your-openai-compatible-endpoint/v1
```

`--provider qwen` selects the `QWEN_*` variables. Use `--provider api_yi` for `API_YI_*`, or another prefix supported by your configuration. Environment variables override `.env`. All commands below run inside `Scheduling/`.

## Run One Scenario

Start with a short free-form run without memory initialization:

```bash
python simulate_meeting_qwen.py \
  --scenario-dir meeting/minutes_10/5days/4/1 \
  --model qwen-plus \
  --provider qwen \
  --t 20 \
  --max-rounds 2 \
  --memory false \
  --protocol false \
  --thinking false \
  --max-tokens 1024
```

`--thinking false` disables extended thinking for this smoke test; `--max-tokens 1024` caps each response. These Qwen-runner options are optional: omitting them preserves the original experiment behavior.

Outputs are stored under `logs/meeting/<timestamp>_<model>/`:

- `log.txt`: agent dialogue and leader decisions.
- `meta.json`: configuration, token usage, completion status, and reference evaluation.

Check `evaluation.status` in `meta.json`: `ok` indicates that the selected time matches a reference solution. `completed` only records the leader's declaration and does not by itself establish correctness. A run can execute correctly but fail to find a feasible slot within a short budget.

## Compare Mechanisms

| Setting | Flags |
| :--- | :--- |
| Base | `--memory false --protocol false` |
| Memory | `--memory true --protocol false` |
| Memory + Protocol | `--memory true --protocol true` |

For example, run memory and protocol with a larger budget:

```bash
python simulate_meeting_qwen.py \
  --scenario-dir meeting/minutes_10/5days/4/1 \
  --model qwen-plus --provider qwen \
  --t 20 --max-rounds 5 \
  --memory true --protocol true --mode serial
```

Memory initialization makes additional calls for each agent and day. `--mode serial` lowers initialization concurrency; `--mode parallel` can be faster if your provider permits it. The mode flag controls memory initialization.

Use the corresponding script for each model family:

| Model family | Script |
| :--- | :--- |
| Qwen | `simulate_meeting_qwen.py` |
| DeepSeek | `simulate_meeting_deepseek.py` |
| Gemini | `simulate_meeting_gemini.py` |
| GPT | `simulate_meeting_gpt.py` |

Each script accepts `--model` and `--provider`. Model availability and parameter support depend on the endpoint.

<details>
<summary>Batch experiments with tmux</summary>

Edit the model/provider mappings in `run_meeting.sh` to match your available models and credential prefixes, then run:

```bash
bash run_meeting.sh meeting/minutes_10/5days/4/1 meeting no all
```

The last argument selects `single` (memory only) or `all` (all three settings). The script needs `tmux`. `bash run_all.sh` schedules the predefined scenario list using `at`/`atd`.

</details>

## Summarize Results

```bash
python summarize_results.py \
  --logs-root logs/meeting \
  --output result/meeting_summary.csv \
  --raw-output result/meeting_runs.csv
```

Keep smoke-test outputs separate from full experiment logs when computing benchmark scores.

## Generate New Scenarios

Generation is optional; the released scenarios are ready to use. Write new data to a separate directory:

```bash
python data_generation/bulk_generate_minutes_generator.py \
  --days 5 --minutes-unit 10 --num-agents 5 \
  --meeting-duration 20 --delete-candidates --candidate-num 4 \
  --target-count 10 --output-dir generated_scenarios \
  --no-excel --seed 42
```

This writes scenarios below:

```text
generated_scenarios/meeting/minutes_10/5days/4/
```

Change `--candidate-num` to control the number of feasible windows. Omit `--no-excel` to export Excel files using the dependencies included in the shared requirements. Run the generator with `--help` for additional controls.
