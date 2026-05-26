# Asymmetric MAS Time Scheduling Benchmark

This directory is a minimal release for the meeting-scheduling task. It contains scripts for generating scenarios, running LLM negotiation experiments, and summarizing results.

Run commands from this directory:

```bash
cd time
```

## Environment

Use the existing `llm-mas-bench` environment. No separate Python environment is required for this directory.

```bash
conda activate llm-mas-bench
```

`run_meeting.sh` also needs `tmux`. `run_all.sh` needs `at`/`atd`.

## API Keys

Create a local file named `.env` under `time_new/`. Do not commit it.

The API keys do not need to be the same as the authors' keys. Use your own OpenAI-compatible keys and base URLs. The provider names below are only labels used by the scripts to decide which pair of environment variables to read.

```bash
QWEN_OPENAI_API_KEY=your_key_here
QWEN_OPENAI_BASE=https://your-openai-compatible-endpoint/v1

API_YI_OPENAI_API_KEY=your_key_here
API_YI_OPENAI_BASE=https://your-openai-compatible-endpoint/v1

SUNAPI_OPENAI_API_KEY=your_key_here
SUNAPI_OPENAI_BASE=https://your-openai-compatible-endpoint/v1
```

Provider names map to these prefixes:

- `qwen`, `dashscope`, `aliyun`, `QWEN` -> `QWEN_*`
- `api_yi`, `apiyi`, `api-yi`, `API_YI` -> `API_YI_*`
- `sunapi`, `sun_api`, `sun-api`, `SUNAPI` -> `SUNAPI_*`

When running an experiment, pass the matching provider name with `--provider`. For example, `--provider qwen` reads `QWEN_OPENAI_API_KEY` and `QWEN_OPENAI_BASE`; `--provider API_YI` reads `API_YI_OPENAI_API_KEY` and `API_YI_OPENAI_BASE`.

You only need to fill in the provider entries that you actually use. Environment variables with the same names also work and take priority over `.env`.

## Data Location

Generated data is written under:

```text
meeting/minutes_<minutes_unit>/<days>days/<candidate_num>/<scenario_id>/
```

For example:

```text
meeting/minutes_10/5days/4/1/
```

Each scenario directory contains:

- `Member*_original_schedule.json`
- `Member*_final_schedule.json`
- `Member*_info.json`
- `statistics.json`
- `task_plans`

The repository does not include generated data by default.

## Generate Data

Recommended batch generator:

```bash
python3 data_generation/bulk_generate_minutes_generator.py \
  --days 5 \
  --minutes-unit 10 \
  --num-agents 5 \
  --meeting-duration 20 \
  --delete-candidates \
  --candidate-num 4 \
  --target-count 10 \
  --no-excel \
  --seed 42
```

This creates 10 scenarios like:

```text
meeting/minutes_10/5days/4/1
...
meeting/minutes_10/5days/4/10
```

Common generation parameters:

| Parameter | Meaning |
| --- | --- |
| `--days` | Number of days in each schedule. |
| `--minutes-unit` | Time-slot size in minutes. Must divide 60, e.g. `5`, `10`, `15`, `30`. |
| `--num-agents` | Number of agents/members. |
| `--meeting-duration` | Required meeting length in minutes. |
| `--candidate-num` | Desired number of feasible meeting solutions. This also appears in the output path. |
| `--target-count` | Number of scenarios to keep. |
| `--delete-candidates` | Edit schedules so each kept scenario has exactly `candidate-num` solutions. |
| `--busy-ratios` | Candidate busy ratios, comma-separated, e.g. `0.85,0.8,0.75`. |
| `--free-ratio-target` | How aggressively busy slots are removed inside target tag windows. |
| `--free-ratio-other` | How aggressively busy slots are removed outside target tag windows. |
| `--target-day` | Fix the shared target day, e.g. `1`; default is random. |
| `--target-segment` | Fix target segment: `morning`, `afternoon`, or `evening`; default is random. |
| `--seed` | Random seed. |
| `--output-dir` | Output root. Default is the current `time_new/` directory. |
| `--no-excel` | Save JSON only. Omit this flag if Excel files are needed. |

For one scenario, use:

```bash
python3 data_generation/tagged_data_generator.py \
  --days 5 \
  --minutes-unit 10 \
  --num-agents 5 \
  --meeting-duration 20 \
  --delete-candidates \
  --candidate-num 4 \
  --no-excel \
  --seed 42
```

## Run Experiments

Run one model directly:

```bash
python3 simulate_meeting_qwen.py \
  --scenario-dir meeting/minutes_10/5days/4/1 \
  --t 20 \
  --max-rounds 5 \
  --conversion 1 \
  --model qwen-plus-2025-09-11 \
  --provider qwen \
  --memory true \
  --protocol false
```

Run all configured models with tmux:

```bash
bash run_meeting.sh meeting/minutes_10/5days/4/1 meeting no
```

`run_meeting.sh` usage:

```text
bash run_meeting.sh <SCENARIO_DIR> [SESSION_PREFIX] [ATTACH_MODE:auto|yes|no] [SETTING_MODE:single|all]
```

- `single` runs `memory=true, protocol=false` for each model. This is the default.
- `all` runs three settings: `memory=false/protocol=false`, `memory=true/protocol=false`, and `memory=true/protocol=true`.

Example:

```bash
bash run_meeting.sh meeting/minutes_10/5days/4/1 meeting no all
```

Run the predefined batch list after generating scenarios `1..10`:

```bash
bash run_all.sh
```

Experiment logs are written under:

```text
logs/meeting/
```

## Summarize Results

After experiments finish:

```bash
python3 summarize_results.py \
  --logs-root logs/meeting \
  --output result/meeting_summary.csv \
  --raw-output result/meeting_runs.csv
```

Summary files are written under `result/`.
