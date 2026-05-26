# Asymmetric MAS Benchmark: Embodied Grid-World

This repository contains the embodied grid-world benchmark used to evaluate
communication, memory, routing, and protocol mechanisms for multi-agent
resource-coordination tasks.

The public release is intentionally small: it keeps the runnable benchmark,
the mechanism extension interface, our `stable_fair` reference method,
selected maps, and token-aware aggregation. Raw logs, generated figures,
intermediate map selection files, and local planning notes are excluded.

## Setup

```bash
conda env create -f environment.yml
conda activate llm-mas-bench
cp .env.example .env
```

Edit `.env` with your provider credentials. OpenAI-compatible providers use:

```bash
<PROVIDER>_OPENAI_API_KEY=...
<PROVIDER>_OPENAI_BASE=...
```

For example, `QWEN_OPENAI_API_KEY` and `QWEN_OPENAI_BASE` are used when
`--provider QWEN` is passed to `eval.py`.

## Run One Map

Run all six `stable_fair` settings on one map:

```bash
bash run_evaluation_stable_fair.sh \
  custom_map/15x15_comm_v2.json \
  QWEN \
  qwen-plus
```

The settings are:

- `base`
- `memory_only`
- `all_random`
- `gate_llm`
- `protocol_all_random`
- `protocol_gate_llm`

To run only selected settings:

```bash
SETTINGS=base,protocol_gate_llm \
bash run_evaluation_stable_fair.sh custom_map/15x15_comm_v2.json QWEN qwen-plus
```

## Run Multiple Models Or Maps

Run one map across provider/model pairs:

```bash
MODEL_PROVIDER_PAIRS="QWEN:qwen-plus API_YI:gemini-2.5-flash-lite" \
bash run_all_model_stable_fair.sh custom_map/15x15_comm_v2.json
```

Run multiple maps explicitly:

```bash
MODEL_PROVIDER_PAIRS="QWEN:qwen-plus" \
bash run_all_stable_fair.sh \
  custom_map/15x15_comm_v2.json \
  custom_map/18x18_comm_v1.json
```

By default, batch runs execute immediately. Set `USE_AT=1` to submit jobs with
the system `at` scheduler.

## Aggregate Results

Scan log directories and write the by-map summary plus final model/setting
pivot table:

```bash
python summarize_results.py \
  --scan .preset_logs \
  --mid-csv analysis/summary_by_map_model_with_tokens.csv \
  --final-out analysis/model_base_mode_table_with_tokens.csv
```

To also write map-size-specific outputs:

```bash
python summarize_results.py \
  --scan .preset_logs \
  --split-map-size
```

Split outputs are written to `results/by_map_size_with_tokens/` by default.

## Replay Logs

View a run with the richer terminal replay:

```bash
python replay_interactive_latex.py .preset_logs/<run_dir>
```

Use the right and left arrow keys to move between rounds. Add `--show-views`
to include per-agent local observations when available.

Render the same replay as an MP4:

```bash
python replay_interactive_latex.py .preset_logs/<run_dir> \
  --export-video \
  --video-file results/replays/example.mp4 \
  --fps 2
```

For prompt/response inspection by agent:

```bash
python analysis_response.py --log .preset_logs/<run_dir>/agent_log_<timestamp>.json
```

## Implement Your Method

Mechanisms are extension points. To add a method, create a new file under
`masbench/mechanisms/` and implement the three interfaces from
`masbench/mechanisms/base.py`:

- `MemoryMechanism`
- `RoutingMechanism`
- `ProtocolMechanism`

Then register one or more presets in `masbench/mechanisms/registry.py`:

```python
register_preset(
    name="my_method",
    memory_cls=MyMemoryMechanism,
    routing_cls=MyRoutingMechanism,
    protocol_cls=MyProtocolMechanism,
    config_factory=my_method_config_factory,
)
```

Run the benchmark with:

```bash
MECHANISM_PRESET=my_method python eval.py --provider QWEN --model qwen-plus
```

Our reference implementation is `masbench/mechanisms/stable_fair.py`; its
registered presets are `stable_fair_memory_only`, `stable_fair_all_random`,
`stable_fair_gate_llm`, `stable_fair_protocol_all_random`, and
`stable_fair_protocol_gate_llm`.

## Maps

Maps live in `custom_map/`. Each map has a `.txt` authoring format and a `.json`
runtime format. The conversion helpers are:

```bash
python custom_map/convert_round_1.py -i custom_map/example.txt -o custom_map/example.txt
python custom_map/convert_round_2.py -i custom_map/example.txt -o custom_map/example.json
```

## Repository Layout

- `eval.py`: single-run benchmark entry point
- `masbench/`: environment, task, mechanism, logging, and token utilities
- `framework/`: LLM wrapper and agent framework code
- `custom_map/`: selected maps and map conversion helpers
- `masbench/mechanisms/base.py`: extension interfaces
- `masbench/mechanisms/registry.py`: preset registry
- `masbench/mechanisms/stable_fair.py`: reference method implementation
- `summarize_results.py`: end-to-end result summarizer
- `replay_log.py`: round-by-round log replay and animation export
- `replay_interactive_latex.py`: richer run replay and MP4 export
- `analysis_response.py`: prompt/response viewer for agent logs

Generated logs and local artifacts are ignored by Git.
