# Asymmetric MAS Reasoning Benchmark

This directory contains the released reasoning dataset and the scripts for running asymmetric two-agent reasoning experiments.

Run commands from this directory:

```bash
cd reasoning
```

## Environment

Use the existing `llm-mas-bench` environment.

```bash
conda activate llm-mas-bench
```

`run_model.sh` also needs `tmux`.

## Data

The released dataset is:

```text
reasoning.json
```

It contains 300 asymmetric QA samples. Each sample has a question, answer, per-agent context, per-agent supporting facts, and metadata. The experiment code reads this file by default.

## API Keys

Create a local `.env` file under `reasoning/`. Do not commit it.

```bash
cp .env.example .env
```

Fill in your own OpenAI-compatible endpoint:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
```

The keys do not need to match the authors' keys. If your endpoint uses different model names, set optional model-name overrides in `.env`, such as `GEMINI_FLASH_MODEL` or `QWEN_PLUS_MODEL`.

## Run Experiments

Run one setting directly:

```bash
python3 -m src.run_asymmetric_agents \
  --model-key gemini_flash \
  --chat-style protocol \
  --mode context \
  --num-samples 10 \
  --max-rounds 10 \
  --max-tokens 4096 \
  --seed 42
```

`--chat-style` can be `base` or `protocol`. `--mode context` gives each agent its full private context; `--mode support` gives only its supporting facts.

Run both `base` and `protocol` in tmux:

```bash
bash run_model.sh gemini_flash --num-samples 10
```

Use `--num-samples -1` to run the full dataset. Results and logs are written to:

```text
results/
logs/
```

## Analyze Results

Analyze the first-answer stopping scenario for a protocol run:

```bash
python3 script/analyze_first_answer_protocol.py \
  --input results/run_asymmetric_agents_results_gemini_flash_protocol.json \
  --output results/first_answer_eval_protocol.json
```

Analyze answer lengths from a log file:

```bash
python3 script/analyze_answer_tokens.py \
  --log logs/run_asymmetric_agents_gemini_flash_protocol.log \
  --output results/answer_token_stats.json
```

Analyze token statistics for dataset supporting facts:

```bash
python3 script/analyze_support_facts_tokens.py \
  --data reasoning.json \
  --output results/support_facts_token_stats.json
```
