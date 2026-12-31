<div align="center">

# MASBench

**A Mechanism-Centric Benchmark for LLM-Based Multi-Agent Collaboration**

[Overview](#overview) · [Quick Start](#quick-start) · [Reasoning](Reasoning/README.md) · [Scheduling](Scheduling/README.md) · [Game](Game/README.md)

</div>

<p align="center">
  <img src="docs/assets/framework.png" width="100%" alt="Teams combine evidence, negotiate a meeting time and coordinate deliveries">
</p>

## Overview

**MASBench** evaluates how LLM agents collaborate when each sees only part of the information. It includes 600 instances across three tasks. Change one mechanism at a time to compare team performance and communication, then inspect the agents’ interactions.

| Task | Collaboration challenge | Mechanisms | Data |
| :--- | :--- | :--- | :--- |
| [**Reasoning**](Reasoning/README.md) | Two agents combine evidence from separate passages to answer one question. | [Protocol](Reasoning/README.md#protocol) | 300 questions |
| [**Scheduling**](Scheduling/README.md) | Five agents find a shared 20-minute window across private calendars. | [Memory](Scheduling/README.md#memory) · [Protocol](Scheduling/README.md#protocol) | 200 scenarios |
| [**Game**](Game/README.md) | Agents use local views to find resources and coordinate deliveries to warehouses. | [Memory](Game/README.md#memory) · [Routing](Game/README.md#routing) · [Protocol](Game/README.md#protocol) | 100 maps |

**Memory** determines what agents retain across rounds. **Protocol** defines how they exchange information and reach decisions. **Routing** determines when to send a message and who receives it.

## Quick Start

From the repository root, install the dependencies with Python 3.10+ and set your OpenAI-compatible endpoint, API key and model ID.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export OPENAI_BASE_URL="https://your-endpoint.example/v1"
export OPENAI_API_KEY="your-api-key"
export MODEL="your-model-id"
```

Run any of these examples from the repository root.

```bash
(cd Reasoning && python run.py --model "$MODEL" --config protocol \
  --samples 1 --run-id demo --output runs/quickstart)

(cd Scheduling && python run.py --model "$MODEL" --config cross_round \
  --instance meeting/minutes_10/5days/4/1 --run-id demo --output runs/quickstart)

(cd Game && python run.py --model "$MODEL" --config memory_random \
  --instance custom_map/15x15_v1.json --rounds 7 --seed 7 --output runs/quickstart)
```

## Results

In the task directory, run `python run.py summarize runs/quickstart` to see the result. Use the task guides to [read a dialogue](Reasoning/README.md#read-the-dialogue), [trace proposals and votes](Scheduling/README.md#inspect-the-negotiation) or [replay a game](Game/README.md#inspect-and-replay-a-run).

All three tasks report message tokens separately from total API usage and use `cl100k_base` when API counts are unavailable for the message body.

## Data Sources and Licensing

The Reasoning dataset follows the multi-hop format of [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018). An LLM drafts the questions, reference answers and passages for fictional scenarios, with evidence split between two agents. The dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [dataset notice](Reasoning/data/reasoning/NOTICE) for details.

Original code, documentation, Scheduling data, Game maps and figures are licensed under [MIT](LICENSE). The Reasoning dataset is excluded from this MIT grant.
