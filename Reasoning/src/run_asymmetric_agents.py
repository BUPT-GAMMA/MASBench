from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from .evaluation import atomic_json, condition
from .evaluation.usage import VERSION
from .evaluation.generation import Generation, add_generation_arguments
from .evaluation.results import validate_record
from .evaluation.client import text_only, text_options

if "." in __package__:
    from ..api_key_loader import get_model_name
else:
    from api_key_loader import get_model_name
from typing import Literal, Optional

from .agents import OpenAIAgent
from .conversation import run_conversation, run_conversation_protocol
from .data_loader import ReasoningDataset
from .metrics import rescore_run, summarize_samples
from .framework import ReasoningFramework
from .datasets import split_path, SPLITS, DEFAULT_SPLIT


ConversationStyle = Literal["base", "protocol"]


def build_agent(name: str, model_key: str, generation: Generation) -> OpenAIAgent:
    return OpenAIAgent(name=name, model_key=model_key, generation=generation)


def main(
    num_samples: int = -1,
    seed: Optional[int] = 42,
    model_key: str = "gemini_flash",
    temperature: float | str | None = "auto",
    top_p: float | str | None = "auto",
    max_tokens: int | str | None = 4096,
    model_seed: int | None = None,
    max_rounds: int = 10,
    conversation_style: ConversationStyle = "base",
    resume: bool = False,
    dataset_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    instance: Optional[int] = None,
    run_id: str = "0",
    split: Optional[str] = None,
) -> None:
    config = condition("reasoning", conversation_style)
    if split and dataset_path:
        raise ValueError("Choose one built-in split or an external dataset")
    path = Path(dataset_path).resolve() if dataset_path else split_path(split or DEFAULT_SPLIT)
    loader = ReasoningDataset(path, seed=seed)
    dataset_version = loader.metadata["version"]
    digest = loader.metadata["sha256"]
    split = loader.metadata["split"]
    if num_samples != -1 and not 1 <= num_samples <= len(loader):
        raise ValueError("Sample without replacement: use -1 or 1..dataset size")
    if not len(loader) or max_rounds < 1:
        raise ValueError("Expected a nonempty dataset and positive budgets")
    if instance is not None:
        if num_samples != -1 or not 0 <= instance < len(loader):
            raise ValueError("Choose a valid zero-based --instance or --num-samples")
        indices = [instance]
    else:
        indices = (
            list(range(len(loader)))
            if num_samples == -1
            else loader.rng.sample(range(len(loader)), num_samples)
        )
    root = Path(output_dir) if output_dir else Path(__file__).resolve().parents[1]
    suffix = re.sub(r"[^\w.-]", "_", f"{model_key}_{config.name}_{path.stem}_{VERSION}")
    if instance is not None:
        suffix += f"_i{instance}"
    if str(run_id) != "0":
        suffix += "_r" + re.sub(r"[^\w.-]", "_", str(run_id))
    if dataset_version != "external":
        suffix += "_" + digest[:12]
    output = root / "results" / f"run_asymmetric_agents_results_{suffix}.json"
    log = root / "logs" / f"run_asymmetric_agents_{suffix}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    model = get_model_name(model_key)
    settings = dict(
        split=split,
        dataset_version=dataset_version,
        provider=os.getenv("MASBENCH_PROVIDER", "OPENAI"),
        generation=Generation.resolve(
            model, temperature=temperature, top_p=top_p, max_tokens=max_tokens, model_seed=model_seed
        ).describe(),
        max_rounds=max_rounds,
        visible_only=text_only(),
        logprobs=bool(text_options()),
    )
    run = dict(
        instance=instance,
        run_id=str(run_id),
        dataset_path=str(path),
        dataset_sha256=digest,
        model=model,
        model_key=model_key,
        conversation_style=config.name,
        seed=seed,
        num_samples_requested=num_samples,
        num_samples_actual=len(indices),
        measurement=VERSION,
        **settings,
    )
    saved = {}
    # Keep an incomplete result discoverable, but write only the new row after
    # each episode. Assemble the complete transcript file once at the end.
    parts = output.with_suffix(".parts")
    if not output.exists() and parts.exists():
        raise ValueError(
            "Orphaned checkpoint parts. Restore the run header or use another output directory."
        )
    if output.exists() and not resume:
        raise FileExistsError(f"{output} exists. Use --resume or another run ID/output directory.")
    if resume and output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        if len(prior["samples"]) < len(indices) and parts.exists():
            for part in sorted(parts.glob("*.row")):
                row = json.loads(part.read_text(encoding="utf-8"))
                if part.stem != str(row["sample_index"]):
                    raise ValueError("Checkpoint row and file index disagree")
                prior["samples"].append(row)
        prior = rescore_run(prior)
        if prior.get("dataset_sha256") != digest:
            raise ValueError("Checkpoint and dataset disagree (including private contexts)")
        if any(prior.get(k) != v for k, v in run.items() if k != "dataset_path"):
            raise ValueError("Checkpoint and run settings disagree")
        for row in prior["samples"]:
            i = row["sample_index"]
            if type(i) is not int or not 0 <= i < len(indices):
                raise ValueError("Invalid sample index")
            sample = loader.sample(index=indices[i])
            if (row["item_id"], row["question"], row["ground_truth_answer"], row["level"]) != (
                sample.item_id,
                sample.question,
                sample.answer,
                sample.level,
            ):
                raise ValueError("Checkpoint and dataset disagree")
            benchmark = row["benchmark"]
            if (
                benchmark["usage"]["version"] != VERSION
                or row["source_index"] != indices[i]
                or benchmark["instance_id"] != sample.item_id
                or benchmark["run_id"] != str(run_id)
                or benchmark["settings"] != settings
                or benchmark["condition"] != config.describe()
                or benchmark["model"] != model
                or benchmark["dataset"] != digest
            ):
                raise ValueError("Checkpoint contains a different instance or configuration")
            validate_record(benchmark)
            if benchmark["level"] != sample.benchmark_level or (
                sample.evaluation_group and benchmark["metadata"].get("source_level") != sample.level
            ):
                raise ValueError("Checkpoint and dataset disagree on evaluation group or source level")
            if any(
                benchmark["metadata"].get(key) != getattr(sample, key)
                or row.get(key) != getattr(sample, key)
                for key in (
                    "item_id",
                    "question_group",
                    "domain",
                    "evaluation_group",
                    "grouping_basis",
                    "source_item_id",
                )
            ):
                raise ValueError("Checkpoint and dataset disagree on item metadata")
            saved[i] = row

    if not output.exists():
        atomic_json(output, {**run, "samples": [], **summarize_samples([])})
    if len(saved) < len(indices):
        parts.mkdir(exist_ok=True)

    protocol = config.protocol == "message"
    play = run_conversation_protocol if protocol else run_conversation
    framework = ReasoningFramework(
        config, model, model_key, settings, digest, dataset_version, str(run_id)
    )
    with log.open("a" if resume and saved else "w", encoding="utf-8") as stream:
        for index, source_index in enumerate(indices):
            if index in saved:
                continue
            sample = loader.sample(index=source_index)
            row = framework.evaluate(sample, source_index, index, build_agent, dialogue=play)
            transcript, cost = row["transcript"], row["comm_tokens"]
            atomic_json(parts / f"{index}.row", row)
            saved[index] = row
            line = f"{index+1}/{len(indices)} id={sample.item_id} F1={row['f1_team']:.4f} Tok={cost}"
            print(line)
            print(line, *transcript, sep="\n", file=stream, flush=True)
    rows = [saved[i] for i in range(len(indices))]
    run.update(samples=rows, **summarize_samples(rows))
    atomic_json(output, run)
    # A crash after the atomic commit leaves a valid complete checkpoint.
    if parts.is_dir():
        for part in parts.glob("*.row"):
            if part.stem.isdecimal() and int(part.stem) in saved:
                part.unlink(missing_ok=True)
        if not any(parts.iterdir()):
            parts.rmdir()
    print(
        json.dumps(
            {
                k: run[k]
                for k in (
                    "num_samples_completed",
                    "num_unanswered",
                    "num_known_comm_tokens",
                    "score",
                    "average_comm_tokens",
                    "eff",
                )
            }
        )
    )
    print(f"Results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run an asymmetric Alice-Bob conversation on the released reasoning dataset.",
    )
    parser.add_argument(
        "--num-samples",
        "-n",
        type=int,
        default=-1,
        help="Number of samples to run. Use -1 to run the entire dataset sequentially by index (default).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling items. If omitted, uses 42 so results are reproducible.",
    )
    parser.add_argument(
        "--model-key",
        default="gemini_flash",
        help="Logical model key passed to api_key_loader.get_api/get_model_name (e.g. 'gemini_flash', 'gpt_4o_mini').",
    )
    add_generation_arguments(parser)
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=10,
        help="Maximum number of alternating turns between the two agents.",
    )
    parser.add_argument(
        "--chat-style",
        choices=["base", "protocol"],
        default="base",
        help="Conversation style between agents: 'base' for free-form, 'protocol' for a tagged MESSAGE block.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Optional custom two-view JSON file.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="If set, try to load existing results file and skip samples that have already been processed.",
    )

    parser.add_argument("--output-dir", help="Optional directory for results and logs")
    parser.add_argument(
        "--split",
        choices=SPLITS,
        help=f"reasoning split (default {DEFAULT_SPLIT})",
    )
    parser.add_argument("--instance", type=int, help="One zero-based source index")
    parser.add_argument("--run-id", default="0")
    args = parser.parse_args()
    main(
        num_samples=args.num_samples,
        seed=args.seed,
        model_key=args.model_key,
        temperature=args.temperature,
        top_p=args.top_p,
        model_seed=args.model_seed,
        max_tokens=args.max_tokens,
        max_rounds=args.max_rounds,
        conversation_style=args.chat_style,  # type: ignore[arg-type]
        resume=args.resume,
        dataset_path=args.dataset_path,
        instance=args.instance,
        run_id=args.run_id,
        split=args.split,
        output_dir=args.output_dir,
    )
