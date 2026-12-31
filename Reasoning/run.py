"""Run and compare Reasoning mechanisms from this directory."""

from pathlib import Path

if __package__:
    from .src.evaluation.cli import launch
else:
    from src.evaluation.cli import launch

if __package__:
    from .src.datasets import DEFAULT_SPLIT, SPLITS, read_dataset, split_path
    from .api_key_loader import get_model_name
else:
    from src.datasets import DEFAULT_SPLIT, SPLITS, read_dataset, split_path
    from api_key_loader import get_model_name


def options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--split", choices=SPLITS, help="Dataset split (default test)")
    group.add_argument("--dataset", type=Path, help="Custom two-view JSON file")
    index = parser.add_mutually_exclusive_group()
    index.add_argument("--instance", type=int, help="One zero-based row index")
    index.add_argument("--samples", type=int, help="Sample without replacement")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Row sampling seed")
    parser.add_argument("--run-id", default="0")
    parser.add_argument("--rounds", type=int, default=10, help="Maximum individual turns")


def command(args):
    path = args.dataset.resolve() if args.dataset else split_path(args.split or DEFAULT_SPLIT)
    if args.dry_run:
        _, info = read_dataset(path)
        n = info["instances"]
        if args.instance is not None and not 0 <= args.instance < n:
            raise ValueError(f"Expected a row index in 0..{n-1}")
        if args.samples is not None and not 1 <= args.samples <= n:
            raise ValueError(f"Expected 1..{n} samples")
        args.model = get_model_name(args.model)
    if args.samples is not None and args.samples < 1:
        raise ValueError("--samples must be positive")
    flags = [
        "-m",
        "src.run_asymmetric_agents",
        "--model-key",
        args.model,
        "--chat-style",
        args.config,
        "--seed",
        str(args.seed),
        "--max-rounds",
        str(args.rounds),
        "--output-dir",
        str(args.output),
        "--run-id",
        args.run_id,
    ]
    flags += ["--dataset-path", str(path)] if args.dataset else ["--split", args.split or DEFAULT_SPLIT]
    if args.instance is not None:
        flags += ["--instance", str(args.instance)]
    if args.samples is not None:
        flags += ["--num-samples", str(args.samples)]
    if args.resume:
        flags.append("--resume")
    return flags


if __name__ == "__main__":
    raise SystemExit(launch(Path(__file__).resolve().parent, options, command))
