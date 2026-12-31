"""Run and compare Game mechanisms from this directory."""

from pathlib import Path

if __package__:
    from .framework.evaluation.cli import launch
else:
    from framework.evaluation.cli import launch


def options(parser):
    parser.add_argument("--instance", type=Path, required=True, help="One map JSON file")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument(
        "--seed", type=int, default=42, help="Environment and routing seed, also the replicate ID"
    )


def command(args):
    path = args.instance.resolve()
    if not path.is_file():
        raise ValueError(f"No map at {path}")
    if args.dry_run:
        import json

        doc = json.loads(path.read_bytes())
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("map"), dict)
            or not doc["map"].get("agents")
        ):
            raise ValueError("Expected a Game map with agent start locations")
    return [
        "eval.py",
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--config",
        args.config,
        "--map",
        str(path),
        "--max_round",
        str(args.rounds),
        "--seed",
        str(args.seed),
        "--output",
        str(args.output),
    ]


if __name__ == "__main__":
    raise SystemExit(launch(Path(__file__).resolve().parent, options, command))
