"""Run and compare Scheduling mechanisms from this directory."""

from pathlib import Path

if __package__:
    from .scheduling.evaluation.cli import launch
else:
    from scheduling.evaluation.cli import launch


def options(parser):
    parser.add_argument("--instance", type=Path, required=True, help="One scenario directory")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--run-id", default="0")
    parser.add_argument("--parallel", action="store_true", help="Read private calendars concurrently")
    for flag in ("--stream", "--thinking"):
        parser.add_argument(flag, choices=["auto", "true", "false"], default="auto")


def command(args):
    path = args.instance.resolve()
    if not path.is_dir():
        raise ValueError(f"No calendar scenario at {path}")
    if args.dry_run:
        if __package__:
            from .scheduling.scoring import Scenario
        else:
            from scheduling.scoring import Scenario
        Scenario.load(path)
    return [
        "-m",
        "scheduling.cli",
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--config",
        args.config,
        "--scenario-dir",
        str(path),
        "--max-rounds",
        str(args.rounds),
        "--logs-root",
        str(args.output),
        "--mode",
        "parallel" if args.parallel else "serial",
        "--run-id",
        args.run_id,
        "--stream",
        args.stream,
        "--thinking",
        args.thinking,
    ]


if __name__ == "__main__":
    raise SystemExit(launch(Path(__file__).resolve().parent, options, command))
