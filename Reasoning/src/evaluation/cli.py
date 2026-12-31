"""Command helpers shared by each standalone task. No network or SDK imports."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .conditions import TASK, CONDITIONS, condition
from .generation import Generation, add_generation_arguments, generation_arguments
from .results import atomic_json, summarize_files
from .usage import VERSION, ENCODING


def _save(result, path):
    if path is None:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        if path.exists():
            raise ValueError("Choose a new result path")
        atomic_json(path, result)


def _report(argv):
    compare = argv[0] == "compare"
    p = argparse.ArgumentParser(prog=f"python run.py {argv[0]}")
    if compare:
        p.add_argument("baseline", type=Path, help="Results from one configuration")
        p.add_argument("variant", type=Path, help="Matched results from a second configuration")
    else:
        p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--expected-runs", type=int, help="Require this many distinct repeats per instance")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv[1:])
    try:
        if compare:
            from .compare import compare_files

            result = compare_files(args.baseline, args.variant, expected_runs=args.expected_runs)
        else:
            result = summarize_files(args.paths, expected_runs=args.expected_runs)
        _save(result, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))


def launch(root, add_task_options, native_command, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in {"summarize", "compare"}:
        return _report(argv)
    if list(argv) in (["list"], ["--list"]):
        _save([c.describe() for c in CONDITIONS], None)
        return
    p = argparse.ArgumentParser(
        description=f"Evaluate one {TASK} mechanism configuration.",
        epilog="Offline commands: python run.py list | summarize PATH ... | compare BASELINE VARIANT",
    )
    p.add_argument("--config", required=True, choices=[c.name for c in CONDITIONS])
    p.add_argument("--model", required=True)
    p.add_argument("--provider", default="OPENAI", help="Credential prefix")
    p.add_argument("--output", type=Path, default=Path("runs"), help="Root for logs and results")
    p.add_argument("--dry-run", action="store_true", help="Inspect settings without calling any model")
    add_task_options(p)
    add_generation_arguments(p)
    args = p.parse_args(argv)
    try:
        if not args.model.strip() or not args.provider.strip():
            raise ValueError("Nonempty model and provider required")
        if args.rounds <= 0:
            raise ValueError("The turn or round budget must be positive")
        if hasattr(args, "run_id") and not args.run_id.strip():
            raise ValueError("Choose a nonempty run ID")
        args.output = args.output.resolve()
        spec = condition(TASK, args.config)
        command = [sys.executable, *native_command(args), *generation_arguments(args.model, args)]
        if args.dry_run:
            _save(
                dict(
                    condition=spec.describe(),
                    accounting=VERSION,
                    fixed_encoding=ENCODING,
                    model=args.model,
                    provider=args.provider.upper(),
                    generation=Generation.from_args(args.model, args).describe(),
                    command=command,
                ),
                None,
            )
            return
        env = dict(os.environ, MASBENCH_PROVIDER=args.provider.upper())
        return subprocess.run(command, cwd=root, env=env).returncode
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
