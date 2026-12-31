#!/usr/bin/env python3
# Compatibility for earlier outputs only. Use summarize_results.py for API records.
import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Any


def load_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def iter_meta_files(logs_root: str):
    for dirpath, _dirnames, filenames in os.walk(logs_root):
        if "meta.json" in filenames:
            yield os.path.join(dirpath, "meta.json")


def parse_timestamp(meta: dict[str, Any], fallback: float) -> float:
    value = meta.get("start_time")
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            pass
    return fallback


def normalize_scenario_id(schedule_dir: str, project_root: str) -> str:
    if not isinstance(schedule_dir, str) or not schedule_dir.strip():
        return ""
    schedule_dir = schedule_dir.strip()
    project_root = os.path.abspath(project_root)
    schedule_abs = schedule_dir if os.path.isabs(schedule_dir) else os.path.join(project_root, schedule_dir)
    schedule_abs = os.path.abspath(schedule_abs)

    try:
        if os.path.commonpath([project_root, schedule_abs]) == project_root:
            return os.path.relpath(schedule_abs, project_root)
    except ValueError:
        pass

    parts = schedule_dir.replace("\\", os.sep).split(os.sep)
    for i, part in enumerate(parts):
        if part == "meeting":
            return os.sep.join(parts[i:])
    return schedule_dir


def solution_count(scenario_id: str, project_root: str) -> int | None:
    scenario_dir = os.path.join(project_root, scenario_id)
    for name in ("task_plans", "task_plans.json"):
        path = os.path.join(scenario_dir, name)
        data = load_json(path)
        if not data:
            continue
        meeting = data.get("meeting")
        if isinstance(meeting, dict):
            solutions = meeting.get("solutions")
            if isinstance(solutions, list):
                return len(solutions)
    return None


def token_total(meta: dict[str, Any], *keys: str) -> int:
    value: Any = meta.get("token_usage") or {}
    for key in keys:
        if not isinstance(value, dict):
            return 0
        value = value.get(key)
    return int(value) if isinstance(value, int) else 0


def read_runs(project_root: str, logs_root: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for meta_path in iter_meta_files(logs_root):
        meta = load_json(meta_path)
        if meta and "benchmark" in meta:
            raise ValueError("API runs require summarize_results.py. Use a separate legacy log directory.")
        if not meta or meta.get("task_type") != "meeting":
            continue

        schedule_dir = meta.get("schedule_dir") or ""
        scenario_id = normalize_scenario_id(str(schedule_dir), project_root)
        evaluation = meta.get("evaluation") or {}
        status = evaluation.get("status") if isinstance(evaluation, dict) else None
        correct = status == "ok"
        mtime = os.path.getmtime(meta_path)

        runs.append(
            {
                "meta_path": os.path.relpath(meta_path, project_root),
                "start_time": meta.get("start_time") or "",
                "timestamp": parse_timestamp(meta, mtime),
                "scenario": scenario_id,
                "solutions": solution_count(scenario_id, project_root),
                "model": meta.get("model") or "unknown",
                "style": meta.get("style") or "unknown",
                "memory": str(bool(meta.get("use_memory"))).lower(),
                "completed": str(bool(meta.get("completed"))).lower(),
                "evaluation_status": status or "unknown",
                "correct": int(correct),
                "rounds_used": meta.get("rounds_used") or "",
                "max_rounds": meta.get("max_rounds") or "",
                "duration_minutes": meta.get("duration_minutes") or "",
                "prompt_tokens": token_total(meta, "total", "prompt"),
                "completion_tokens": token_total(meta, "total", "completion"),
                "reasoning_tokens": token_total(meta, "total", "completion_reasoning"),
                "visible_completion_tokens": token_total(meta, "total", "completion_visible"),
                "total_tokens": token_total(meta, "total", "total"),
            }
        )
    return runs


def latest_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for run in runs:
        key = (run["scenario"], run["model"], run["style"], run["memory"])
        previous = latest.get(key)
        if previous is None or run["timestamp"] >= previous["timestamp"]:
            latest[key] = run
    return sorted(latest.values(), key=lambda r: (r["model"], r["style"], r["memory"], r["scenario"]))


def aggregate_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[(str(run["model"]), str(run["style"]), str(run["memory"]))].append(run)

    rows: list[dict[str, Any]] = []
    for (model, style, memory), group in sorted(groups.items()):
        total = len(group)
        correct = sum(int(r["correct"]) for r in group)
        total_tokens = sum(int(r["total_tokens"]) for r in group)
        rounds = [int(r["rounds_used"]) for r in group if isinstance(r["rounds_used"], int)]
        rows.append(
            {
                "model": model,
                "style": style,
                "memory": memory,
                "runs": total,
                "correct": correct,
                "accuracy": round(correct / total, 4) if total else 0,
                "avg_rounds": round(sum(rounds) / len(rounds), 4) if rounds else "",
                "total_tokens": total_tokens,
                "avg_total_tokens": round(total_tokens / total, 2) if total else 0,
            }
        )
    return rows


def write_csv(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize meeting experiment meta.json files.")
    parser.add_argument("--logs-root", default="logs/meeting", help="Logs root relative to time_new/ or absolute path.")
    parser.add_argument("--output", default="result/meeting_summary.csv", help="Aggregate CSV output path.")
    parser.add_argument("--raw-output", default="result/meeting_runs.csv", help="Per-run CSV output path.")
    parser.add_argument("--all-runs", action="store_true", help="Aggregate every run instead of the latest run per scenario/model/setting.")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    logs_root = args.logs_root if os.path.isabs(args.logs_root) else os.path.join(project_root, args.logs_root)
    if not os.path.isdir(logs_root):
        raise SystemExit(f"logs root not found: {logs_root}")

    runs = read_runs(project_root, logs_root)
    selected = sorted(runs, key=lambda r: r["timestamp"]) if args.all_runs else latest_runs(runs)

    run_fields = [
        "meta_path",
        "start_time",
        "scenario",
        "solutions",
        "model",
        "style",
        "memory",
        "completed",
        "evaluation_status",
        "correct",
        "rounds_used",
        "max_rounds",
        "duration_minutes",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "visible_completion_tokens",
        "total_tokens",
    ]
    summary_fields = ["model", "style", "memory", "runs", "correct", "accuracy", "avg_rounds", "total_tokens", "avg_total_tokens"]

    output = args.output if os.path.isabs(args.output) else os.path.join(project_root, args.output)
    raw_output = args.raw_output if os.path.isabs(args.raw_output) else os.path.join(project_root, args.raw_output)
    write_csv(raw_output, selected, run_fields)
    write_csv(output, aggregate_rows(selected), summary_fields)

    print(f"Found {len(runs)} meeting runs; summarized {len(selected)} runs.")
    print(f"Raw runs CSV: {raw_output}")
    print(f"Summary CSV: {output}")


if __name__ == "__main__":
    main()
