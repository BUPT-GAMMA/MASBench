"""Equal-instance scoring for all tasks, including replicated Game maps."""

from __future__ import annotations

from collections import defaultdict
from itertools import chain
import json
import math
import os
from pathlib import Path
import tempfile

from .conditions import Condition, condition
from .usage import (
    API_METHODS,
    ENCODING,
    FALLBACK_REASONS,
    LEGACY_VERSION,
    STAGES,
    VERSION,
    api_counts,
    usage_report,
)

SCHEMA = "masbench-run-v1"


def atomic_json(path, value):
    """Replace a checkpoint only after the full JSON was written successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".partial-", delete=False
        ) as fp:
            tmp = Path(fp.name)
            json.dump(value, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def mean_complete(values):
    items = list(values)
    if not items or None in items:
        return None
    return math.fsum(items) / len(items)


def efficiency(score, tok):
    return 1000.0 * score / tok if score is not None and tok is not None and tok > 0 else None


def make_record(
    config: Condition,
    *,
    instance,
    run,
    model,
    level,
    score,
    usage,
    dataset,
    settings=None,
    **metadata,
):
    """Score is normalized to [0, 100] by the task adapter before aggregation."""
    row = dict(
        schema=SCHEMA,
        condition=config.describe(),
        instance_id=str(instance),
        run_id=str(run),
        model=model,
        level=level,
        dataset=dataset,
        settings=settings or {},
        score=score,
        usage=usage,
        metadata=metadata,
    )
    validate_record(row)
    return row


TRANSPORT = ("body_bytes", "sent_bytes", "received_bytes")


def transport_totals(receipts):
    """Count each Game payload at send and, when delivered, at receipt."""
    return dict(
        body_bytes=sum(item["body_bytes"] for item in receipts),
        sent_bytes=sum(item["sent_bytes"] for item in receipts),
        received_bytes=sum(
            item["sent_bytes"] for item in receipts if item["received_round"] is not None
        ),
    )


def _check_transport(row):
    meta = row["metadata"]
    required = (
        row["settings"].get("effective", {}).get("runtime", {}).get("message_delivery") == "full"
    )
    if "transport" not in meta and not (required and "rounds_played" in meta):
        return
    receipts = meta.get("receipts", [])
    turns = {m["call_id"]: m["turn"] for m in row["usage"]["messages"]}
    if sorted(r["call_id"] for r in receipts) != sorted(turns):
        raise ValueError("Game receipts must cover every send exactly once")
    rounds = meta.get("rounds_played")
    if rounds is not None and (type(rounds) is not int or rounds < 0):
        raise ValueError("Invalid Game round count")
    for receipt in receipts:
        body, sent = receipt.get("body_bytes"), receipt.get("sent_bytes")
        if type(body) is not int or type(sent) is not int or not 0 < body <= sent:
            raise ValueError("Invalid Game message byte count")
        if (sent > body) != (row["condition"]["protocol"] == "state_obs_msg"):
            raise ValueError("Game message overhead disagrees with the protocol")
        turn = turns[receipt["call_id"]]
        arrived = receipt["received_round"]
        if arrived is not None and (type(arrived) is not int or arrived != turn + 1):
            raise ValueError("Unexpected Game receipt round")
        if rounds is not None and (
            not 1 <= turn <= rounds or (arrived is not None and arrived > rounds)
        ):
            raise ValueError("Game send or receipt outside the episode")
    totals = meta.get("transport")
    if (
        not isinstance(totals, dict)
        or any(type(totals.get(k)) is not int for k in TRANSPORT)
        or totals != transport_totals(receipts)
    ):
        raise ValueError("Game transport totals disagree with receipts")


def validate_record(row):
    """Validate identity, message provenance, routing and every reconstructed total."""
    if row.get("schema") != SCHEMA or row["usage"].get("version") not in (LEGACY_VERSION, VERSION):
        raise ValueError("Incompatible result or accounting version")
    spec = row["condition"]
    if spec != condition(spec["task"], spec["name"]).describe():
        raise ValueError("Mechanism metadata disagrees with its condition")
    if not all(row.get(k) for k in ("instance_id", "run_id", "model", "dataset", "level")):
        raise ValueError("Missing experiment identity")
    score = row["score"]
    if type(score) not in (int, float) or not 0 <= score <= 100:
        raise ValueError("Expected a completed task score in [0, 100]")
    u = row["usage"]
    calls = u["calls"]
    if [c["call_id"] for c in calls] != list(range(len(calls))):
        raise ValueError("Missing or duplicate call ID")
    for c in calls:
        if (
            c["stage"] not in STAGES
            or not c["actor"]
            or type(c["turn"]) is not int
            or c["turn"] < 0
        ):
            raise ValueError("Invalid API call")
        if any(n is not None and (type(n) is not int or n < 0) for n in c["counts"].values()):
            raise ValueError("Invalid API token count")
        if u["version"] == VERSION and (
            type(c.get("output_chars")) is not int or c["output_chars"] < 0
        ):
            raise ValueError("Invalid output character length")
        # Exact token bytes are not persisted. Keep only the count of tokens
        # whose concatenation reproduced the entire original response.
        expected_counts = api_counts(
            c["raw_usage"],
            provider=c["provider"],
            visible_only=c["visible_only"],
            legacy=u["version"] == LEGACY_VERSION,
        )
        aligned = c["aligned_tokens"]
        if aligned is not None:
            if (
                type(aligned) is not int
                or aligned <= 0
                or (expected_counts["output"] is not None and aligned > expected_counts["output"])
            ):
                raise ValueError("Invalid aligned token count")
            if expected_counts["visible"] is None:
                expected_counts["visible"] = aligned
        if expected_counts != c["counts"]:
            raise ValueError("Call counts disagree with raw API usage")
    seen, turns = set(), set()
    for m in u["messages"]:
        key, cost = m["call_id"], m["tokens"]
        if cost is not None and (type(cost) is not int or cost <= 0):
            raise ValueError("Invalid message token count")
        if type(key) is not int or key in seen or not 0 <= key < len(calls):
            raise ValueError("Missing or duplicate message source")
        source = calls[key]
        if (
            source["stage"] != "message"
            or source["status"] != "ok"
            or m["message_id"] != key
            or source["actor"] != m["actor"]
            or source["turn"] != m["turn"]
        ):
            raise ValueError("Message identity disagrees with the API call")
        actor_turn = (m["actor"], m["turn"])
        if actor_turn in turns:
            raise ValueError("Duplicate send by a speaker in one turn")
        turns.add(actor_turn)
        seen.add(key)
        visible = source["counts"]["visible"]
        if u["version"] == VERSION:
            spans = m.get("spans")
            if m.get("fallback_reason") == "rewritten_or_ambiguous":
                if spans is not None:
                    raise ValueError("Unmatched messages must not claim source offsets")
            else:
                if not isinstance(spans, list) or not spans:
                    raise ValueError("Expected nonempty source spans")
                end = 0
                for span in spans:
                    if (
                        not isinstance(span, list)
                        or len(span) != 2
                        or any(type(n) is not int for n in span)
                        or not end <= span[0] < span[1] <= source["output_chars"]
                    ):
                        raise ValueError("Invalid message spans")
                    end = span[1]
                if (
                    m["method"] == "full_visible_output"
                    and sum(b - a for a, b in spans) != source["output_chars"]
                ):
                    raise ValueError("Full output attribution requires the complete reply")
            fixed = m.get("fixed_tokens")
            if type(fixed) is not int or fixed <= 0 or cost is None:
                raise ValueError("Expected a positive fixed and primary count for a sent body")
            if m["method"] == ENCODING:
                if cost != fixed or m.get("fallback_reason") not in FALLBACK_REASONS:
                    raise ValueError("Inconsistent fallback count or attribution reason")
            elif m["method"] not in API_METHODS or m.get("fallback_reason") is not None:
                raise ValueError("Inconsistent API token attribution")
        if (
            m["method"] in API_METHODS
            and visible is not None
            and cost is not None
            and cost > visible
        ):
            raise ValueError("Message count exceeds the visible API output")
        if m["method"] == "full_visible_output":
            if cost is None or cost != visible:
                raise ValueError("Full message cost disagrees with the visible response")
        elif m["method"] == "api_token_spans":
            if cost is None or visible is None or source["aligned_tokens"] != visible:
                raise ValueError("Message spans require aligned API tokens")
        elif u["version"] == LEGACY_VERSION and cost is not None:
            raise ValueError("Unresolved message attribution must have a missing count")
        recipients = m["recipients"]
        expected = {"off": 0, "partner": 1, "random": 1, "gate": 1, "broadcast": 4}[spec["routing"]]
        if (
            not expected
            or not isinstance(recipients, list)
            or len(recipients) != expected
            or len(set(recipients)) != expected
            or m["actor"] in recipients
            or not all(recipients)
        ):
            raise ValueError("Message does not match the routing condition")
    if usage_report(calls, u["messages"], version=u["version"]) != u:
        raise ValueError("Usage totals disagree with calls or messages")
    if spec["task"] == "game":
        _check_transport(row)


def _means(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["instance_id"]].append(row)

    def mean(getter):
        return mean_complete(mean_complete(getter(r) for r in runs) for runs in grouped.values())

    score = mean(lambda r: r["score"])
    tok = mean(lambda r: r["usage"]["communication"])
    fixed = mean(lambda r: r["usage"].get("fixed_communication"))
    phase = mean(lambda r: r["usage"]["message_phase"]["visible"])
    transport = {}
    if rows[0]["condition"]["task"] == "game":
        for k in TRANSPORT:
            transport[k] = mean(lambda r: r["metadata"].get("transport", {}).get(k))
    return dict(
        **transport,
        instances=len(grouped),
        runs=len(rows),
        score=score,
        tok=tok,
        eff=efficiency(score, tok),
        tok_fixed=fixed,
        eff_fixed=efficiency(score, fixed),
        api_messages=sum(m["method"] in API_METHODS for r in rows for m in r["usage"]["messages"]),
        fallback_messages=sum(r["usage"].get("fallback_messages", 0) for r in rows),
        message_phase_visible=phase,
        message_phase_eff=efficiency(score, phase),
        message_phase_output=mean(lambda r: r["usage"]["message_phase"]["output"]),
        end_to_end={
            k: mean(lambda r: r["usage"]["end_to_end"][k])
            for k in ("input", "output", "reasoning", "visible", "total")
        },
        runs_with_known_tok=sum(r["usage"]["communication"] is not None for r in rows),
        sent_messages=sum(r["usage"]["message_count"] for r in rows),
        missing_messages=sum(r["usage"]["missing_messages"] for r in rows),
    )


def group_key(row):
    return json.dumps(
        [row["usage"]["version"], *(row[k] for k in ("condition", "model", "dataset", "settings"))],
        sort_keys=True,
        ensure_ascii=False,
    )


def aggregate(records, *, expected_runs=None):
    """Average replicates within instance, then average instances. No partial denominators."""
    rows = list(records)
    if not rows:
        raise ValueError("No completed runs")
    if len({group_key(r) for r in rows}) != 1:
        raise ValueError(
            "Different tasks, models, mechanisms, datasets, settings or accounting versions"
        )
    by_level = defaultdict(list)
    instances = {}
    repeats = defaultdict(set)
    for row in rows:
        validate_record(row)
        key, run = row["instance_id"], row["run_id"]
        if run in repeats[key]:
            raise ValueError(f"Duplicate run {key}/{run}")
        repeats[key].add(run)
        identity = (
            row["level"],
            row["metadata"].get("instance_sha256"),
            row["metadata"].get("reference_score"),
            *(
                row["metadata"].get(k)
                for k in (
                    "source_index",
                    "question_group",
                    "item_id",
                    "domain",
                    "window_count",
                    "view_size",
                    "num_agents",
                    "communication_size",
                    "carrying_capacity",
                )
            ),
        )
        if instances.setdefault(key, identity) != identity:
            raise ValueError(f"Inconsistent level, instance data or reference score for {key}")
        by_level[row["level"]].append(row)
    if expected_runs is not None and any(len(v) != expected_runs for v in repeats.values()):
        raise ValueError(f"Expected {expected_runs} runs per instance")
    return {
        **{key: rows[0][key] for key in ("condition", "model", "dataset", "settings")},
        "accounting": rows[0]["usage"]["version"],
        "fixed_encoding": rows[0]["usage"].get("fixed_encoding"),
        "overall": _means(rows),
        "by_level": {level: _means(items) for level, items in sorted(by_level.items())},
    }


def read_file(path):
    """Accept a task-native result, a standalone record or a list of records."""
    with Path(path).open(encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        if not obj:
            raise ValueError(f"Empty result list in {path}")
        return obj
    if not isinstance(obj, dict):
        raise ValueError(f"Unrecognized result format in {path}")
    if "samples" in obj:
        if len(obj["samples"]) != obj.get("num_samples_actual") or len(obj["samples"]) != obj.get(
            "num_samples_completed"
        ):
            raise ValueError(f"Incomplete checkpoint in {path}. Resume before aggregation.")
        if any("benchmark" not in item for item in obj["samples"]):
            raise ValueError(f"Missing API records in {path}. Keep historical logs separate.")
        for item in obj["samples"]:
            record = item["benchmark"]
            if (
                record["condition"]["task"] != "reasoning"
                or record["score"] != 100 * item["f1_team"]
                or record["usage"]["communication"] != item["comm_tokens"]
                or record["usage"].get("fixed_communication") != item.get("comm_tokens_fixed")
                or obj.get("measurement", record["usage"]["version"]) != record["usage"]["version"]
                or record["dataset"] != obj["dataset_sha256"]
                or record["instance_id"] != str(item["item_id"])
                or record["metadata"]["source_index"] != item["source_index"]
                or record["metadata"].get("question_group") != item.get("question_group")
                or record["metadata"].get("domain") != item.get("domain")
                or record["settings"].get("split") != obj.get("split")
                or record["settings"].get("generation") != obj.get("generation")
                or record["model"] != obj["model"]
                or record["run_id"] != obj["run_id"]
                or record["metadata"]["item_id"] != item["item_id"]
            ):
                raise ValueError(
                    f"Native Reasoning record disagrees with its benchmark data in {path}"
                )
        return [item["benchmark"] for item in obj["samples"]]
    if "benchmark" in obj:
        data = obj["benchmark"]
        if data["condition"]["task"] == "scheduling" and "evaluation" in obj:
            if (
                (100.0 if obj["evaluation"]["status"] == "ok" else 0.0) != data["score"]
                or obj["score"] != data["score"]
                or obj["comm_tokens"] != data["usage"]["communication"]
                or obj.get("comm_tokens_fixed") != data["usage"].get("fixed_communication")
            ):
                raise ValueError(
                    f"Native Scheduling result disagrees with benchmark data in {path}"
                )
        return [data]
    if "schema" in obj:
        return [obj]
    raise ValueError(f"No {SCHEMA} results in {path}. Keep historical logs separate.")


def result_paths(paths):
    """Native output filenames only. Do not pick up summaries, prompts or credentials."""
    for item in paths:
        path = Path(item)
        if not path.is_dir():
            yield path
            continue
        found = 0
        for candidate in sorted(path.rglob("*.json")):
            if candidate.name.startswith("unscored_"):
                raise ValueError(f"Unscored Game run: {candidate}")
            if candidate.name == "meta.json" or candidate.name.startswith(
                ("run_asymmetric_agents_results_", "benchmark_")
            ):
                yield candidate
                found += 1
        if not found:
            raise ValueError(f"No native results in {path}")


def summarize_files(paths, *, expected_runs=None):
    groups = defaultdict(list)
    for row in chain.from_iterable(read_file(p) for p in result_paths(paths)):
        groups[group_key(row)].append(row)
    if not groups:
        raise ValueError("No completed runs")
    return [aggregate(group, expected_runs=expected_runs) for _, group in sorted(groups.items())]
