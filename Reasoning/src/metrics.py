"""Word-level answer scoring and communication metrics for Reasoning."""

from __future__ import annotations

from collections import Counter, defaultdict
from .evaluation import efficiency, mean_complete
from math import fsum
import re
import string
from typing import Callable, Iterable, Optional

METRICS_VERSION = "reasoning-word-f1-v2"
_ARTICLES = {"a", "an", "the"}
_WORD = re.compile(r"[^\W_]+")  # Unicode letters and numbers, excluding underscores.
_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)
Tokenizer = Callable[[str], Iterable[str]]


def _default_tokenize(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _ARTICLES]


def normalize_answer(s: str) -> str:
    """Lowercase, split on non-alphanumeric characters and discard English articles."""
    return " ".join(_default_tokenize(s))


def count_text_tokens(text: str, tokenizer: Optional[Tokenizer] = None) -> int:
    """Legacy only: reproduce saved pre-API word counts, never fill missing API data."""
    if tokenizer is not None:
        return len(list(tokenizer(text)))
    text = text.lower().translate(_DELETE_PUNCTUATION)
    return len(re.sub(r"\b(a|an|the)\b", " ", text).split())


def cal_f1_score(
    ref: str,
    tar: Optional[str],
    tokenizer: Optional[Tokenizer] = None,
) -> float:
    """Return per-instance F1 in [0, 1]. An unanswered instance scores zero."""
    if tar is None or not tar.strip():
        return 0.0
    tokenize = _default_tokenize if tokenizer is None else tokenizer
    reference = Counter(tokenize(ref))
    prediction = Counter(tokenize(tar))
    if not reference or not prediction:
        return 0.0
    overlap = sum((reference & prediction).values())
    return 2.0 * overlap / (sum(reference.values()) + sum(prediction.values()))


def score_sample(sample: dict) -> dict:
    """Score a completed record, including older records with null F1.

    A null final_answer denotes a completed dialogue without a parsed answer.
    Missing fields and failed requests cannot be scored as completed dialogues.
    """
    if sample.get("error") or sample.get("status") in {
        "error",
        "failed",
        "interrupted",
        "incomplete",
        "pending",
        "running",
    }:
        raise ValueError("A failed or unfinished record cannot be scored as a completed dialogue")
    for field in ("ground_truth_answer", "final_answer", "comm_tokens"):
        if field not in sample:
            raise ValueError(f"Missing {field} in a Reasoning record")
    ref = sample["ground_truth_answer"]
    pred = sample["final_answer"]
    tokens = sample["comm_tokens"]
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("Expected a nonempty ground_truth_answer")
    if pred is not None and not isinstance(pred, str):
        raise ValueError("Expected final_answer to be a string or null")
    if tokens is not None and (type(tokens) is not int or tokens < 0):
        raise ValueError("Expected a nonnegative integer comm_tokens")
    score = cal_f1_score(ref, pred)
    if "benchmark" in sample:
        benchmark = sample["benchmark"]
        if (tokens != benchmark["usage"]["communication"]
                or sample.get("comm_tokens_fixed") != benchmark["usage"].get("fixed_communication")):
            raise ValueError("Saved count disagrees with delivery ledger")
        sample = {**sample, "benchmark": {**benchmark, "score": 100 * score}}
    return {
        **sample,
        "answer_recognized": bool(pred and pred.strip()),
        "f1_team": score,
    }


def _aggregate(records: list[dict]) -> dict:
    """Use the same set of completed instances for Score, Tok and Eff."""
    n = len(records)
    mean_f1 = fsum(r["f1_team"] for r in records) / n if n else None
    score = 100 * mean_f1 if n else None
    tok = mean_complete(r["comm_tokens"] for r in records)
    fixed = mean_complete(r.get("comm_tokens_fixed") for r in records)
    eff = efficiency(score, tok)
    return {
        "num_samples_completed": n,
        "num_known_comm_tokens": sum(r["comm_tokens"] is not None for r in records),
        "num_unanswered": sum(not r["answer_recognized"] for r in records),
        "average_f1_team": mean_f1,
        "average_f1": mean_f1,  # Older result files use both names.
        "average_comm_tokens": tok,
        "average_comm_tokens_fixed": fixed,
        "eff_fixed": efficiency(score, fixed),
        "score": score,
        "eff": eff,
        "f1_per_1k_tokens": eff,  # Compatibility key, now in paper units.
    }


def summarize_samples(records: list[dict]) -> dict:
    """Group by evaluation demand when supplied, preserving older external records."""
    levels = defaultdict(list)
    for record in records:
        levels[record.get("evaluation_group") or record.get("level") or "unknown"].append(record)
    return {
        "metrics_version": METRICS_VERSION,
        **_aggregate(records),
        "metrics_by_level": {name: _aggregate(group) for name, group in levels.items()},
    }


def rescore_run(run: dict) -> dict:
    """Recompute metrics from saved predictions without changing the original run."""
    if not isinstance(run.get("samples"), list):
        raise ValueError("Expected a run with a samples list")
    samples = [score_sample(record) for record in run["samples"]]
    versions = {r.get("benchmark", {}).get("usage", {}).get("version", "legacy") for r in samples}
    if len(versions) > 1:
        raise ValueError("Cannot mix historical and API-measured samples")
    if versions and "measurement" in run and run["measurement"] not in versions:
        raise ValueError("Checkpoint measurement disagrees with saved samples")
    indices = [row["sample_index"] for row in samples if "sample_index" in row]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate sample_index in saved results")
    return {**run, "samples": samples, **summarize_samples(samples)}
