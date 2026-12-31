"""Validate the 300 distinct Reasoning test questions and their file digest."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
VERSION = "reasoning"
DATA_DIR = ROOT / "data" / VERSION
SPLITS = ("test",)
DEFAULT_SPLIT = "test"
GROUP_TOTALS = {"Simple": 200, "Complex": 100}


def split_path(split=DEFAULT_SPLIT):
    if split not in SPLITS:
        raise ValueError("Only the test split is packaged")
    return DATA_DIR / f"{split}.json"


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _words(value):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def _passages(entries):
    _require(isinstance(entries, list) and entries, "missing passages")
    result = {}
    for pair in entries:
        _require(isinstance(pair, list) and len(pair) == 2, "bad passage entry")
        title, sentences = pair
        _require(_text(title) and title not in result, "missing or duplicate passage title")
        _require(
            isinstance(sentences, list) and sentences and all(isinstance(x, str) for x in sentences),
            "bad passage sentences",
        )
        result[title] = sentences
    return result


def _difficulty(row, a, b, prefix):
    """Recount whitespace-delimited words and check the annotated support addresses."""
    info = row.get("difficulty")
    _require(isinstance(info, dict), f"{prefix}: missing difficulty metadata")
    support = info.get("support")
    _require(
        isinstance(support, list) and all(_text(addr) for addr in support),
        f"{prefix}: invalid support list",
    )
    sentences = {
        f"{side}{p}.{j}": text
        for side, context in (("A", a), ("B", b))
        for p, paragraph in enumerate(context.values(), 1)
        for j, text in enumerate(paragraph, 1)
        if text.strip()
    }
    _require(
        len(support) == len(set(support))
        and all(k in sentences for k in support)
        and {k[0] for k in support} == {"A", "B"},
        f"{prefix}: support must identify distinct sentences in both contexts",
    )
    _require(
        len({_words(sentences[k]) for k in support}) == len(support),
        f"{prefix}: duplicated supporting text",
    )
    nf = len(support)
    lc = sum(len(text.split()) for text in sentences.values())
    la = len(row["gold"].split())
    for name, expected in (("N_f", nf), ("L_c", lc), ("L_a", la)):
        _require(
            type(info.get(name)) is int and info[name] == expected,
            f"{prefix}: inconsistent difficulty component {name}",
        )
    # This is 500D. Integer comparison keeps the order exact for close scores.
    key = 5000 * nf + lc + 100 * la
    _require(
        type(info.get("D")) in (int, float) and info["D"] == key / 500,
        f"{prefix}: invalid difficulty score",
    )
    return key


def _check_distribution(stats):
    _require(stats["evaluation_groups"] == GROUP_TOTALS, "expected 200 Simple and 100 Complex")


def check_rows(rows, split):
    """Validate private views and evaluator-only fields separately."""
    _require(isinstance(rows, list) and rows, "expected a nonempty JSON array")
    ids, inputs, questions, groups = set(), set(), {}, {}
    normalized, evidence = set(), set()
    domains, levels = Counter(), Counter()
    evaluation_groups, bases, sources = Counter(), Counter(), Counter()
    domain_groups = defaultdict(Counter)
    source_ids = set()
    group_scores = defaultdict(list)
    for i, row in enumerate(rows):
        prefix = f"{split} row {i}"
        _require(isinstance(row, dict), f"{prefix}: expected an object")
        item_id = row.get("item_id")
        _require(_text(item_id) and item_id not in ids, f"{prefix}: invalid or repeated item ID")
        if split in SPLITS:
            _require(row.get("split", split) == split, f"{prefix}: bad split")
            _require(
                row.get("row_index") == i and type(row["row_index"]) is int, f"{prefix}: row order"
            )
            _require(
                re.fullmatch(rf"test-{i:04d}-[0-9a-f]{{12}}", item_id),
                f"{prefix}: invalid item ID",
            )
        ids.add(item_id)
        _require(
            _text(row.get("question")) and _text(row.get("gold")), f"{prefix}: missing question or gold"
        )
        question = row["question"]
        group = row.get("question_group", question if split == "external" else None)
        if split in SPLITS:
            words = _words(question)
            _require(words and words not in normalized, f"{prefix}: duplicate question or empty text")
            _require(_text(group) and group not in groups, f"{prefix}: repeated or missing group")
            normalized.add(words)
        _require(
            _text(group)
            and questions.setdefault(question, group) == group
            and groups.setdefault(group, question) == question,
            f"{prefix}: question group",
        )
        _require(row.get("level") in ("easy", "hard"), f"{prefix}: missing level")
        domain = row.get("domain", "unknown" if split == "external" else None)
        _require(
            _text(domain) and (split == "external" or domain in ("CUL", "ECO", "ENG", "SOC")),
            f"{prefix}: bad domain",
        )
        domains[domain] += 1
        levels[row["level"]] += 1
        evaluation_group = row.get("evaluation_group")
        basis = row.get("grouping_basis")
        if split in SPLITS or "evaluation_group" in row or "grouping_basis" in row:
            _require(evaluation_group in ("Simple", "Complex"), f"{prefix}: invalid evaluation group")
            evaluation_groups[evaluation_group] += 1
            domain_groups[domain][evaluation_group] += 1
        if split in SPLITS or "grouping_basis" in row:
            _require(
                _text(basis) and (split == "external" or basis == "formula"),
                f"{prefix}: invalid grouping basis",
            )
            bases[basis] += 1
        if split in SPLITS:
            _require(row["level"] == "hard", f"{prefix}: source level changed")
            source = row.get("source_item_id")
            _require(
                _text(source)
                and re.fullmatch(r"(train|validation|test)-[0-9]{4}-[0-9a-f]{12}", source)
                and source[-12:] == item_id[-12:]
                and source not in source_ids,
                f"{prefix}: invalid or repeated source ID",
            )
            source_ids.add(source)
            sources[source.split("-", 1)[0]] += 1
        a, b = (_passages(row.get(key)) for key in ("context_a", "context_b"))
        _require(
            a != b
            and all(any(t.strip() for sentences in v.values() for t in sentences) for v in (a, b)),
            f"{prefix}: empty or identical private views",
        )
        if split in SPLITS:
            # Combining both views prevents a swapped or redistributed set of
            # sentences from being counted as a second question.
            pool = frozenset(
                (_words(title), _words(sentence))
                for side in (a, b)
                for title, sentences in side.items()
                for sentence in sentences
                if sentence.strip()
            )
            _require(pool not in evidence, f"{prefix}: duplicate evidence")
            evidence.add(pool)
        if basis == "formula":
            group_scores[evaluation_group].append(_difficulty(row, a, b, prefix))
        signature = sha256(json.dumps([question, a, b], sort_keys=True).encode()).digest()
        _require(signature not in inputs, f"{prefix}: duplicate question and both inputs")
        inputs.add(signature)
    if split in SPLITS and all(group_scores.get(group) for group in GROUP_TOTALS):
        _require(
            max(group_scores["Simple"]) < min(group_scores["Complex"]),
            "difficulty scores do not separate Simple and Complex",
        )
    return (
        dict(
            split=split,
            instances=len(rows),
            question_groups=len(groups),
            domains=dict(domains),
            levels=dict(levels),
            evaluation_groups=dict(evaluation_groups),
            grouping_bases=dict(bases),
            domain_groups={key: dict(value) for key, value in domain_groups.items()},
            source_splits=dict(sources),
        ),
        set(groups),
        ids,
    )


def verify_release(root=DATA_DIR):
    """Verify one test file and one distinct question per row."""
    meta = json.loads((root / "manifest.json").read_bytes())
    _require(meta["version"] == VERSION and meta["format"] == "reasoning", "wrong version")
    _require(set(meta["files"]) == {"test.json"}, "test-only release required")
    _require(
        {p.name for p in root.glob("*.json")} == {"manifest.json", "test.json"},
        "unexpected JSON file in release",
    )
    data = (root / "test.json").read_bytes()
    result, groups, ids = check_rows(json.loads(data), DEFAULT_SPLIT)
    result["sha256"] = sha256(data).hexdigest()
    _require(result == meta["files"]["test.json"], "test manifest mismatch")
    _check_distribution(result)
    _require(
        len(groups) == len(ids) == meta["question_groups"] == meta["instances"] == 300,
        "mismatched release totals",
    )
    return meta


def verify_version(path: Path, data: bytes | None = None):
    """Return the release and digest of the same bytes the reader consumes."""
    path = Path(path).resolve()
    digest = sha256(path.read_bytes() if data is None else data).hexdigest()
    if path.parent == DATA_DIR.resolve():
        meta = json.loads(path.with_name("manifest.json").read_bytes())
        _require(
            path.stem in SPLITS and meta["version"] == VERSION and path.name in meta["files"],
            "unregistered split",
        )
        info = meta["files"][path.name]
        _require(info["sha256"] == digest, "file differs from split manifest")
        return VERSION, digest
    return "external", digest


def read_dataset(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    version, digest = verify_version(path, data)
    split = path.stem if version == VERSION else "external"
    rows = json.loads(data)
    stats, _, _ = check_rows(rows, split)
    if split in SPLITS:
        _check_distribution(stats)
    return rows, dict(version=version, sha256=digest, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", help="The test JSON file or a custom two-view dataset"
    )
    args = parser.parse_args()
    try:
        metadata = verify_release() if args.path is None else read_dataset(args.path)[1]
        print(json.dumps(metadata, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
