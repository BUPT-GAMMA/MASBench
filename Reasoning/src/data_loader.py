"""Build one independent private view per participant, preserving passage order."""

from __future__ import annotations

from dataclasses import dataclass
import random

from .datasets import read_dataset, split_path


@dataclass(frozen=True)
class Sample:
    question: str
    answer: str
    context_first: str
    context_second: str
    item_id: str
    level: str
    question_group: str | None
    domain: str | None
    evaluation_group: str | None = None
    grouping_basis: str | None = None
    source_item_id: str | None = None

    @property
    def benchmark_level(self):
        """Use the explicit evaluation group, retaining support for external easy/hard inputs."""
        if self.evaluation_group:
            return self.evaluation_group.lower()
        return {"easy": "simple", "hard": "complex"}[self.level]


def render_context(passages):
    articles = []
    for title, sentences in passages:
        lines = [f"Article: {title}"]
        lines.extend(f"Sentence: {s.strip()}" for s in sentences if s.strip())
        articles.append("\n".join(lines))
    return "\n\n".join(articles)


class ReasoningDataset:
    def __init__(self, path=None, *, seed=42):
        self._items, self.metadata = read_dataset(split_path() if path is None else path)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self._items)

    def sample(self, index=None):
        if index is None:
            index = self.rng.randrange(len(self))
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(f"Invalid zero-based row {index} for {len(self)} instances")
        item = self._items[index]
        return Sample(
            question=item["question"],
            answer=item["gold"],
            context_first=render_context(item["context_a"]),
            context_second=render_context(item["context_b"]),
            item_id=item["item_id"],
            level=item["level"],
            question_group=item.get("question_group"),
            domain=item.get("domain"),
            evaluation_group=item.get("evaluation_group"),
            grouping_basis=item.get("grouping_basis"),
            source_item_id=item.get("source_item_id"),
        )
