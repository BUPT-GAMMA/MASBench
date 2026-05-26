#!/usr/bin/env python3
"""Analyze support-fact token statistics for the released reasoning dataset."""
import argparse
import json
import os
import re
from typing import Dict, List

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional dependency
    tiktoken = None


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count text tokens with tiktoken when available.

    Args:
        text: Text to count.
        encoding_name: tiktoken encoding name.

    Returns:
        Token count. Falls back to an approximate counter if tiktoken is missing.
    """
    if tiktoken is not None:
        encoding = tiktoken.get_encoding(encoding_name)
        return len(encoding.encode(text))

    words = re.findall(r"\b\w+\b", " ".join(text.split()))
    punctuation = re.findall(r"[^\w\s]", text)
    return int(len(words) * 1.3 + len(punctuation))


def analyze_support_facts(data_path: str, encoding_name: str = "cl100k_base") -> Dict:
    """
    Analyze average support-fact token counts for each agent.

    Args:
        data_path: Dataset path.

    Returns:
        Statistics dictionary.
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    agent_stats = {}

    for item in dataset:
        supporting_facts = item.get('supporting_facts', {})

        for agent_name, facts in supporting_facts.items():
            if agent_name not in agent_stats:
                agent_stats[agent_name] = {
                    'total_tokens': 0,
                    'total_facts_count': 0,
                    'sample_count': 0,
                    'token_per_fact_list': []
                }

            sample_total_tokens = 0
            for fact in facts:
                # Fact format: [title, sentence_index, content].
                if len(fact) >= 3:
                    content = fact[2]
                    tokens = count_tokens(content, encoding_name=encoding_name)
                    sample_total_tokens += tokens

            agent_stats[agent_name]['total_tokens'] += sample_total_tokens
            agent_stats[agent_name]['total_facts_count'] += len(facts)
            agent_stats[agent_name]['sample_count'] += 1
            agent_stats[agent_name]['token_per_fact_list'].append(
                sample_total_tokens / len(facts) if len(facts) > 0 else 0
            )

    results = {}
    for agent_name, stats in agent_stats.items():
        avg_tokens_per_sample = (
            stats['total_tokens'] / stats['sample_count']
            if stats['sample_count'] > 0 else 0
        )
        avg_tokens_per_fact = (
            stats['total_tokens'] / stats['total_facts_count']
            if stats['total_facts_count'] > 0 else 0
        )
        avg_facts_per_sample = (
            stats['total_facts_count'] / stats['sample_count']
            if stats['sample_count'] > 0 else 0
        )

        results[agent_name] = {
            'sample_count': stats['sample_count'],
            'total_facts': stats['total_facts_count'],
            'total_tokens': stats['total_tokens'],
            'avg_facts_per_sample': round(avg_facts_per_sample, 2),
            'avg_tokens_per_sample': round(avg_tokens_per_sample, 2),
            'avg_tokens_per_fact': round(avg_tokens_per_fact, 2),
        }

    return results


def print_results(results: Dict):
    """Print statistics."""
    print("=" * 80)
    print("Support Facts Token Statistics")
    print("=" * 80)
    print()

    for agent_name, stats in sorted(results.items()):
        print(f"Agent: {agent_name}")
        print(f"  Samples: {stats['sample_count']}")
        print(f"  Total facts: {stats['total_facts']}")
        print(f"  Total tokens: {stats['total_tokens']}")
        print(f"  Avg facts per sample: {stats['avg_facts_per_sample']}")
        print(f"  Avg tokens per sample: {stats['avg_tokens_per_sample']}")
        print(f"  Avg tokens per fact: {stats['avg_tokens_per_fact']}")
        print()

    print("=" * 80)

    if results:
        total_samples = sum(s['sample_count'] for s in results.values())
        total_tokens = sum(s['total_tokens'] for s in results.values())
        total_facts = sum(s['total_facts'] for s in results.values())

        print("Summary:")
        print(f"  Total samples: {total_samples}")
        print(f"  Total facts: {total_facts}")
        print(f"  Total tokens: {total_tokens}")
        if total_samples > 0:
            print(f"  Avg tokens per sample: {round(total_tokens / total_samples, 2)}")
        if total_facts > 0:
            print(f"  Avg tokens per fact: {round(total_tokens / total_facts, 2)}")
        print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze token statistics for per-agent supporting facts.",
    )
    parser.add_argument(
        "--data",
        default="reasoning.json",
        help="Path to the reasoning dataset JSON.",
    )
    parser.add_argument(
        "--output",
        default="results/support_facts_token_stats.json",
        help="Path for the JSON statistics output.",
    )
    parser.add_argument(
        "--encoding",
        default="cl100k_base",
        help="tiktoken encoding name.",
    )
    args = parser.parse_args()

    print(f"Analyzing dataset: {args.data}")
    print()

    results = analyze_support_facts(args.data, encoding_name=args.encoding)
    print_results(results)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
