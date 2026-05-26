#!/usr/bin/env python3
"""Analyze token statistics for answers wrapped in <A>...</A> in a run log."""
import argparse
import json
import re
from typing import List, Dict
from collections import defaultdict


def count_tokens_approximate(text: str) -> int:
    """
    Approximate token count using words and punctuation.

    Args:
        text: Text to count.

    Returns:
        Approximate token count.
    """
    text = ' '.join(text.split())

    words = re.findall(r'\b\w+\b', text)
    punctuation = re.findall(r'[^\w\s]', text)

    token_count = int(len(words) * 1.3 + len(punctuation))

    return token_count


def extract_answers_from_log(log_path: str) -> List[Dict]:
    """
    Extract all answers wrapped in <A>...</A> from a log file.

    Args:
        log_path: Log file path.

    Returns:
        Answer records.
    """
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    pattern = r'<A>(.*?)</A>'
    answers = re.findall(pattern, content, re.DOTALL)

    sample_pattern = r'--- Sample (\d+)/(\d+) ---'
    samples = re.finditer(sample_pattern, content)
    _ = samples

    difficulty_pattern = r'Difficulty\s*:\s*(\w+)'
    difficulties = re.findall(difficulty_pattern, content)

    results = []
    for idx, answer in enumerate(answers):
        answer = answer.strip()
        token_count = count_tokens_approximate(answer)

        result = {
            'answer_index': idx + 1,
            'answer': answer,
            'token_count': token_count,
            'char_count': len(answer),
            'word_count': len(answer.split()),
            'difficulty': difficulties[idx] if idx < len(difficulties) else 'unknown'
        }
        results.append(result)

    return results


def analyze_answers(answers: List[Dict]) -> Dict:
    """
    Analyze answer statistics.

    Args:
        answers: Answer records.

    Returns:
        Statistics dictionary.
    """
    if not answers:
        return {}

    total_tokens = sum(a['token_count'] for a in answers)
    total_chars = sum(a['char_count'] for a in answers)
    total_words = sum(a['word_count'] for a in answers)

    by_difficulty = defaultdict(lambda: {'count': 0, 'total_tokens': 0, 'tokens': []})

    for answer in answers:
        diff = answer['difficulty']
        by_difficulty[diff]['count'] += 1
        by_difficulty[diff]['total_tokens'] += answer['token_count']
        by_difficulty[diff]['tokens'].append(answer['token_count'])

    token_counts = [a['token_count'] for a in answers]

    stats = {
        'total_answers': len(answers),
        'total_tokens': total_tokens,
        'total_chars': total_chars,
        'total_words': total_words,
        'avg_tokens_per_answer': round(total_tokens / len(answers), 2),
        'avg_chars_per_answer': round(total_chars / len(answers), 2),
        'avg_words_per_answer': round(total_words / len(answers), 2),
        'max_tokens': max(token_counts),
        'min_tokens': min(token_counts),
        'median_tokens': sorted(token_counts)[len(token_counts) // 2],
    }

    difficulty_stats = {}
    for diff, data in by_difficulty.items():
        difficulty_stats[diff] = {
            'count': data['count'],
            'total_tokens': data['total_tokens'],
            'avg_tokens': round(data['total_tokens'] / data['count'], 2) if data['count'] > 0 else 0,
            'max_tokens': max(data['tokens']) if data['tokens'] else 0,
            'min_tokens': min(data['tokens']) if data['tokens'] else 0,
        }

    stats['by_difficulty'] = difficulty_stats

    return stats


def print_results(stats: Dict, answers: List[Dict], show_details: bool = False):
    """
    Print statistics.

    Args:
        stats: Statistics.
        answers: Answer records.
        show_details: Whether to print detailed examples.
    """
    print("=" * 80)
    print("Answer Token Statistics (from <A></A> tags)")
    print("=" * 80)
    print()

    print("Overall:")
    print(f"  Total answers: {stats['total_answers']}")
    print(f"  Total tokens: {stats['total_tokens']}")
    print(f"  Total chars: {stats['total_chars']}")
    print(f"  Total words: {stats['total_words']}")
    print(f"  Avg tokens per answer: {stats['avg_tokens_per_answer']}")
    print(f"  Avg chars per answer: {stats['avg_chars_per_answer']}")
    print(f"  Avg words per answer: {stats['avg_words_per_answer']}")
    print(f"  Max tokens: {stats['max_tokens']}")
    print(f"  Min tokens: {stats['min_tokens']}")
    print(f"  Median tokens: {stats['median_tokens']}")
    print()

    if 'by_difficulty' in stats and stats['by_difficulty']:
        print("By difficulty:")
        for diff in sorted(stats['by_difficulty'].keys()):
            diff_stats = stats['by_difficulty'][diff]
            print(f"  {diff.capitalize()}:")
            print(f"    Count: {diff_stats['count']}")
            print(f"    Avg tokens: {diff_stats['avg_tokens']}")
            print(f"    Max tokens: {diff_stats['max_tokens']}")
            print(f"    Min tokens: {diff_stats['min_tokens']}")
        print()

    print("=" * 80)

    if show_details:
        print("\nDetails (first 10 answers):")
        print("-" * 80)
        for i, answer in enumerate(answers[:10], 1):
            print(f"\nAnswer {answer['answer_index']} [difficulty: {answer['difficulty']}]:")
            print(f"  Tokens: {answer['token_count']}")
            print(f"  Chars: {answer['char_count']}")
            print(f"  Words: {answer['word_count']}")
            print(f"  Preview: {answer['answer'][:150]}...")
        print("-" * 80)


def save_to_file(answers: List[Dict], stats: Dict, output_path: str):
    """
    Save results to a JSON file.

    Args:
        answers: Answer records.
        stats: Statistics.
        output_path: Output path.
    """
    output = {
        'statistics': stats,
        'answers': answers
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze answer lengths from <A>...</A> spans in an experiment log.",
    )
    parser.add_argument(
        "--log",
        default="logs/run_asymmetric_agents_gemini_flash_protocol.log",
        help="Path to the log file produced by src.run_asymmetric_agents.",
    )
    parser.add_argument(
        "--output",
        default="results/answer_token_stats.json",
        help="Path for the JSON statistics output.",
    )
    parser.add_argument(
        "--details",
        "-d",
        action="store_true",
        help="Print details for the first few extracted answers.",
    )
    args = parser.parse_args()

    print(f"Analyzing log file: {args.log}")
    print()

    answers = extract_answers_from_log(args.log)

    if not answers:
        raise SystemExit("No answers wrapped in <A>...</A> were found.")

    stats = analyze_answers(answers)

    print_results(stats, answers, show_details=args.details)

    output_dir = args.output.rsplit("/", 1)[0] if "/" in args.output else ""
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
    save_to_file(answers, stats, args.output)
    print(f"\nDetailed results saved to: {args.output}")
