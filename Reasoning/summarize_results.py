"""Export MASBench API metrics. Keep pre-API records separate."""

if __package__:
    from .src.evaluation.export import cli
else:
    from src.evaluation.export import cli


def main():
    cli("reasoning", "results", "reasoning")


if __name__ == "__main__":
    main()
