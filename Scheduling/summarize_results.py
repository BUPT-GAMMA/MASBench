"""Export MASBench API metrics. For pre-API logs, run legacy_summary.py separately."""

if __package__:
    from .scheduling.evaluation.export import cli
else:
    from scheduling.evaluation.export import cli


def main():
    cli("scheduling", "logs/meeting", "meeting")


if __name__ == "__main__":
    main()
