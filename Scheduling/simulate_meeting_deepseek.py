"""Compatibility launcher for the shared Scheduling framework."""

if __package__:
    from .scheduling.cli import main
else:
    from scheduling.cli import main

if __name__ == "__main__":
    main("deepseek")
