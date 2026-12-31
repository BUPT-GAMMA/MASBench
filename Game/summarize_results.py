"""Export MASBench API metrics. For pre-API logs, run legacy_summary.py separately."""

if __package__:
    from .framework.evaluation.export import cli
else:
    from framework.evaluation.export import cli

# Preserve analysis imports used by the original routing audit.
if __package__:
    from . import legacy_summary as _old
else:
    import legacy_summary as _old

_extract_preset_signature = _old._extract_preset_signature
aggregate_by_map_model = _old.aggregate_by_map_model
transpose_map_model = _old.transpose_map_model
build_intermediate_rows = _old.build_intermediate_rows
pivot_rows = _old.pivot_rows


def main():
    cli("game", ".preset_logs", "game")


if __name__ == "__main__":
    main()
