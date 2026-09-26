"""
Lightweight map-to-metadata skeleton generator (convert_round_1)

Features:
- Read the ASCII map from the input file, ignoring any following #METADATA/#AGENT sections.
- Generate a "# METADATA" section from the map and write it to the output file for manual capacity entry.

Rules:
- Use mathematical (x,y) coordinates: bottom-left is (1,1), x increases rightward, and y upward.
- Skip empty cells '.' and the outer boundary 'W'.
- Generate placeholder rows only for 'T' (table), 'w' (wood), 's' (sand), and 'S' (stone).
- For 'T', also generate a table_caps(...) placeholder with wood/sand/stone by default.

Usage:
  python custom_map/convert_round_1.py \
      --input custom_map/18x18.txt \
      --output custom_map/18x18_split_v4.txt
"""

from __future__ import annotations

import argparse
from typing import List, Tuple


def extract_map_lines(txt: str) -> List[str]:
    lines = txt.splitlines()
    map_lines: List[str] = []
    for i, line in enumerate(lines):
        s = line.rstrip("\n")
        # A blank line or the start of a comment block marks the end of the map.
        if s.strip() == "" or s.lstrip().startswith('#'):
            break
        map_lines.append(s)
    # Remove trailing blank lines (normally absent).
    while map_lines and map_lines[-1].strip() == "":
        map_lines.pop()
    return map_lines


def iter_capacity_cells(map_lines: List[str]) -> Tuple[Tuple[int, int, str], ...]:
    """Scan the map top-to-bottom and left-to-right for cells requiring capacities.

    Return (x, y, ch) tuples using 1-based mathematical coordinates.
    """
    if not map_lines:
        return tuple()

    h = len(map_lines)
    w = len(map_lines[0])

    # Characters requiring capacities (extend as needed).
    capacity_chars = {'T', 'w', 's', 'S'}

    out: list[Tuple[int, int, str]] = []
    for r, line in enumerate(map_lines, start=1):  # r: 1..h, top-to-bottom
        if len(line) != w:
            raise ValueError(f"Row {r} has length {len(line)}, unlike the first row ({w})")
        for c, ch in enumerate(line, start=1):  # c: 1..w, left-to-right
            if ch == '.':
                continue
            # Skip outer boundary walls 'W'.
            if ch == 'W' and (r == 1 or r == h or c == 1 or c == w):
                continue
            if ch in capacity_chars:
                x = c
                y = h - r + 1
                out.append((x, y, ch))

    return tuple(out)


def render_metadata(map_lines: List[str]) -> str:
    """Render placeholder text for the map's # METADATA section."""
    cells = iter_capacity_cells(map_lines)
    lines: list[str] = []
    lines.append("# METADATA")
    lines.append("# Syntax: pos(x, y)=value  (enter value manually)")

    # Output tables (with table_caps placeholders) before other resources.
    tables = [(x, y, ch) for (x, y, ch) in cells if ch == 'T']
    others = [(x, y, ch) for (x, y, ch) in cells if ch != 'T']

    for x, y, _ in tables:
        lines.append(f"pos({x},{y})=")
        # Reserve three types: wood/sand/stone (adjust as needed).
        lines.append(f"table_caps({x}, {y})=wood:,sand:,stone:")
        lines.append("")  # Blank separator line

    for x, y, _ in others:
        lines.append(f"pos({x},{y})=")

    return "\n".join(lines) + "\n"


def build_output(map_lines: List[str]) -> str:
    body: list[str] = []
    body.extend(map_lines)
    body.append("")
    body.append(render_metadata(map_lines).rstrip("\n"))
    body.append("")
    return "\n".join(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate METADATA capacity placeholders from a map for manual entry")
    parser.add_argument("--input", "-i", default="custom_map/15x15.txt", help="Input txt file (ASCII map at the beginning)")
    parser.add_argument("--output", "-o", default="custom_map/15x15_split_v20.txt", help="Output txt path")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        txt = f.read()

    map_lines = extract_map_lines(txt)
    if not map_lines:
        raise SystemExit("No map found (the file must begin with an ASCII map)")

    out_txt = build_output(map_lines)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(out_txt)

    print(f"Generated: {args.output}")


if __name__ == "__main__":
    main()
