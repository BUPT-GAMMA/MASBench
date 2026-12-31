"""
Enhanced ASCII map-to-JSON converter

Supports the new # AGENT section, strict METADATA validation, CLI arguments, and detailed debug output.
Conventions (consistent mathematical coordinates):
- Coordinates are 1-based (x,y), with the origin at bottom-left, x rightward and y upward, matching txt/metadata.
- Width and height include the boundary.
- G always means grass (no longer gold).
- Legacy characters (D=diamond, N=nest, I=item, B=block) are supported, but gold has been removed.

 Extensions (table capacities by type):
 - Overall capacity: pos(x,y)=36 sets the total table capacity.
 - Per-type capacities: table_caps(x,y)=wood:10,sand:12,stone:14
 - Default per-type capacity: table_default(x,y)=4 (used for types omitted from table_caps).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


SECTION_RE = re.compile(r"^\s*#\s*([A-Z ]+)\s*$")
# Overall capacity, e.g. pos(13, 6)=36 (13=x, 6=y).
META_RE = re.compile(r"^pos\((\d+)\s*,\s*(\d+)\)\s*=\s*(\d+)\s*$")
# Table capacities by type and default per-type capacity.
# Example: table_caps(13, 6)=wood:10,sand:12,stone:14 (13=x, 6=y).
TABLE_CAPS_RE = re.compile(r"^table_caps\((\d+)\s*,\s*(\d+)\)\s*=\s*([a-zA-Z0-9_\s,:-]+)\s*$")
# Example: table_default(13, 6)=4 (13=x, 6=y).
TABLE_DEFAULT_RE = re.compile(r"^table_default\((\d+)\s*,\s*(\d+)\)\s*=\s*(\d+)\s*$")


@dataclass
class AgentConfig:
    item_number: Optional[int] = None
    view_size: Optional[int] = None
    communication_size: Optional[int] = None
    agent_number: Optional[int] = None

    def as_dict(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        if self.item_number is not None:
            out["item_number"] = self.item_number
        if self.view_size is not None:
            out["view_size"] = self.view_size
        if self.communication_size is not None:
            out["communication_size"] = self.communication_size
        if self.agent_number is not None:
            out["agent_number"] = self.agent_number
        return out


def debug(msg: str) -> None:
    print(f"[DEBUG][convert_round_2] {msg}")


def parse_blocks(lines: List[str]) -> Tuple[List[str], Dict[Tuple[int, int], int], AgentConfig, Dict[str, object], Dict[Tuple[int,int], Dict[str,int]], Dict[Tuple[int,int], int]]:
    """Split the file into map_lines, metadata, agent_cfg, task_info, meta_table_caps, and meta_table_default."""
    debug("Parsing sections ...")

    # 1) Read map lines until the first blank line or line starting with #.
    map_lines: List[str] = []
    idx = 0
    while idx < len(lines):
        s = lines[idx].rstrip("\n")
        if s.strip() == "" or s.lstrip().startswith('#'):
            break
        map_lines.append(s)
        idx += 1

    debug(f"Map rows detected: {len(map_lines)}")
    if not map_lines:
        raise ValueError("No map found (the file must begin with an ASCII map)")

    # Skip subsequent blank lines.
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1

    # 2) Scan the remaining sections: # METADATA / # AGENT / # TASK.
    metadata: Dict[Tuple[int, int], int] = {}
    # Extended table metadata.
    meta_table_caps: Dict[Tuple[int,int], Dict[str,int]] = {}
    meta_table_default: Dict[Tuple[int,int], int] = {}
    agent_cfg = AgentConfig()
    task_info: Dict[str, object] = {"name": "", "objective": "", "scoring": {}}

    current = None  # 'METADATA' | 'AGENT' | 'TASK' | None
    scoring_mode = False

    while idx < len(lines):
        raw = lines[idx].rstrip("\n")
        idx += 1

        m = SECTION_RE.match(raw)
        if m:
            sec = m.group(1).strip().upper()
            if "METADATA" in sec:
                current = 'METADATA'
                scoring_mode = False
                debug("Entering METADATA section")
                continue
            if "AGENT" in sec:
                current = 'AGENT'
                scoring_mode = False
                debug("Entering AGENT section")
                continue
            if "TASK" in sec:
                current = 'TASK'
                scoring_mode = False
                debug("Entering TASK section")
                continue

        line = raw.strip()
        if line == "":
            continue

        if current == 'METADATA':
            mm = META_RE.match(line)
            if mm:
                x, y, v = map(int, mm.groups())
                # Store metadata as mathematical (x,y) coordinates, 1-based and including boundaries.
                metadata[(x, y)] = v
                continue
            m_caps = TABLE_CAPS_RE.match(line)
            if m_caps:
                x, y = int(m_caps.group(1)), int(m_caps.group(2))
                caps_raw = m_caps.group(3)
                caps: Dict[str,int] = {}
                for part in caps_raw.split(','):
                    part = part.strip()
                    if not part:
                        continue
                    if ':' not in part:
                        debug(f"Ignoring invalid table_caps fragment: '{part}'")
                        continue
                    k, v = [x.strip() for x in part.split(':', 1)]
                    if v.isdigit():
                        caps[k] = int(v)
                    else:
                        debug(f"Non-numeric table_caps value: '{part}'")
                if caps:
                    meta_table_caps[(x, y)] = caps
                continue
            m_def = TABLE_DEFAULT_RE.match(line)
            if m_def:
                x, y, v = int(m_def.group(1)), int(m_def.group(2)), int(m_def.group(3))
                meta_table_default[(x, y)] = v
                continue
            debug(f"Ignoring non-metadata line: {line}")
        elif current == 'AGENT':
            # Accept integer settings in key: value format.
            if ':' in line:
                k, v = [x.strip() for x in line.split(':', 1)]
                if v.isdigit():
                    iv = int(v)
                    if k == 'item_number':
                        agent_cfg.item_number = iv
                    elif k == 'view_size':
                        agent_cfg.view_size = iv
                    elif k == 'communication_size':
                        agent_cfg.communication_size = iv
                    elif k == 'agent_number':
                        agent_cfg.agent_number = iv
                    else:
                        debug(f"Unknown AGENT configuration key: {k}")
                else:
                    debug(f"Non-numeric AGENT configuration value: {line}")
        elif current == 'TASK':
            if line.lower().startswith('name:'):
                task_info['name'] = line.split(':', 1)[1].strip()
            elif line.lower().startswith('objective:'):
                task_info['objective'] = line.split(':', 1)[1].strip()
            elif line.lower().startswith('scoring:'):
                scoring_mode = True
            elif scoring_mode:
                clean = line.lstrip('#').strip().rstrip(',')
                if ':' in clean:
                    k, v = [x.strip() for x in clean.split(':', 1)]
                    if v.isdigit():
                        task_info.setdefault('scoring', {})[k] = int(v)
                    else:
                        debug(f"Non-numeric scoring value: {clean}")
            else:
                debug(f"Ignoring TASK line: {line}")
        else:
            # Ignore content outside known sections.
            debug(f"Ignoring line: {line}")

    debug(f"METADATA entries: {len(metadata)}")
    debug(f"TABLE_CAPS entries: {len(meta_table_caps)}")
    debug(f"TABLE_DEFAULT entries: {len(meta_table_default)}")
    debug(f"AGENT configuration: {agent_cfg.as_dict()}")
    debug(f"TASK summary: name={task_info.get('name')}, scoring={task_info.get('scoring')}")
    return map_lines, metadata, agent_cfg, task_info, meta_table_caps, meta_table_default


def _normalize_metadata_coords(
    map_lines: List[str],
    metadata: Dict[Tuple[int, int], int],
    capacity_chars: set
) -> Tuple[Dict[Tuple[int, int], int], Tuple[int, int]]:
    """Normalize metadata to 1-based (x,y) coordinates including boundaries, with a bottom-left origin.

    Logic:
    - Count capacity-cell matches using the original (x,y) coordinates (as-is).
    - Count matches after shifting to (x+1, y+1) (offset).
    - Apply the offset if it yields more matches; otherwise keep the original coordinates.
    - Return normalized metadata and the applied (dx, dy).
    """
    h = len(map_lines)
    w = len(map_lines[0]) if h > 0 else 0

    # Check whether all four edges consist of W.
    top_wall = all(ch == 'W' for ch in map_lines[0]) if h > 0 else False
    bottom_wall = all(ch == 'W' for ch in map_lines[-1]) if h > 1 else False
    left_wall = all(ln[0] == 'W' for ln in map_lines) if w > 0 else False
    right_wall = all(ln[-1] == 'W' for ln in map_lines) if w > 0 else False
    has_border = top_wall and bottom_wall and left_wall and right_wall

    def count_matches(dx: int, dy: int) -> int:
        cnt = 0
        for (x, y), _ in metadata.items():
            xx = x + dx
            yy = y + dy
            if 1 <= xx <= w and 1 <= yy <= h:
                # image row index = h - yy; col index = xx - 1
                if map_lines[h - yy][xx - 1] in capacity_chars:
                    cnt += 1
        return cnt

    as_is = count_matches(0, 0)
    off11 = count_matches(1, 1)
    debug(f"Metadata matches: as_is={as_is}, offset(+1,+1)={off11}, has_border={has_border}")

    use_offset = off11 > as_is
    if use_offset:
        debug("Applying interior-to-absolute offset: (x+1,y+1)")
        normalized = {
            (x + 1, y + 1): v
            for (x, y), v in metadata.items()
            if 1 <= (x + 1) <= w and 1 <= (y + 1) <= h
        }
        return normalized, (1, 1)
    else:
        debug("Using original coordinates as-is")
        return dict(metadata), (0, 0)


def build_map_json(
    map_lines: List[str],
    metadata: Dict[Tuple[int, int], int],
    strict: bool,
    meta_table_caps: Optional[Dict[Tuple[int,int], Dict[str,int]]] = None,
    meta_table_default: Optional[Dict[Tuple[int,int], int]] = None,
) -> Tuple[Dict[str, object], List[Tuple[int, int]]]:
    """Build map JSON from the map and metadata; return (map_dict, consumed_meta_keys).
    If strict=True, raise an exception for unmatched metadata coordinates.
    """
    # Width and height, including boundaries.
    width = len(map_lines[0])
    height = len(map_lines)

    debug(f"Map dimensions (including boundaries): width={width}, height={height}")

    # Validate consistent row lengths.
    for i, ln in enumerate(map_lines, start=1):
        if len(ln) != width:
            raise ValueError(f"Row {i} has length {len(ln)}, unlike the first row ({width})")

    # Map characters to types.
    element_mapping: Dict[str, str] = {
        # terrains
        'M': 'mountain',
        'R': 'river',
        'G': 'grass',  # Always grass
        'F': 'forest',
        'T': 'table',
        'W': 'wall',    # Interior walls; outer boundary W cells are still ignored.
        # items/resources
        'w': 'wood',
        's': 'sand',
        'S': 'stone',
        # legacy/compat
        'D': 'diamond',
        'N': 'nest',
        'I': 'item',
        'B': 'block',
    }

    capacity_types = {'wood', 'sand', 'stone', 'table', 'diamond', 'item', 'nest'}

    # Infer capacity-bearing characters from element_mapping.
    capacity_chars = { ch for ch, tp in element_mapping.items() if tp in capacity_types }

    # Normalize metadata coordinates, detecting whether a +1 offset is needed.
    metadata_norm, applied_offset = _normalize_metadata_coords(map_lines, metadata, capacity_chars)
    debug(f"Metadata coordinate offset: {applied_offset}")
    # Apply the same offset to extended table metadata.
    meta_table_caps = meta_table_caps or {}
    meta_table_default = meta_table_default or {}

    def _shift_dict_keys(d: Dict[Tuple[int,int], object], off: Tuple[int,int]) -> Dict[Tuple[int,int], object]:
        if not d:
            return {}
        dx, dy = off
        out: Dict[Tuple[int,int], object] = {}
        for (x, y), val in d.items():
            out[(x + dx, y + dy)] = val
        return out

    meta_table_caps_norm = _shift_dict_keys(meta_table_caps, applied_offset)
    meta_table_default_norm = _shift_dict_keys(meta_table_default, applied_offset)

    agents: List[Dict[str, object]] = []
    elements: List[Dict[str, object]] = []
    agent_idx = 0

    consumed_meta: List[Tuple[int, int]] = []
    unknown_chars: List[Tuple[int, int, str]] = []

    # Scan rows/columns (r starts at 1 from the top, c at 1 from the left); output (x=c, y=height-r+1).
    for r, line in enumerate(map_lines, start=1):
        for c, ch in enumerate(line, start=1):
            # Skip empty cells; handle W separately below to distinguish interior and boundary walls.
            if ch == '.':
                continue
            if ch in ('a', 'A'):
                agent_idx += 1
                x_math, y_math = c, (height - r + 1)
                agents.append({"pos": [x_math, y_math], "name": f"agent{agent_idx}"})
                continue
            if ch in element_mapping:
                etype = element_mapping[ch]
                # Ignore outer boundary W cells; wall_shape constructs the boundary walls.
                if ch == 'W' and (r == 1 or r == height or c == 1 or c == width):
                    continue
                x_math, y_math = c, (height - r + 1)
                element = {"type": etype, "pos": [x_math, y_math]}
                # Attach capacity for supported types.
                if etype in capacity_types and (x_math, y_math) in metadata_norm:
                    element["capacity"] = int(metadata_norm[(x_math, y_math)])
                    consumed_meta.append((x_math, y_math))
                # Table capacities by type and default per-type capacity.
                if etype == 'table':
                    if (x_math, y_math) in meta_table_caps_norm:
                        caps = meta_table_caps_norm[(x_math, y_math)]
                        cleaned = {k: int(v) for k, v in caps.items() if k in ('wood', 'sand', 'stone')}
                        if cleaned:
                            element['type_caps'] = cleaned
                    if (x_math, y_math) in meta_table_default_norm:
                        element['per_type_default'] = int(meta_table_default_norm[(x_math, y_math)])
                elements.append(element)
            else:
                x_math, y_math = c, (height - r + 1)
                unknown_chars.append((x_math, y_math, ch))

    if unknown_chars:
        details = ", ".join([f"(x={x},y={y},ch='{ch}')" for x, y, ch in unknown_chars])
        raise ValueError(f"Unknown characters detected: {details}")

    # Check for unmatched metadata coordinates.
    unused = [pos for pos in metadata_norm.keys() if pos not in set(consumed_meta)]
    if unused:
        msg_lines = [
            "Some METADATA entries (pos(x,y)=value) do not match an element; check for wood/sand/stone/table/diamond/item/nest at these coordinates:",
            *[f"  - pos{pos}={metadata[pos]} (the map cell does not support capacity)" for pos in unused]
        ]
        if strict:
            raise ValueError("\n".join(msg_lines))
        else:
            for m in msg_lines:
                debug(m)

    map_json = {
        "width": width,
        "height": height,
        "agents": agents,
        "elements": elements
    }
    debug(f"Parsing complete: agents={len(agents)}, elements={len(elements)}")
    return map_json, consumed_meta


def parse_txt_to_json(txt_content: str, *, strict: bool = True) -> Dict[str, object]:
    lines = txt_content.splitlines()
    map_lines, metadata, agent_cfg, task_info, meta_table_caps, meta_table_default = parse_blocks(lines)
    map_json, _ = build_map_json(map_lines, metadata, strict, meta_table_caps, meta_table_default)

    result = {
        "map": {
            **map_json,
            "agent_config": agent_cfg.as_dict(),
        },
        "task": {
            "name": task_info.get("name", ""),
            "objective": task_info.get("objective", ""),
            "scoring": task_info.get("scoring", {}),
        },
    }
    return result


# ================
# Custom JSON formatting (defined before main to ensure runtime availability).
# ================

def dumps_with_inline_arrays(data: Dict[str, object], inline_paths: Optional[List[Tuple[str, ...]]] = None, indent: int = 2) -> str:
    """Serialize JSON with each list element at the specified paths on its own line.

    By default, inline_paths includes ('map','agents') and ('map','elements').
    """
    if inline_paths is None:
        inline_paths = [('map', 'agents'), ('map', 'elements')]

    inline_set = set(inline_paths)

    def is_inline_path(path: List[str]) -> bool:
        return tuple(path) in inline_set

    def dumps_node(node, level: int, path: List[str]) -> str:
        pad = ' ' * (indent * level)
        if isinstance(node, dict):
            debug(f"format: dict at path={'.'.join(path) if path else '<root>'}, keys={list(node.keys())}")
            items = []
            for i, (k, v) in enumerate(node.items()):
                key_str = json.dumps(k, ensure_ascii=False)
                val_str = dumps_node(v, level + 1, path + [k])
                items.append(f"{' ' * (indent * (level + 1))}{key_str}: {val_str}")
            inner = (",\n".join(items))
            return "{\n" + inner + "\n" + pad + "}"
        elif isinstance(node, list):
            debug(f"format: list at path={'.'.join(path)}, size={len(node)}")
            if is_inline_path(path):
                # Output each element on one line.
                lines = []
                for idx, el in enumerate(node):
                    compact = json.dumps(el, ensure_ascii=False, separators=(',', ': '))
                    lines.append(f"{' ' * (indent * (level + 1))}{compact}")
                inner = (",\n".join(lines))
                return "[\n" + inner + "\n" + (' ' * (indent * level)) + "]"
            else:
                # Standard recursive formatting.
                lines = []
                for el in node:
                    lines.append(f"{' ' * (indent * (level + 1))}{dumps_node(el, level + 1, path)}")
                inner = (",\n".join(lines))
                return "[\n" + inner + "\n" + (' ' * (indent * level)) + "]"
        else:
            return json.dumps(node, ensure_ascii=False)

    return dumps_node(data, 0, []) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert ASCII map txt to JSON (SwarmBench custom map)")
    default_in = os.path.join(os.path.dirname(__file__), '15x15_split_v22.txt')
    parser.add_argument('-i', '--input', default=default_in, help='input txt file path')
    parser.add_argument('-o', '--output', default=os.path.join(os.path.dirname(__file__), '15x15_split_converted_v22.json'), help='output json file path')
    parser.add_argument('--encoding', default='utf-8', help='file encoding')
    parser.add_argument('--strict', action='store_true', default=True, help='strict metadata validation (default: True)')
    parser.add_argument('--no-strict', dest='strict', action='store_false', help='disable strict metadata validation')

    args = parser.parse_args(argv)

    debug(f"Input file: {args.input}")
    debug(f"Output file: {args.output}")
    debug(f"Strict mode: {args.strict}")

    with open(args.input, 'r', encoding=args.encoding) as f:
        txt = f.read()

    data = parse_txt_to_json(txt, strict=args.strict)

    # Print a brief summary.
    debug(f"JSON summary: map.width={data['map']['width']} map.height={data['map']['height']} agents={len(data['map']['agents'])} elements={len(data['map']['elements'])}")
    if data['map'].get('agent_config'):
        debug(f"agent_config: {data['map']['agent_config']}")
    if data.get('task'):
        debug(f"task: name={data['task'].get('name')} scoring={data['task'].get('scoring')}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        # Use custom formatting with inline array elements.
        f.write(dumps_with_inline_arrays(data))

    print(f"Conversion complete! Results saved to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
