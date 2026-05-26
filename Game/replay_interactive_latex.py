# python analysis/replay_interactive_latex.py -v --log-dir experiment_v01

import argparse
import json
import math
import os
import re
import shutil
import sys
import textwrap
import time
from collections import defaultdict
import importlib.util

import numpy as np
from colorama import init, Fore, Back, Style

try:
    import readchar
    ARROW_UP = "\x1b[A"
    ARROW_DOWN = "\x1b[B"
    ARROW_RIGHT = "\x1b[C"
    ARROW_LEFT = "\x1b[D"
except ImportError:
    readchar = None
    ARROW_UP = ARROW_DOWN = ARROW_RIGHT = ARROW_LEFT = ""

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None

init(autoreset=True)

DEFAULT_LOG_DIR = ".preset_logs"
DEFAULT_TIME = 0.2
DEFAULT_MAX_GRIDS_PER_ROW = 6
GRID_SEPARATOR = "  |  "
AGENT_MESSAGE_COLORS = [
    Fore.LIGHTRED_EX,
    Fore.RED,
    Fore.LIGHTYELLOW_EX,
    Fore.YELLOW,
    Fore.LIGHTGREEN_EX,
    Fore.GREEN,
    Fore.LIGHTCYAN_EX,
    Fore.CYAN,
    Fore.LIGHTBLUE_EX,
    Fore.BLUE,
    Fore.LIGHTMAGENTA_EX,
    Fore.MAGENTA,
]
AGENT_MESSAGE_COLORS = list(dict.fromkeys(AGENT_MESSAGE_COLORS))
AGENT_GRID_COLORS_MAP = {
    Fore.LIGHTRED_EX: (Back.LIGHTRED_EX, Fore.WHITE),
    Fore.RED: (Back.RED, Fore.WHITE),
    Fore.LIGHTYELLOW_EX: (Back.LIGHTYELLOW_EX, Fore.BLACK),
    Fore.YELLOW: (Back.YELLOW, Fore.BLACK),
    Fore.LIGHTGREEN_EX: (Back.LIGHTGREEN_EX, Fore.BLACK),
    Fore.GREEN: (Back.GREEN, Fore.BLACK),
    Fore.LIGHTCYAN_EX: (Back.LIGHTCYAN_EX, Fore.BLACK),
    Fore.CYAN: (Back.CYAN, Fore.BLACK),
    Fore.LIGHTBLUE_EX: (Back.LIGHTBLUE_EX, Fore.WHITE),
    Fore.BLUE: (Back.BLUE, Fore.WHITE),
    Fore.LIGHTMAGENTA_EX: (Back.LIGHTMAGENTA_EX, Fore.BLACK),
    Fore.MAGENTA: (Back.MAGENTA, Fore.WHITE),
}
DEFAULT_GRID_AGENT_COLOR = (Back.WHITE, Fore.BLACK)
GENERIC_AGENT_GRID_COLOR = Back.GREEN + Fore.BLACK
ansi_escape_pattern = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def get_visual_width(text):
    return len(ansi_escape_pattern.sub("", str(text or "")))


def pad_visual_width(text, width):
    current_visual_width = get_visual_width(text)
    return str(text or "") + " " * max(0, int(width) - current_visual_width)


TERMINAL_HUD_WIDTH = 30
TERMINAL_MESSAGE_WIDTH = 34
VIDEO_THEME = {
    "background": (245, 242, 235),
    "panel_bg": (251, 249, 243),
    "title_bg": (232, 228, 220),
    "panel_border": (102, 96, 88),
    "title_text": (34, 34, 34),
    "text": (38, 38, 38),
    "muted": (108, 108, 108),
    "heading": (52, 52, 52),
    "empty_cell": (239, 236, 229),
    "cell_border": (208, 203, 194),
    "gap": 20,
    "margin": 24,
    "padding": 14,
    "title_padding_y": 10,
    "title_padding_x": 12,
    "line_gap": 6,
    "section_gap": 10,
    "row_gap": 24,
    "header_gap": 16,
}

COLORAMA_RGB = {
    Fore.BLACK: (24, 24, 24),
    Fore.WHITE: (248, 248, 248),
    Fore.RED: (176, 48, 48),
    Fore.LIGHTRED_EX: (232, 92, 92),
    Fore.YELLOW: (184, 148, 36),
    Fore.LIGHTYELLOW_EX: (232, 202, 110),
    Fore.GREEN: (52, 138, 78),
    Fore.LIGHTGREEN_EX: (122, 176, 96),
    Fore.CYAN: (54, 131, 176),
    Fore.LIGHTCYAN_EX: (100, 176, 215),
    Fore.BLUE: (64, 90, 176),
    Fore.LIGHTBLUE_EX: (108, 142, 214),
    Fore.MAGENTA: (144, 72, 184),
    Fore.LIGHTMAGENTA_EX: (194, 126, 224),
    Back.RED: (176, 48, 48),
    Back.LIGHTRED_EX: (232, 92, 92),
    Back.YELLOW: (212, 182, 82),
    Back.LIGHTYELLOW_EX: (240, 224, 160),
    Back.GREEN: (74, 156, 92),
    Back.LIGHTGREEN_EX: (154, 208, 130),
    Back.CYAN: (98, 180, 198),
    Back.LIGHTCYAN_EX: (160, 226, 236),
    Back.BLUE: (68, 102, 184),
    Back.LIGHTBLUE_EX: (128, 166, 224),
    Back.MAGENTA: (168, 94, 194),
    Back.LIGHTMAGENTA_EX: (214, 150, 232),
    Back.WHITE: (236, 236, 236),
    Back.BLACK: (56, 56, 56),
}

FONT_CANDIDATES = {
    False: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Courier New.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ],
    True: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Courier New Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ],
}
FONT_CACHE = {}


def sort_key(agent_id):
    match = re.search(r"\d+$", str(agent_id))
    return int(match.group()) if match else str(agent_id)


def _strip_ansi(text):
    return ansi_escape_pattern.sub("", str(text or ""))


def _clean_message_text(text):
    return " ".join(str(text or "").split())


def _wrap_plain_text(text, width):
    text = str(text or "")
    if width <= 0:
        return [text]
    wrapped = textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False)
    return wrapped or ([""] if text == "" else [text])


def _sort_agent_ids_with_priority(agent_ids, prioritized_ids=None):
    prioritized = set(prioritized_ids or [])
    in_priority = sorted([aid for aid in agent_ids if aid in prioritized], key=sort_key)
    remaining = sorted([aid for aid in agent_ids if aid not in prioritized], key=sort_key)
    return in_priority + remaining


def _build_message_entries(step_data, messages_by_round, round_num_int, agent_ids_in_step=None):
    entries = []
    step_msgs = step_data.get("messages", []) or []
    for msg in step_msgs:
        sender = str(msg.get("agent_name") or "").strip()
        recipients = msg.get("recipients") or []
        text = _clean_message_text(msg.get("message"))
        if not sender or not recipients or not text:
            continue
        for recipient in recipients:
            recipient = str(recipient).strip()
            if not recipient:
                continue
            entries.append(
                {
                    "agent_id": sender,
                    "prefix": f"{sender} -> {recipient}:",
                    "text": text,
                    "kind": "link",
                }
            )
    if entries:
        return entries

    agent_messages_this_round = messages_by_round.get(round_num_int, {}) or {}
    if not agent_messages_this_round:
        return []

    ordered_agent_ids = _sort_agent_ids_with_priority(agent_messages_this_round.keys(), agent_ids_in_step)
    for agent_id in ordered_agent_ids:
        message = _clean_message_text(agent_messages_this_round.get(agent_id))
        if not message:
            continue
        entries.append(
            {
                "agent_id": str(agent_id),
                "prefix": f"{agent_id}:",
                "text": message,
                "kind": "agent",
            }
        )
    return entries


def _collect_seen_symbols(grid, coord_to_agent_id_map=None, carrying_ids=None):
    seen = set()
    if coord_to_agent_id_map:
        seen.add("a")
    if carrying_ids:
        seen.add("A")
    try:
        grid_np = np.array(grid, dtype=object)
    except Exception:
        return seen
    if grid_np.ndim != 2:
        return seen
    for cell in grid_np.flat:
        cell_str = str(cell) if cell is not None else "."
        if not cell_str.strip():
            continue
        seen.add(cell_str[0])
    return seen


def _build_legend_items(seen_symbols):
    specs = [
        (("a", "A"), "a Agent"),
        (("T",), "T Table"),
        (("W",), "W Wall"),
        (("G",), "G Grass"),
        (("F",), "F Forest"),
        (("M",), "M Mountain"),
        (("R",), "R River"),
        (("B",), "B Block"),
        (("P",), "P Base"),
        (("Y",), "Y Nest"),
        (("X",), "X Goal"),
        (("w",), "w Wood"),
        (("s",), "s Sand"),
        (("S",), "S Stone"),
        ((".",), ". Empty"),
    ]
    return [label for candidates, label in specs if any(symbol in seen_symbols for symbol in candidates)]


def _compact_legend_items(legend_items, columns=2, gap=4):
    legend_items = list(legend_items or [])
    if not legend_items:
        return []
    if len(legend_items) <= columns:
        return legend_items

    rows = []
    chunks = [legend_items[idx : idx + columns] for idx in range(0, len(legend_items), columns)]
    first_col_width = max((len(chunk[0]) for chunk in chunks if chunk), default=0)
    for chunk in chunks:
        if len(chunk) == 1:
            rows.append(chunk[0])
        else:
            rows.append(f"{chunk[0]:<{first_col_width}}{' ' * gap}{chunk[1]}")
    return rows


def _format_key_value_lines(label, value, width):
    if value is None or value == "":
        return []
    prefix = f"{label:<8} "
    value_text = str(value)
    wrap_width = max(8, width - len(prefix))
    wrapped = _wrap_plain_text(value_text, wrap_width)
    lines = [prefix + wrapped[0]]
    indent = " " * len(prefix)
    for piece in wrapped[1:]:
        lines.append(indent + piece)
    return lines


def _build_hud_info_pairs(current_step_index, total_steps, round_num, score, grid_data, num_agents_actual, model_name, carry_pairs=None):
    width = (
        len(grid_data[0])
        if isinstance(grid_data, list) and grid_data and isinstance(grid_data[0], list)
        else (len(grid_data[0]) if isinstance(grid_data, np.ndarray) and grid_data.ndim == 2 else "N/A")
    )
    height = (
        len(grid_data)
        if isinstance(grid_data, list)
        else (int(grid_data.shape[0]) if isinstance(grid_data, np.ndarray) and grid_data.ndim == 2 else "N/A")
    )
    info_pairs = [
        ("Frame", f"{current_step_index + 1}/{total_steps}"),
        ("Round", round_num),
        ("Score", score),
        ("Size", f"{width}x{height}" if width != "N/A" and height != "N/A" else "N/A"),
        ("Agents", num_agents_actual),
        ("Model", model_name),
    ]
    if carry_pairs:
        info_pairs.append(("Carry", " | ".join(carry_pairs)))
    return info_pairs


def _grid_panel_padding(rows, cols, title=None):
    max_dim = max(int(rows or 0), int(cols or 0))
    is_global = str(title or "").strip().lower() == "global map"

    terminal_horizontal = 1
    terminal_vertical = 0
    video_padding = VIDEO_THEME["padding"]
    label_gap = 10
    axis_gap = 6

    if is_global:
        terminal_vertical = 1
        if max_dim >= 18:
            terminal_horizontal = 3
            video_padding = 24
            label_gap = 16
            axis_gap = 10
        elif max_dim >= 15:
            terminal_horizontal = 2
            video_padding = 20
            label_gap = 14
            axis_gap = 9
        else:
            terminal_horizontal = 2
            video_padding = 18
            label_gap = 12
            axis_gap = 8
    elif max_dim >= 15:
        terminal_horizontal = 2
        video_padding = 16
        label_gap = 12
        axis_gap = 8

    return {
        "terminal_horizontal": terminal_horizontal,
        "terminal_vertical": terminal_vertical,
        "video_padding": video_padding,
        "label_gap": label_gap,
        "axis_gap": axis_gap,
    }


def _stylize_terminal_symbol(symbol):
    style_map = {
        "W": "𝚆",
        "M": "𝙼",
        "B": "𝙱",
        "G": "𝙶",
        "F": "𝙵",
        "T": "𝚃",
        "R": "𝚁",
        "S": "𝚂",
        "a": "𝚊",
        "A": "𝙰",
        "w": "𝚠",
        "s": "𝚜",
        "f": "𝚏",
    }
    return style_map.get(symbol, symbol)


def _decorate_terminal_token(original_cell_str, token, agent_id_at_coord, agent_message_colors_map, carrying_ids):
    if agent_id_at_coord and agent_id_at_coord in agent_message_colors_map:
        agent_color = agent_message_colors_map[agent_id_at_coord]
        if agent_id_at_coord in (carrying_ids or set()) or original_cell_str == "A":
            back_color, text_color = AGENT_GRID_COLORS_MAP.get(agent_color, DEFAULT_GRID_AGENT_COLOR)
            return back_color + text_color + token + Style.RESET_ALL
        return agent_color + token + Style.RESET_ALL

    if original_cell_str == "P":
        return Back.WHITE + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "Y":
        return Back.CYAN + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "W":
        return Back.RED + Fore.WHITE + token + Style.RESET_ALL
    if original_cell_str == "M":
        return Back.YELLOW + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "R":
        return Back.BLUE + Fore.WHITE + token + Style.RESET_ALL
    if original_cell_str == "B":
        return Back.YELLOW + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "X":
        return Back.MAGENTA + Fore.WHITE + token + Style.RESET_ALL
    if original_cell_str == "A":
        return GENERIC_AGENT_GRID_COLOR + token + Style.RESET_ALL
    if original_cell_str == "G":
        return Back.GREEN + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "F":
        return Back.LIGHTGREEN_EX + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "T":
        return Back.MAGENTA + Fore.WHITE + token + Style.RESET_ALL
    if original_cell_str == "w":
        return Back.YELLOW + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "s":
        return Back.LIGHTYELLOW_EX + Fore.BLACK + token + Style.RESET_ALL
    if original_cell_str == "S":
        return Back.WHITE + Fore.BLACK + token + Style.RESET_ALL
    return token


def _render_tactical_terminal_grid(grid, agent_message_colors_map, coord_to_agent_id_map, carrying_ids=None):
    try:
        if not isinstance(grid, (list, np.ndarray)) or not grid:
            return ["(Empty/invalid grid)"], 20
        grid_np = np.array(grid, dtype=object)
        if grid_np.ndim != 2:
            return [f"(Invalid grid dim {grid_np.ndim})"], 25
        height, width = grid_np.shape
        if height == 0 or width == 0:
            return ["(Empty HxW grid)"], 18
    except Exception as e:
        error_str = f"(Render Setup Error: {e})"
        return [error_str], max(25, get_visual_width(error_str))

    row_label_width = max(2, len(str(max(0, height - 1))))
    cell_width = 3
    rendered_lines = []
    for row_idx in range(height):
        y_label = height - 1 - row_idx
        row_prefix = f"{y_label:0{row_label_width}d}  "
        row_segments = []
        for col_idx in range(width):
            cell = grid_np[row_idx, col_idx]
            original_cell_str = str(cell) if cell is not None and str(cell).strip() != "" else "."
            agent_id_at_coord = coord_to_agent_id_map.get((row_idx, col_idx))
            if agent_id_at_coord and agent_id_at_coord in agent_message_colors_map:
                match = re.search(r"\d+$", agent_id_at_coord)
                display_content = match.group()[-2:] if match else "?"
            else:
                display_content = _stylize_terminal_symbol(original_cell_str)
            token = f"{str(display_content)[:cell_width]:^{cell_width}}"
            row_segments.append(
                _decorate_terminal_token(
                    original_cell_str,
                    token,
                    agent_id_at_coord,
                    agent_message_colors_map,
                    carrying_ids,
                )
            )
        rendered_lines.append(row_prefix + "".join(row_segments))

    coord_line = f"{'':<{row_label_width}}  " + "".join(f"{i % 100:>{cell_width}d}" for i in range(width))
    rendered_lines.append(coord_line)
    max_visual_width = max((get_visual_width(line) for line in rendered_lines), default=0)
    return rendered_lines, max_visual_width


def _build_terminal_panel(title, body_lines, inner_width):
    body_lines = list(body_lines or [""])
    inner_width = max(inner_width, len(title) + 2, max((get_visual_width(line) for line in body_lines), default=0))
    title_segment = f"─ {title} "
    top = "┌" + title_segment + ("─" * max(0, inner_width + 2 - len(title_segment))) + "┐"
    lines = [top]
    for line in body_lines:
        lines.append(f"│ {pad_visual_width(line, inner_width)} │")
    lines.append("└" + ("─" * (inner_width + 2)) + "┘")
    return lines


def _center_pad_terminal_lines(lines, target_height):
    lines = list(lines or [])
    diff = max(0, target_height - len(lines))
    top = diff // 2
    bottom = diff - top
    return [""] * top + lines + [""] * bottom


def _combine_terminal_columns(columns, separator=GRID_SEPARATOR):
    if not columns:
        return []
    widths = [max((get_visual_width(line) for line in lines), default=0) for lines in columns]
    height = max((len(lines) for lines in columns), default=0)
    padded_columns = [_center_pad_terminal_lines(lines, height) for lines in columns]
    combined = []
    for row_idx in range(height):
        row = separator.join(
            pad_visual_width(padded_columns[col_idx][row_idx], widths[col_idx])
            for col_idx in range(len(columns))
        ).rstrip()
        combined.append(row)
    return combined


def _layout_terminal_panels(primary_panel, hud_panel=None, message_panel=None, terminal_width=None):
    terminal_width = terminal_width or shutil.get_terminal_size(fallback=(160, 40)).columns
    available_blocks = [panel for panel in (primary_panel, hud_panel, message_panel) if panel]
    if not available_blocks:
        return []

    column_gap = "  "
    separator_width = len(column_gap)

    def _panel_width(panel):
        return max((get_visual_width(line) for line in panel), default=0)

    if primary_panel and hud_panel and message_panel:
        three_width = _panel_width(primary_panel) + _panel_width(hud_panel) + _panel_width(message_panel) + (separator_width * 2)
        two_width = _panel_width(primary_panel) + _panel_width(hud_panel) + separator_width
        if three_width <= terminal_width:
            return _combine_terminal_columns([primary_panel, hud_panel, message_panel], separator=column_gap)
        if two_width <= terminal_width:
            lines = _combine_terminal_columns([primary_panel, hud_panel], separator=column_gap)
            lines.append("")
            lines.extend(message_panel)
            return lines
        lines = list(primary_panel)
        lines.append("")
        lines.extend(hud_panel)
        lines.append("")
        lines.extend(message_panel)
        return lines

    if primary_panel and hud_panel:
        two_width = _panel_width(primary_panel) + _panel_width(hud_panel) + separator_width
        if two_width <= terminal_width:
            return _combine_terminal_columns([primary_panel, hud_panel], separator=column_gap)
        return list(primary_panel) + [""] + list(hud_panel)

    if primary_panel and message_panel:
        two_width = _panel_width(primary_panel) + _panel_width(message_panel) + separator_width
        if two_width <= terminal_width:
            return _combine_terminal_columns([primary_panel, message_panel], separator=column_gap)
        return list(primary_panel) + [""] + list(message_panel)

    if hud_panel and message_panel:
        two_width = _panel_width(hud_panel) + _panel_width(message_panel) + separator_width
        if two_width <= terminal_width:
            return _combine_terminal_columns([hud_panel, message_panel], separator=column_gap)
        return list(hud_panel) + [""] + list(message_panel)

    return list(available_blocks[0])


def _build_tables_status_lines(step_data, game_steps=None, current_step_index=None):
    lines = []
    tables_status = step_data.get("tables_status") if isinstance(step_data, dict) else None
    if not tables_status:
        return lines

    prev_map = {}
    try:
        if game_steps is not None and current_step_index is not None and current_step_index > 0:
            prev_step = game_steps[current_step_index - 1]
            if isinstance(prev_step, dict):
                for previous_entry in (prev_step.get("tables_status") or []):
                    position = previous_entry.get("position") or {}
                    prev_map[(int(position.get("x")), int(position.get("y")))] = previous_entry
    except Exception:
        prev_map = {}

    def _fmt_delta(cur, prev):
        try:
            if prev is None or cur is None:
                return ""
            delta = int(cur) - int(prev)
            return f" ({'+' if delta > 0 else ''}{delta})" if delta != 0 else ""
        except Exception:
            return ""

    lines.append("Tables Status:")
    for entry in tables_status:
        try:
            position = entry.get("position") or {}
            x = int(position.get("x"))
            y = int(position.get("y"))
            remaining = entry.get("remaining_capacity")
            remaining_by_type = entry.get("remaining_by_type") or {}
            prev_entry = prev_map.get((x, y), {})
            prev_remaining = prev_entry.get("remaining_capacity")
            prev_by_type = prev_entry.get("remaining_by_type") or {}
            parts = []
            for resource_key in ("wood", "sand", "stone"):
                if resource_key in remaining_by_type:
                    parts.append(
                        f"{resource_key}={remaining_by_type.get(resource_key)}{_fmt_delta(remaining_by_type.get(resource_key), prev_by_type.get(resource_key))}"
                    )
            lines.append(f"  T@({x},{y}) total={remaining}{_fmt_delta(remaining, prev_remaining)}")
            if parts:
                lines.append("  " + ", ".join(parts))
        except Exception:
            continue
    return lines


def _build_hud_panel_model(info_pairs, legend_items, tables_status_lines, width):
    sections = []

    mission_lines = []
    for label, value in info_pairs:
        mission_lines.extend(_format_key_value_lines(label, value, width))
    sections.append({"title": "MISSION DATA", "lines": mission_lines or ["(No mission data)"]})

    compact_legend = _compact_legend_items(legend_items, columns=2, gap=4)
    sections.append({"title": "LEGEND", "lines": compact_legend or ["(No legend)"]})

    if tables_status_lines and len(tables_status_lines) > 1:
        status_lines = []
        for raw_line in tables_status_lines[1:]:
            status_lines.extend(_wrap_plain_text(raw_line.strip(), width))
        sections.append({"title": "TABLES STATUS", "lines": status_lines})

    body_lines = []
    items = []
    for idx, section in enumerate(sections):
        if idx > 0:
            body_lines.append("")
            items.append({"type": "blank"})
        body_lines.append(Style.BRIGHT + section["title"] + Style.RESET_ALL)
        items.append({"type": "heading", "text": section["title"]})
        for line in section["lines"]:
            body_lines.append(line)
            items.append({"type": "text", "text": line})

    return {
        "kind": "text",
        "title": "MISSION HUD",
        "lines": body_lines,
        "plain_lines": [_strip_ansi(line) for line in body_lines],
        "width": max(width, max((get_visual_width(line) for line in body_lines), default=0)),
        "items": items,
    }


def _build_message_panel_model(entries, agent_message_colors_map, width):
    items = []
    body_lines = []
    wrap_width = max(12, width - 4)

    if not entries:
        body_lines.append("(No messages this round)")
        items.append({"type": "text", "text": "(No messages this round)"})
    else:
        for entry in entries:
            prefix_plain = entry["prefix"]
            prefix_color = agent_message_colors_map.get(entry.get("agent_id"), "")
            prefix_colored = f"{prefix_color}{prefix_plain}{Style.RESET_ALL}" if prefix_color else prefix_plain
            body_lines.append(prefix_colored)
            items.append({"type": "prefix", "text": prefix_plain, "color": prefix_color})
            for piece in _wrap_plain_text(entry.get("text", ""), wrap_width):
                body_lines.append("    " + piece)
                items.append({"type": "text", "text": "    " + piece})
            body_lines.append("")
            items.append({"type": "blank"})

        while body_lines and body_lines[-1] == "":
            body_lines.pop()
        while items and items[-1].get("type") == "blank":
            items.pop()

    return {
        "kind": "messages",
        "title": "Messages",
        "lines": body_lines,
        "plain_lines": [_strip_ansi(line) for line in body_lines],
        "width": max(width, max((get_visual_width(line) for line in body_lines), default=0)),
        "items": items,
        "entries": entries,
    }


def _build_grid_panel_model(title, grid, coord_map, carrying_ids, agent_message_colors_map, title_color=None):
    lines, width = _render_tactical_terminal_grid(grid, agent_message_colors_map, coord_map, carrying_ids)
    try:
        grid_np = np.array(grid, dtype=object)
        rows, cols = grid_np.shape if grid_np.ndim == 2 else (0, 0)
    except Exception:
        rows, cols = 0, 0
    return {
        "kind": "grid",
        "title": title,
        "title_color": title_color,
        "lines": lines,
        "plain_lines": [_strip_ansi(line) for line in lines],
        "width": width,
        "grid": grid,
        "coord_map": dict(coord_map or {}),
        "carrying_ids": set(carrying_ids or set()),
        "panel_padding": _grid_panel_padding(rows, cols, title),
    }


def _extract_step_context(step, info):
    grid_data = step.get("grid")
    agents_list = step.get("agents")
    score = step.get("score", "N/A")
    level = step.get("level", "N/A")
    coord_to_agent_id_map = {}
    agent_ids_in_step = set()
    carrying_ids = set()
    carry_pairs = []
    H_local = len(grid_data) if isinstance(grid_data, list) else 0
    coord_sys_local = str(step.get("coord_sys", "image")).strip().lower()
    agents_list_valid = isinstance(agents_list, list)

    if agents_list_valid:
        temp_carry = {}
        for agent in agents_list:
            if not isinstance(agent, dict):
                continue
            if all(k in agent for k in ("x", "y", "id")):
                try:
                    y_log = int(agent["y"])
                    x = int(agent["x"])
                    agent_id_str = str(agent["id"])
                    y = (H_local - 1 - y_log) if coord_sys_local in ("math", "bottom", "bl") and H_local > 0 else y_log
                    coord_to_agent_id_map[(y, x)] = agent_id_str
                    agent_ids_in_step.add(agent_id_str)
                    try:
                        if bool(agent.get("is_carrying")) or int(agent.get("carrying_qty", 0) or 0) > 0:
                            carrying_ids.add(agent_id_str)
                    except Exception:
                        pass
                except (ValueError, TypeError):
                    continue

            aid = str(agent.get("id", ""))
            if not aid:
                continue
            item = agent.get("carrying_item")
            try:
                qty = int(agent.get("carrying_qty", 0) or 0)
            except Exception:
                qty = 0
            temp_carry[aid] = f"{item}:{qty}" if (item and qty > 0) else "empty"

        for aid in sorted(temp_carry.keys(), key=sort_key):
            carry_pairs.append(f"{aid}={temp_carry[aid]}")

    return {
        "grid_data": grid_data,
        "agents_list_valid": agents_list_valid,
        "coord_to_agent_id_map": coord_to_agent_id_map,
        "agent_ids_in_step": agent_ids_in_step,
        "carrying_ids": carrying_ids,
        "carry_pairs": carry_pairs,
        "score": score,
        "level": level,
        "model_name": info.get("model", "N/A"),
        "num_agents_meta": info.get("num_agents", "N/A"),
        "num_agents_actual": len(coord_to_agent_id_map),
    }


def _build_frame_model(
    step,
    game_steps,
    current_step_index,
    total_steps,
    info,
    timestamp,
    views_by_round,
    messages_by_round,
    all_agent_ids_in_log,
    agent_message_colors_map,
    cmd_show_views,
    show_global_map_toggle,
    show_agent_views_toggle,
    show_messages_toggle,
    paused=False,
):
    del all_agent_ids_in_log
    context = _extract_step_context(step, info)
    round_num = step["round"]
    round_num_int = int(round_num)
    header_lines = ["> PAUSED <"] if paused else []

    primary_panel = None
    primary_grid_for_hud = None
    primary_coord_map = {}
    primary_mode = None
    secondary_view_panels = []

    if show_global_map_toggle:
        primary_mode = "Global"
        primary_grid_for_hud = context["grid_data"]
        primary_coord_map = context["coord_to_agent_id_map"]
        try:
            if context["grid_data"]:
                primary_panel = _build_grid_panel_model(
                    "Global Map",
                    context["grid_data"],
                    context["coord_to_agent_id_map"],
                    context["carrying_ids"],
                    agent_message_colors_map,
                )
            else:
                primary_panel = {
                    "kind": "text",
                    "title": "Global Error",
                    "lines": ["(No grid data)"],
                    "plain_lines": ["(No grid data)"],
                    "width": 18,
                    "items": [{"type": "text", "text": "(No grid data)"}],
                }
        except Exception as e:
            primary_panel = {
                "kind": "text",
                "title": "Global Error",
                "lines": [f"(Err global: {e})"],
                "plain_lines": [f"(Err global: {e})"],
                "width": 30,
                "items": [{"type": "text", "text": f"(Err global: {e})"}],
            }

    view_panels = []
    if cmd_show_views and show_agent_views_toggle:
        agent_views_this_round = views_by_round.get(round_num_int, {})
        if agent_views_this_round:
            agents_to_render_views = _sort_agent_ids_with_priority(
                agent_views_this_round.keys(), context["agent_ids_in_step"]
            )
            for agent_id in agents_to_render_views:
                view_grid = agent_views_this_round.get(agent_id)
                if not view_grid:
                    continue
                try:
                    view_panels.append(
                        _build_grid_panel_model(
                            f"View {agent_id}",
                            view_grid,
                            {},
                            set(),
                            agent_message_colors_map,
                            title_color=agent_message_colors_map.get(agent_id),
                        )
                    )
                except Exception as e:
                    view_panels.append(
                        {
                            "kind": "text",
                            "title": f"View {agent_id} Error",
                            "lines": [f"(Err view {agent_id}: {e})"],
                            "plain_lines": [f"(Err view {agent_id}: {e})"],
                            "width": 30,
                            "items": [{"type": "text", "text": f"(Err view {agent_id}: {e})"}],
                        }
                    )

    if primary_panel is None and view_panels:
        primary_panel = view_panels.pop(0)
        primary_grid_for_hud = primary_panel.get("grid")
        primary_coord_map = primary_panel.get("coord_map", {})
        primary_mode = "Local"

    secondary_view_panels.extend(view_panels)
    tables_status_lines = _build_tables_status_lines(step, game_steps, current_step_index)

    hud_panel = None
    if primary_panel is not None:
        legend_items = _build_legend_items(
            _collect_seen_symbols(
                primary_grid_for_hud,
                primary_coord_map,
                context["carrying_ids"] if primary_mode == "Global" else set(),
            )
        )
        info_pairs = _build_hud_info_pairs(
            current_step_index,
            total_steps,
            round_num,
            context["score"],
            primary_grid_for_hud,
            context["num_agents_actual"],
            context["model_name"],
            context["carry_pairs"],
        )
        hud_panel = _build_hud_panel_model(info_pairs, legend_items, tables_status_lines, TERMINAL_HUD_WIDTH)

    message_panel = None
    if show_messages_toggle:
        message_entries = _build_message_entries(
            step,
            messages_by_round,
            round_num_int,
            context["agent_ids_in_step"],
        )
        message_panel = _build_message_panel_model(message_entries, agent_message_colors_map, TERMINAL_MESSAGE_WIDTH)
    else:
        message_entries = []

    return {
        "header_lines": header_lines,
        "primary_panel": primary_panel,
        "hud_panel": hud_panel,
        "message_panel": message_panel,
        "secondary_view_panels": secondary_view_panels,
        "show_global_map_toggle": show_global_map_toggle,
        "show_agent_views_toggle": show_agent_views_toggle,
        "show_messages_toggle": show_messages_toggle,
        "cmd_show_views": cmd_show_views,
        "tables_status_lines": tables_status_lines,
        "message_entries": message_entries,
    }


def _panel_to_terminal_lines(panel):
    if not panel:
        return None
    if panel.get("kind") == "grid":
        padding = panel.get("panel_padding", {})
        horizontal_pad = " " * max(0, int(padding.get("terminal_horizontal", 1)))
        vertical_pad = [""] * max(0, int(padding.get("terminal_vertical", 0)))
        body_lines = vertical_pad + [f"{horizontal_pad}{line}{horizontal_pad}" for line in panel["lines"]] + vertical_pad
        inner_width = max((get_visual_width(line) for line in body_lines), default=panel.get("width", 0))
        return _build_terminal_panel(panel["title"], body_lines, inner_width)
    return _build_terminal_panel(panel["title"], panel["lines"], panel["width"])


def _render_secondary_terminal_rows(panels, max_grids_per_row_terminal):
    if not panels:
        return []
    rows = []
    effective_max_grids = max(1, max_grids_per_row_terminal)
    num_chunks = math.ceil(len(panels) / effective_max_grids)
    for chunk_index in range(num_chunks):
        start_index = chunk_index * effective_max_grids
        end_index = start_index + effective_max_grids
        current_chunk = panels[start_index:end_index]
        if not current_chunk:
            continue
        panel_lines = [_panel_to_terminal_lines(panel) for panel in current_chunk]
        combined = _combine_terminal_columns(panel_lines, separator="  ")
        if chunk_index > 0 and rows:
            rows.append("")
        rows.extend(combined)
    return rows


def _render_terminal_frame(frame_model, max_grids_per_row_terminal, paused):
    output_lines = []
    for line in frame_model["header_lines"]:
        if paused and line == "> PAUSED <":
            output_lines.append(f"{Style.BRIGHT}{Fore.YELLOW}> PAUSED <{Style.RESET_ALL}")
        else:
            output_lines.append(line)

    top_lines = _layout_terminal_panels(
        _panel_to_terminal_lines(frame_model["primary_panel"]),
        _panel_to_terminal_lines(frame_model["hud_panel"]) if frame_model["primary_panel"] is not None else None,
        _panel_to_terminal_lines(frame_model["message_panel"]),
        terminal_width=shutil.get_terminal_size(fallback=(160, 40)).columns,
    )
    if top_lines:
        output_lines.extend(top_lines)
    elif frame_model["show_global_map_toggle"] or (
        frame_model["cmd_show_views"] and frame_model["show_agent_views_toggle"]
    ):
        output_lines.append("(No grids selected/found)")

    secondary_rows = _render_secondary_terminal_rows(
        frame_model["secondary_view_panels"], max_grids_per_row_terminal
    )
    if secondary_rows:
        if output_lines:
            output_lines.append("")
        output_lines.extend(secondary_rows)

    if not output_lines and not frame_model["show_messages_toggle"]:
        output_lines.append("(No grids selected/found)")

    return output_lines


def _check_video_dependencies():
    missing = []
    if Image is None or ImageDraw is None or ImageFont is None:
        missing.append("pillow")
    if imageio is None:
        missing.append("imageio")
    if importlib.util.find_spec("imageio_ffmpeg") is None:
        missing.append("imageio-ffmpeg")
    return missing


def _load_monospace_font(size, bold=False):
    key = (int(size), bool(bold))
    if key in FONT_CACHE:
        return FONT_CACHE[key]

    if ImageFont is None:
        raise RuntimeError("Pillow is not available")

    for candidate in FONT_CANDIDATES[bool(bold)]:
        if os.path.exists(candidate):
            try:
                FONT_CACHE[key] = ImageFont.truetype(candidate, int(size))
                return FONT_CACHE[key]
            except Exception:
                continue

    FONT_CACHE[key] = ImageFont.load_default()
    return FONT_CACHE[key]


def _text_size(text, font):
    sample = text if text else " "
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(sample)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    return font.getsize(sample)


def _line_height(font):
    return _text_size("Ag", font)[1]


def _ensure_even(value):
    value = int(value)
    return value if value % 2 == 0 else value + 1


def _colorama_to_rgb(color_code, default):
    return COLORAMA_RGB.get(color_code, default)


def _select_cell_size(rows, cols):
    max_dim = max(rows, cols)
    if max_dim >= 18:
        return 22
    if max_dim >= 15:
        return 24
    if max_dim >= 12:
        return 26
    return 30


def _video_cell_style(original_cell_str, agent_id_at_coord, agent_message_colors_map, carrying_ids):
    theme = VIDEO_THEME
    bg = theme["empty_cell"]
    fg = theme["text"]

    if agent_id_at_coord and agent_id_at_coord in agent_message_colors_map:
        agent_color = agent_message_colors_map[agent_id_at_coord]
        if agent_id_at_coord in (carrying_ids or set()) or original_cell_str == "A":
            back_color, text_color = AGENT_GRID_COLORS_MAP.get(agent_color, DEFAULT_GRID_AGENT_COLOR)
            return _colorama_to_rgb(back_color, bg), _colorama_to_rgb(text_color, fg)
        return bg, _colorama_to_rgb(agent_color, fg)

    if original_cell_str == "P":
        return _colorama_to_rgb(Back.WHITE, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "Y":
        return _colorama_to_rgb(Back.CYAN, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "W":
        return _colorama_to_rgb(Back.RED, bg), _colorama_to_rgb(Fore.WHITE, fg)
    if original_cell_str == "M":
        return _colorama_to_rgb(Back.YELLOW, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "R":
        return _colorama_to_rgb(Back.BLUE, bg), _colorama_to_rgb(Fore.WHITE, fg)
    if original_cell_str == "B":
        return _colorama_to_rgb(Back.YELLOW, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "X":
        return _colorama_to_rgb(Back.MAGENTA, bg), _colorama_to_rgb(Fore.WHITE, fg)
    if original_cell_str == "A":
        back_color, text_color = DEFAULT_GRID_AGENT_COLOR
        return _colorama_to_rgb(back_color, bg), _colorama_to_rgb(text_color, fg)
    if original_cell_str == "G":
        return _colorama_to_rgb(Back.GREEN, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "F":
        return _colorama_to_rgb(Back.LIGHTGREEN_EX, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "T":
        return _colorama_to_rgb(Back.MAGENTA, bg), _colorama_to_rgb(Fore.WHITE, fg)
    if original_cell_str == "w":
        return _colorama_to_rgb(Back.YELLOW, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "s":
        return _colorama_to_rgb(Back.LIGHTYELLOW_EX, bg), _colorama_to_rgb(Fore.BLACK, fg)
    if original_cell_str == "S":
        return _colorama_to_rgb(Back.WHITE, bg), _colorama_to_rgb(Fore.BLACK, fg)
    return bg, fg


def _video_cell_display(original_cell_str, agent_id_at_coord):
    if agent_id_at_coord:
        match = re.search(r"\d+$", agent_id_at_coord)
        return match.group()[-2:] if match else "?"
    return original_cell_str if str(original_cell_str).strip() else "."


def _measure_grid_panel(panel, fonts):
    theme = VIDEO_THEME
    title_font = fonts["title"]
    axis_font = fonts["small"]
    try:
        grid_np = np.array(panel.get("grid"), dtype=object)
        if grid_np.ndim != 2:
            raise ValueError("invalid grid")
        rows, cols = grid_np.shape
    except Exception:
        rows, cols = 1, 1

    cell_size = _select_cell_size(rows, cols)
    cell_font = _load_monospace_font(max(14, int(cell_size * 0.58)), bold=True)
    row_label = f"{max(0, rows - 1):02d}" if rows - 1 < 100 else str(max(0, rows - 1))
    row_label_width = max(_text_size(row_label, axis_font)[0], 26)
    padding_cfg = panel.get("panel_padding", {})
    inner_padding = int(padding_cfg.get("video_padding", theme["padding"]))
    label_gap = int(padding_cfg.get("label_gap", 10))
    axis_gap = int(padding_cfg.get("axis_gap", 6))
    axis_height = _line_height(axis_font) + axis_gap + 2
    title_height = _line_height(title_font) + theme["title_padding_y"] * 2
    content_width = row_label_width + label_gap + cols * cell_size
    content_height = rows * cell_size + axis_height
    title_width = _text_size(panel["title"], title_font)[0]
    width = max(content_width + inner_padding * 2, title_width + theme["padding"] * 2)
    height = title_height + content_height + inner_padding * 2
    return {
        "width": width,
        "height": height,
        "rows": rows,
        "cols": cols,
        "cell_size": cell_size,
        "cell_font": cell_font,
        "axis_font": axis_font,
        "title_font": title_font,
        "row_label_width": row_label_width,
        "title_height": title_height,
        "inner_padding": inner_padding,
        "label_gap": label_gap,
        "axis_gap": axis_gap,
    }


def _measure_text_panel(panel, fonts):
    theme = VIDEO_THEME
    title_font = fonts["title"]
    text_font = fonts["text"]
    heading_font = fonts["heading"]
    width = _text_size(panel["title"], title_font)[0]
    height = 0
    for item in panel.get("items", []):
        if item.get("type") == "blank":
            height += theme["section_gap"]
            continue
        font = heading_font if item.get("type") == "heading" else text_font
        line_width, _ = _text_size(item.get("text", ""), font)
        width = max(width, line_width)
        height += _line_height(font) + theme["line_gap"]
    if not panel.get("items"):
        height += _line_height(text_font)
    title_height = _line_height(title_font) + theme["title_padding_y"] * 2
    total_width = width + theme["padding"] * 2
    total_height = title_height + height + theme["padding"] * 2
    return {
        "width": total_width,
        "height": total_height,
        "title_height": title_height,
        "title_font": title_font,
        "text_font": text_font,
        "heading_font": heading_font,
    }


def _measure_panel(panel, fonts):
    if panel["kind"] == "grid":
        return _measure_grid_panel(panel, fonts)
    return _measure_text_panel(panel, fonts)


def _make_panel_frame(draw, x, y, width, height, title, title_font, title_color):
    theme = VIDEO_THEME
    title_height = _line_height(title_font) + theme["title_padding_y"] * 2
    draw.rounded_rectangle((x, y, x + width, y + height), radius=12, fill=theme["panel_bg"], outline=theme["panel_border"], width=2)
    draw.rectangle((x, y, x + width, y + title_height), fill=theme["title_bg"], outline=theme["panel_border"], width=2)
    draw.text((x + theme["title_padding_x"], y + theme["title_padding_y"]), title, font=title_font, fill=title_color)
    return title_height


def _draw_grid_panel(draw, image, panel, x, y, spec, agent_message_colors_map):
    del image
    theme = VIDEO_THEME
    title_color = _colorama_to_rgb(panel.get("title_color"), theme["title_text"])
    _make_panel_frame(draw, x, y, spec["width"], spec["height"], panel["title"], spec["title_font"], title_color)

    grid_np = np.array(panel.get("grid"), dtype=object)
    rows, cols = spec["rows"], spec["cols"]
    base_x = x + spec["inner_padding"]
    base_y = y + spec["title_height"] + spec["inner_padding"]
    axis_font = spec["axis_font"]
    cell_font = spec["cell_font"]
    cell_size = spec["cell_size"]
    label_width = spec["row_label_width"]
    row_label_height = _line_height(axis_font)

    for row_idx in range(rows):
        y_label = f"{rows - 1 - row_idx:02d}" if rows - 1 < 100 else str(rows - 1 - row_idx)
        label_w, _ = _text_size(y_label, axis_font)
        label_x = base_x + label_width - label_w
        label_y = base_y + row_idx * cell_size + max(0, (cell_size - row_label_height) // 2)
        draw.text((label_x, label_y), y_label, font=axis_font, fill=theme["muted"])

        cell_x0 = base_x + label_width + spec["label_gap"]
        for col_idx in range(cols):
            cell = grid_np[row_idx, col_idx]
            original_cell_str = str(cell) if cell is not None and str(cell).strip() != "" else "."
            agent_id_at_coord = panel.get("coord_map", {}).get((row_idx, col_idx))
            fill_color, text_color = _video_cell_style(
                original_cell_str,
                agent_id_at_coord,
                agent_message_colors_map,
                panel.get("carrying_ids", set()),
            )
            x0 = cell_x0 + col_idx * cell_size
            y0 = base_y + row_idx * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size
            draw.rectangle((x0, y0, x1, y1), fill=fill_color, outline=theme["cell_border"], width=1)
            display_text = _video_cell_display(original_cell_str, agent_id_at_coord)
            text_w, text_h = _text_size(display_text, cell_font)
            text_x = x0 + max(0, (cell_size - text_w) // 2)
            text_y = y0 + max(0, (cell_size - text_h) // 2)
            draw.text((text_x, text_y), display_text, font=cell_font, fill=text_color)

    axis_y = base_y + rows * cell_size + spec["axis_gap"]
    cell_x0 = base_x + label_width + spec["label_gap"]
    for col_idx in range(cols):
        label = str(col_idx % 100)
        label_w, _ = _text_size(label, axis_font)
        label_x = cell_x0 + col_idx * cell_size + max(0, (cell_size - label_w) // 2)
        draw.text((label_x, axis_y), label, font=axis_font, fill=theme["muted"])


def _draw_text_panel(draw, panel, x, y, spec):
    theme = VIDEO_THEME
    _make_panel_frame(draw, x, y, spec["width"], spec["height"], panel["title"], spec["title_font"], theme["title_text"])
    current_y = y + spec["title_height"] + theme["padding"]
    text_x = x + theme["padding"]
    for item in panel.get("items", []):
        item_type = item.get("type")
        if item_type == "blank":
            current_y += theme["section_gap"]
            continue
        if item_type == "heading":
            font = spec["heading_font"]
            color = theme["heading"]
        elif item_type == "prefix":
            font = spec["text_font"]
            color = _colorama_to_rgb(item.get("color"), theme["text"])
        else:
            font = spec["text_font"]
            color = theme["text"]
        text = item.get("text", "")
        draw.text((text_x, current_y), text, font=font, fill=color)
        current_y += _line_height(font) + theme["line_gap"]


def _build_video_layout(frame_model, fonts, max_grids_per_row_terminal):
    theme = VIDEO_THEME
    header_specs = []
    header_width = 0
    header_height = 0
    for line in frame_model["header_lines"]:
        font = fonts["header_pause"] if line == "> PAUSED <" else fonts["header"]
        line_width, line_height = _text_size(line, font)
        header_specs.append({"text": line, "font": font, "width": line_width, "height": line_height})
        header_width = max(header_width, line_width)
        header_height += line_height + theme["line_gap"]
    if header_specs:
        header_height += theme["header_gap"]

    top_panels = [panel for panel in (frame_model["primary_panel"], frame_model["hud_panel"], frame_model["message_panel"]) if panel]
    top_specs = [{"panel": panel, "spec": _measure_panel(panel, fonts)} for panel in top_panels]
    top_row_width = 0
    top_row_height = 0
    if top_specs:
        top_row_width = sum(item["spec"]["width"] for item in top_specs) + theme["gap"] * max(0, len(top_specs) - 1)
        top_row_height = max(item["spec"]["height"] for item in top_specs)

    secondary_rows = []
    secondary_panels = frame_model["secondary_view_panels"]
    effective_max_grids = max(1, max_grids_per_row_terminal)
    for chunk_index in range(math.ceil(len(secondary_panels) / effective_max_grids)):
        start_index = chunk_index * effective_max_grids
        end_index = start_index + effective_max_grids
        chunk = secondary_panels[start_index:end_index]
        measured = [{"panel": panel, "spec": _measure_panel(panel, fonts)} for panel in chunk]
        if not measured:
            continue
        row_width = sum(item["spec"]["width"] for item in measured) + theme["gap"] * max(0, len(measured) - 1)
        row_height = max(item["spec"]["height"] for item in measured)
        secondary_rows.append({"items": measured, "width": row_width, "height": row_height})

    content_width = max([header_width, top_row_width] + [row["width"] for row in secondary_rows] + [0])
    total_height = header_height
    if top_specs:
        total_height += top_row_height
    if secondary_rows:
        if top_specs:
            total_height += theme["row_gap"]
        for row_index, row in enumerate(secondary_rows):
            total_height += row["height"]
            if row_index < len(secondary_rows) - 1:
                total_height += theme["row_gap"]

    return {
        "header_specs": header_specs,
        "top_specs": top_specs,
        "top_row_width": top_row_width,
        "top_row_height": top_row_height,
        "secondary_rows": secondary_rows,
        "width": theme["margin"] * 2 + content_width,
        "height": theme["margin"] * 2 + total_height,
    }


def _render_video_frame(frame_model, layout, canvas_size, fonts, agent_message_colors_map):
    theme = VIDEO_THEME
    canvas_width, canvas_height = canvas_size
    image = Image.new("RGB", (canvas_width, canvas_height), theme["background"])
    draw = ImageDraw.Draw(image)

    current_y = theme["margin"]
    for header in layout["header_specs"]:
        fill = theme["heading"] if header["text"] == "> PAUSED <" else theme["text"]
        draw.text((theme["margin"], current_y), header["text"], font=header["font"], fill=fill)
        current_y += header["height"] + theme["line_gap"]
    if layout["header_specs"]:
        current_y += theme["header_gap"] - theme["line_gap"]

    if layout["top_specs"]:
        row_x = max(theme["margin"], (canvas_width - layout["top_row_width"]) // 2)
        for item in layout["top_specs"]:
            panel = item["panel"]
            spec = item["spec"]
            panel_y = current_y + max(0, (layout["top_row_height"] - spec["height"]) // 2)
            if panel["kind"] == "grid":
                _draw_grid_panel(draw, image, panel, row_x, panel_y, spec, agent_message_colors_map)
            else:
                _draw_text_panel(draw, panel, row_x, panel_y, spec)
            row_x += spec["width"] + theme["gap"]
        current_y += layout["top_row_height"]

    if layout["secondary_rows"]:
        if layout["top_specs"]:
            current_y += theme["row_gap"]
        for row_index, row in enumerate(layout["secondary_rows"]):
            row_x = max(theme["margin"], (canvas_width - row["width"]) // 2)
            for item in row["items"]:
                panel = item["panel"]
                spec = item["spec"]
                panel_y = current_y + max(0, (row["height"] - spec["height"]) // 2)
                if panel["kind"] == "grid":
                    _draw_grid_panel(draw, image, panel, row_x, panel_y, spec, agent_message_colors_map)
                else:
                    _draw_text_panel(draw, panel, row_x, panel_y, spec)
                row_x += spec["width"] + theme["gap"]
            current_y += row["height"]
            if row_index < len(layout["secondary_rows"]) - 1:
                current_y += theme["row_gap"]

    return image


def export_video(
    game_steps,
    agent_message_colors_map,
    views_by_round,
    all_agent_ids_in_log,
    info,
    timestamp,
    cmd_show_views,
    messages_by_round,
    video_file,
    fps,
    max_grids_per_row_terminal,
):
    missing = _check_video_dependencies()
    if missing:
        print("Error: video export dependencies are missing: " + ", ".join(missing))
        print("Install them with: pip install pillow imageio imageio-ffmpeg")
        return False

    output_dir = os.path.dirname(os.path.abspath(video_file))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    frame_models = []
    total_steps = len(game_steps)
    for current_step_index, step in enumerate(game_steps):
        if not isinstance(step, dict) or "round" not in step:
            print(f"Skipping invalid step at index {current_step_index}")
            continue
        try:
            frame_models.append(
                _build_frame_model(
                    step,
                    game_steps,
                    current_step_index,
                    total_steps,
                    info,
                    timestamp,
                    views_by_round,
                    messages_by_round,
                    all_agent_ids_in_log,
                    agent_message_colors_map,
                    cmd_show_views,
                    True,
                    True,
                    True,
                    paused=False,
                )
            )
        except Exception as e:
            print(f"Error preparing frame {current_step_index + 1}: {e}")

    if not frame_models:
        print("Error: no valid frames were prepared for video export.")
        return False

    fonts = {
        "title": _load_monospace_font(20, bold=True),
        "heading": _load_monospace_font(16, bold=True),
        "text": _load_monospace_font(15, bold=False),
        "small": _load_monospace_font(14, bold=False),
        "header": _load_monospace_font(16, bold=False),
        "header_pause": _load_monospace_font(18, bold=True),
    }

    layouts = [_build_video_layout(frame_model, fonts, max_grids_per_row_terminal) for frame_model in frame_models]
    canvas_width = _ensure_even(max(layout["width"] for layout in layouts))
    canvas_height = _ensure_even(max(layout["height"] for layout in layouts))

    print(f"Exporting {len(frame_models)} frames to video: {video_file}")
    writer = None
    try:
        writer = imageio.get_writer(video_file, fps=fps, codec="libx264", macro_block_size=None)
        for index, (frame_model, layout) in enumerate(zip(frame_models, layouts), start=1):
            frame_image = _render_video_frame(frame_model, layout, (canvas_width, canvas_height), fonts, agent_message_colors_map)
            writer.append_data(np.asarray(frame_image))
            print(f"Wrote frame {index}/{len(frame_models)}")
    except Exception as e:
        print(f"Error exporting video: {e}")
        return False
    finally:
        if writer is not None:
            writer.close()

    print(f"Video export complete: {video_file}")
    return True


def _newest_file(paths):
    files = [path for path in paths if os.path.isfile(path)]
    if not files:
        return None
    return max(files, key=lambda path: (os.path.getmtime(path), path))


def _find_game_log(log_path):
    if os.path.isfile(log_path):
        if os.path.basename(log_path).startswith("game_log_") and log_path.endswith(".json"):
            return os.path.abspath(log_path)
        print(f"{Fore.RED}Expected a game_log_*.json file, got: {log_path}")
        sys.exit(1)

    if not os.path.isdir(log_path):
        print(f"{Fore.RED}Log path not found: {log_path}")
        sys.exit(1)

    direct = _newest_file(
        os.path.join(log_path, name)
        for name in os.listdir(log_path)
        if name.startswith("game_log_") and name.endswith(".json")
    )
    if direct:
        return os.path.abspath(direct)

    candidates = []
    for root, _, files in os.walk(log_path):
        for name in files:
            if name.startswith("game_log_") and name.endswith(".json"):
                candidates.append(os.path.join(root, name))
    latest = _newest_file(candidates)
    if latest:
        return os.path.abspath(latest)

    print(f"{Fore.RED}No game_log_*.json found under: {log_path}")
    sys.exit(1)


def _resolve_logged_path(raw_path, log_dir):
    if not raw_path:
        return None
    if os.path.isabs(raw_path) and os.path.exists(raw_path):
        return raw_path
    candidates = [
        os.path.join(log_dir, os.path.basename(raw_path)),
        os.path.abspath(raw_path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _load_meta_for_game(log_dir, game_log_path):
    meta_log_path = os.path.join(log_dir, "meta_log.json")
    if not os.path.exists(meta_log_path):
        return os.path.basename(game_log_path).removeprefix("game_log_").removesuffix(".json"), {}

    try:
        with open(meta_log_path, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        print(f"{Fore.YELLOW}Warn: could not read meta log {meta_log_path}: {e}")
        return os.path.basename(game_log_path).removeprefix("game_log_").removesuffix(".json"), {}

    if not isinstance(meta, dict) or not meta:
        return os.path.basename(game_log_path).removeprefix("game_log_").removesuffix(".json"), {}

    game_base = os.path.basename(game_log_path)
    for timestamp, info in meta.items():
        if not isinstance(info, dict):
            continue
        logged_game = _resolve_logged_path((info.get("log_files") or {}).get("game_log"), log_dir)
        if logged_game and os.path.basename(logged_game) == game_base:
            return str(timestamp), info

    stem_timestamp = game_base.removeprefix("game_log_").removesuffix(".json")
    if stem_timestamp in meta and isinstance(meta[stem_timestamp], dict):
        return stem_timestamp, meta[stem_timestamp]

    timestamp = next(iter(meta))
    info = meta.get(timestamp) if isinstance(meta.get(timestamp), dict) else {}
    return str(timestamp), info


def _find_agent_log(log_dir, game_log_path, timestamp, info):
    logged_agent = _resolve_logged_path((info.get("log_files") or {}).get("agent_log"), log_dir) if isinstance(info, dict) else None
    if logged_agent:
        return logged_agent

    exact = os.path.join(log_dir, f"agent_log_{timestamp}.json")
    if os.path.exists(exact):
        return exact

    game_suffix = os.path.basename(game_log_path).removeprefix("game_log_")
    same_suffix = os.path.join(log_dir, f"agent_log_{game_suffix}")
    if os.path.exists(same_suffix):
        return same_suffix

    return _newest_file(
        os.path.join(log_dir, name)
        for name in os.listdir(log_dir)
        if name.startswith("agent_log_") and name.endswith(".json")
    )


def _filter_game_steps(game_steps, start_round=None, end_round=None, every=1):
    every = max(1, int(every or 1))
    filtered = []
    for step in game_steps:
        if not isinstance(step, dict):
            continue
        try:
            round_num = int(step.get("round"))
        except Exception:
            continue
        if start_round is not None and round_num < int(start_round):
            continue
        if end_round is not None and round_num > int(end_round):
            continue
        filtered.append(step)
    return filtered[::every]


def _load_logs(log_path):
    game_log_path = _find_game_log(log_path)
    log_dir = os.path.dirname(game_log_path)
    timestamp, info = _load_meta_for_game(log_dir, game_log_path)
    agent_log_path = _find_agent_log(log_dir, game_log_path, timestamp, info)
    print(f"{Style.BRIGHT}Loading game: {timestamp}{Style.RESET_ALL}")
    print(f"Game log: {game_log_path}")
    if agent_log_path:
        print(f"Agent log: {agent_log_path}")

    game_steps = []
    messages_by_round = defaultdict(dict)
    views_by_round = defaultdict(dict)
    all_agent_ids_in_log = set()

    try:
        with open(game_log_path, encoding="utf-8") as f:
            game_steps = json.load(f)
        if not game_steps:
            print(f"{Fore.RED}Game log empty.")
            sys.exit(1)

        if agent_log_path and os.path.exists(agent_log_path):
            with open(agent_log_path, encoding="utf-8") as f:
                agent_records = json.load(f)
            for record in agent_records:
                if isinstance(record, dict) and "round" in record and "agent_id" in record:
                    try:
                        round_num_int = int(record["round"])
                        agent_id = str(record["agent_id"])
                        all_agent_ids_in_log.add(agent_id)
                        msg = record.get("message")
                        view = record.get("view")
                        if msg:
                            messages_by_round[round_num_int][agent_id] = msg
                        if isinstance(view, list) and all(isinstance(row, list) for row in view):
                            views_by_round[round_num_int][agent_id] = view
                    except (ValueError, TypeError):
                        pass
        else:
            print(f"{Fore.YELLOW}Warn: Agent log missing.")
    except Exception as e:
        print(f"{Fore.RED}Fatal Err loading logs: {e}")
        sys.exit(1)

    return timestamp, info, game_steps, messages_by_round, views_by_round, all_agent_ids_in_log


def _build_agent_color_map(all_agent_ids_in_log):
    agent_message_colors_map = {}
    try:
        sorted_agent_ids_list = sorted(list(all_agent_ids_in_log), key=sort_key)
    except Exception:
        sorted_agent_ids_list = sorted(list(all_agent_ids_in_log))
    num_unique_colors = len(AGENT_MESSAGE_COLORS)
    if num_unique_colors > 0:
        for i, agent_id in enumerate(sorted_agent_ids_list):
            agent_message_colors_map[agent_id] = AGENT_MESSAGE_COLORS[i % num_unique_colors]
    return agent_message_colors_map


def _print_terminal_screen(frame_model, paused, max_grids_per_row_terminal):
    print("\033[H\033[J", end="")
    output_lines = _render_terminal_frame(frame_model, max_grids_per_row_terminal, paused)
    for line in output_lines:
        print(line)

    g_stat = f"{Fore.GREEN}ON{Style.RESET_ALL}" if frame_model["show_global_map_toggle"] else f"{Fore.RED}OFF{Style.RESET_ALL}"
    a_stat = f"{Fore.GREEN}ON{Style.RESET_ALL}" if frame_model["show_agent_views_toggle"] else f"{Fore.RED}OFF{Style.RESET_ALL}"
    m_stat = f"{Fore.GREEN}ON{Style.RESET_ALL}" if frame_model["show_messages_toggle"] else f"{Fore.RED}OFF{Style.RESET_ALL}"
    view_toggle_hint = (
        f"[A]gViews:{a_stat}" if frame_model["cmd_show_views"] else f"{Fore.LIGHTBLACK_EX}(Views disabld){Style.RESET_ALL}"
    )
    print("." * 30)
    print(f"[G]lobal:{g_stat} | {view_toggle_hint} | [M]sgs:{m_stat}")
    print("[Space] Pause | [<-] Prev | [->] Next | [Q] Quit")


def main():
    parser = argparse.ArgumentParser(description="Replay game logs with interactive controls and pure-Python video export.")
    parser.add_argument(
        "log_path",
        nargs="?",
        help="Run directory, game_log_*.json file, or parent log directory. Defaults to --log-dir.",
    )
    parser.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR, help=f"Log directory (default: {DEFAULT_LOG_DIR})")
    parser.add_argument("--time", type=float, default=DEFAULT_TIME, help="Time delay (inactive)")
    parser.add_argument("--show-views", "-v", action="store_true", help="Allow display/toggle of individual agent views.")
    parser.add_argument(
        "--max-grids",
        type=int,
        default=DEFAULT_MAX_GRIDS_PER_ROW,
        help=f"Max AGENT grids per horizontal row in terminal (default: {DEFAULT_MAX_GRIDS_PER_ROW}).",
    )
    parser.add_argument("--debug", action="store_true", help="Print debug information.")
    parser.add_argument("--export-video", action="store_true", help="Export all frames directly to an MP4 video and exit.")
    parser.add_argument("--video-file", type=str, default="replay.mp4", help="Output MP4 path for --export-video.")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second for exported video.")
    parser.add_argument("--start-round", type=int, help="First round to include.")
    parser.add_argument("--end-round", type=int, help="Last round to include.")
    parser.add_argument("--every", type=int, default=1, help="Use every Nth frame.")
    args = parser.parse_args()

    log_dir = args.log_path or args.log_dir
    max_grids_per_row_terminal = args.max_grids
    debug_mode = args.debug
    cmd_show_views = args.show_views

    print(
        f"Log Dir: {log_dir}, Allow Views: {cmd_show_views}, Max Grids/Row (Term): {max_grids_per_row_terminal}, Debug: {debug_mode}"
    )
    print("." * 30)
    time.sleep(0.2)

    timestamp, info, game_steps, messages_by_round, views_by_round, all_agent_ids_in_log = _load_logs(log_dir)
    game_steps = _filter_game_steps(game_steps, args.start_round, args.end_round, args.every)
    if not game_steps:
        print(f"{Fore.RED}No frames selected.")
        sys.exit(1)
    agent_message_colors_map = _build_agent_color_map(all_agent_ids_in_log)

    if args.export_video:
        success = export_video(
            game_steps,
            agent_message_colors_map,
            views_by_round,
            all_agent_ids_in_log,
            info,
            timestamp,
            cmd_show_views,
            messages_by_round,
            args.video_file,
            args.fps,
            max_grids_per_row_terminal,
        )
        sys.exit(0 if success else 1)

    if readchar is None:
        print(f"{Fore.RED}Error: The 'readchar' library is required for interactive mode.")
        print("Please install it using: pip install readchar")
        sys.exit(1)

    current_step_index = 0
    paused = True
    show_global_map_toggle = True
    show_agent_views_toggle = True
    show_messages_toggle = True

    while True:
        if current_step_index < 0:
            current_step_index = 0
        if current_step_index >= len(game_steps):
            current_step_index = len(game_steps) - 1

        step = game_steps[current_step_index]
        if not isinstance(step, dict) or "round" not in step:
            print(f"{Fore.YELLOW}Invalid step data at index {current_step_index}. Skipping.{Style.RESET_ALL}")
            if current_step_index < len(game_steps) - 1:
                current_step_index += 1
                continue
            print(f"{Fore.RED}Cannot proceed from invalid step.{Style.RESET_ALL}")
            break

        try:
            frame_model = _build_frame_model(
                step,
                game_steps,
                current_step_index,
                len(game_steps),
                info,
                timestamp,
                views_by_round,
                messages_by_round,
                all_agent_ids_in_log,
                agent_message_colors_map,
                cmd_show_views,
                show_global_map_toggle,
                show_agent_views_toggle,
                show_messages_toggle,
                paused=paused,
            )
        except Exception as e:
            print(f"{Fore.RED}Error rendering frame {current_step_index + 1}: {e}{Style.RESET_ALL}")
            break

        _print_terminal_screen(frame_model, paused, max_grids_per_row_terminal)
        sys.stdout.flush()

        try:
            key = readchar.readkey()
            key_lower = key.lower()
            if debug_mode:
                print(f"DEBUG: Key pressed: {key!r} | Lower: {key_lower!r}")
                sys.stdout.flush()
                time.sleep(0.1)
        except KeyboardInterrupt:
            key = "\x03"
            key_lower = "\x03"

        if key_lower == "q" or key == "\x03":
            print("\nExiting.")
            break
        if key == readchar.key.SPACE:
            paused = not paused
            continue
        if key == readchar.key.RIGHT or key == ARROW_RIGHT:
            if current_step_index < len(game_steps) - 1:
                current_step_index += 1
            else:
                print(f"{Fore.YELLOW}Already at last frame!{Style.RESET_ALL}")
                time.sleep(0.2)
            continue
        if key == readchar.key.LEFT or key == ARROW_LEFT:
            if current_step_index > 0:
                current_step_index -= 1
            else:
                print(f"{Fore.YELLOW}Already at first frame!{Style.RESET_ALL}")
                time.sleep(0.2)
            continue
        if key_lower == "g":
            show_global_map_toggle = not show_global_map_toggle
            continue
        if key_lower == "a" and cmd_show_views:
            show_agent_views_toggle = not show_agent_views_toggle
            continue
        if key_lower == "m":
            show_messages_toggle = not show_messages_toggle
            continue

    print("Replay finished.")


if __name__ == "__main__":
    main()
