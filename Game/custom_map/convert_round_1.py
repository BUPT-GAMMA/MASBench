"""
轻量版地图→元数据骨架生成器（convert_round_1）

功能：
- 从输入文件中读取 ASCII 地图（即使后面已有 #METADATA/#AGENT 等段落也可读取，但仅使用地图部分）。
- 按地图内容生成“# METADATA”段落，并写到输出文件中，方便手工填写容量。

规则：
- 坐标采用 (x,y) 数学坐标系，左下角为 (1,1)，x 向右，y 向上；
- 跳过空地 '.' 与最外圈边界 'W'；
- 仅为以下元素生成占位行：'T'（table）、'w'（wood）、's'（sand）、'S'（stone）；
- 对 'T' 额外生成一行 table_caps(...) 占位，默认为 wood/sand/stone 三类。

用法：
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
        # 碰到空行或注释区块开始，则认为地图结束
        if s.strip() == "" or s.lstrip().startswith('#'):
            break
        map_lines.append(s)
    # 清理尾部空行（理论上不会有）
    while map_lines and map_lines[-1].strip() == "":
        map_lines.pop()
    return map_lines


def iter_capacity_cells(map_lines: List[str]) -> Tuple[Tuple[int, int, str], ...]:
    """按从上到下、从左到右扫描地图，返回需要填写容量的单元格。

    返回元素为 (x, y, ch)，其中 (x,y) 为数学坐标（1-based）。
    """
    if not map_lines:
        return tuple()

    h = len(map_lines)
    w = len(map_lines[0])

    # 需要容量的字符（可按需扩展）
    capacity_chars = {'T', 'w', 's', 'S'}

    out: list[Tuple[int, int, str]] = []
    for r, line in enumerate(map_lines, start=1):  # r: 1..h（从上到下）
        if len(line) != w:
            raise ValueError(f"第 {r} 行长度 {len(line)} 与首行 {w} 不一致")
        for c, ch in enumerate(line, start=1):  # c: 1..w（从左到右）
            if ch == '.':
                continue
            # 跳过最外圈的边界墙 'W'
            if ch == 'W' and (r == 1 or r == h or c == 1 or c == w):
                continue
            if ch in capacity_chars:
                x = c
                y = h - r + 1
                out.append((x, y, ch))

    return tuple(out)


def render_metadata(map_lines: List[str]) -> str:
    """根据地图渲染 # METADATA 段落占位文本。"""
    cells = iter_capacity_cells(map_lines)
    lines: list[str] = []
    lines.append("# METADATA")
    lines.append("# Syntax: pos(x, y)=value  （value 由你手动填写）")

    # 先输出 Table（带 table_caps 占位），再输出其他资源
    tables = [(x, y, ch) for (x, y, ch) in cells if ch == 'T']
    others = [(x, y, ch) for (x, y, ch) in cells if ch != 'T']

    for x, y, _ in tables:
        lines.append(f"pos({x},{y})=")
        # 预留三类：wood/sand/stone（可自行增删）
        lines.append(f"table_caps({x}, {y})=wood:,sand:,stone:")
        lines.append("")  # 空行分隔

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
    parser = argparse.ArgumentParser(description="从地图生成 METADATA 容量占位（你来填数值）")
    parser.add_argument("--input", "-i", default="custom_map/15x15.txt", help="输入 txt（地图置于文件开头）")
    parser.add_argument("--output", "-o", default="custom_map/15x15_split_v20.txt", help="输出 txt 存放位置")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        txt = f.read()

    map_lines = extract_map_lines(txt)
    if not map_lines:
        raise SystemExit("未检测到地图内容（文件开头应为 ASCII 地图）")

    out_txt = build_output(map_lines)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(out_txt)

    print(f"已生成: {args.output}")


if __name__ == "__main__":
    main()
