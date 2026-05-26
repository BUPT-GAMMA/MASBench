"""
增强的 ASCII 地图到 JSON 转换脚本

支持新版 # AGENT 区块、严格的 METADATA 校验、CLI 参数，以及详细调试输出。
约定（统一数学坐标系）：
- 坐标为 (x,y) 且 1-based，原点在左下角，x→右，y→上（与 txt/metadata 一致）；
- 宽高包含边界；
- G 固定为 grass（不再表示 gold）；
- 兼容旧字符（如 D=diamond、N=nest、I=item、B=block），但 gold 已移除；

 扩展（Table 按类型容量）：
 - 通用容量：pos(x,y)=36 适用于 table 的整体容量；
 - 按类型容量：table_caps(x,y)=wood:10,sand:12,stone:14
 - 默认每类容量：table_default(x,y)=4  （当某类未在 table_caps 中未指定时生效）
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
# 通用容量：例如 pos(13, 6)=36 （此处 13=x, 6=y）
META_RE = re.compile(r"^pos\((\d+)\s*,\s*(\d+)\)\s*=\s*(\d+)\s*$")
# 新增：table 的按类型容量与默认 per-type 容量
# 例如：table_caps(13, 6)=wood:10,sand:12,stone:14 （此处 13=x, 6=y）
TABLE_CAPS_RE = re.compile(r"^table_caps\((\d+)\s*,\s*(\d+)\)\s*=\s*([a-zA-Z0-9_\s,:-]+)\s*$")
# 例如：table_default(13, 6)=4 （此处 13=x, 6=y）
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
    """将文件切分为 map_lines, metadata, agent_cfg, task_info, meta_table_caps, meta_table_default 六部分"""
    debug("开始解析区块 ...")

    # 1) 解析地图：从文件开始收集，直到遇到第一条空行或以#开头的行
    map_lines: List[str] = []
    idx = 0
    while idx < len(lines):
        s = lines[idx].rstrip("\n")
        if s.strip() == "" or s.lstrip().startswith('#'):
            break
        map_lines.append(s)
        idx += 1

    debug(f"检测到地图行数: {len(map_lines)}")
    if not map_lines:
        raise ValueError("未检测到地图内容（顶部应为 ASCII 地图）")

    # 跳过后续的空行
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1

    # 2) 继续扫描剩余区块：# METADATA / # AGENT / # TASK
    metadata: Dict[Tuple[int, int], int] = {}
    # table 扩展元数据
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
                debug("进入 METADATA 区块")
                continue
            if "AGENT" in sec:
                current = 'AGENT'
                scoring_mode = False
                debug("进入 AGENT 区块")
                continue
            if "TASK" in sec:
                current = 'TASK'
                scoring_mode = False
                debug("进入 TASK 区块")
                continue

        line = raw.strip()
        if line == "":
            continue

        if current == 'METADATA':
            mm = META_RE.match(line)
            if mm:
                x, y, v = map(int, mm.groups())
                # 元数据坐标按 (x,y) 存储（数学坐标，1-based，含边界）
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
                        debug(f"忽略非法 table_caps 片段: '{part}'")
                        continue
                    k, v = [x.strip() for x in part.split(':', 1)]
                    if v.isdigit():
                        caps[k] = int(v)
                    else:
                        debug(f"table_caps 值不是数字: '{part}'")
                if caps:
                    meta_table_caps[(x, y)] = caps
                continue
            m_def = TABLE_DEFAULT_RE.match(line)
            if m_def:
                x, y, v = int(m_def.group(1)), int(m_def.group(2)), int(m_def.group(3))
                meta_table_default[(x, y)] = v
                continue
            debug(f"忽略非元数据行: {line}")
        elif current == 'AGENT':
            # 允许形如 key: value 的整数配置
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
                        debug(f"未知 AGENT 配置键: {k}")
                else:
                    debug(f"AGENT 配置值不是数字: {line}")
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
                        debug(f"scoring 值不是数字: {clean}")
            else:
                debug(f"忽略 TASK 行: {line}")
        else:
            # 未在已知区块中，忽略
            debug(f"忽略行: {line}")

    debug(f"METADATA 条目数: {len(metadata)}")
    debug(f"TABLE_CAPS 条目数: {len(meta_table_caps)}")
    debug(f"TABLE_DEFAULT 条目数: {len(meta_table_default)}")
    debug(f"AGENT 配置: {agent_cfg.as_dict()}")
    debug(f"TASK 概要: name={task_info.get('name')}, scoring={task_info.get('scoring')}")
    return map_lines, metadata, agent_cfg, task_info, meta_table_caps, meta_table_default


def _normalize_metadata_coords(
    map_lines: List[str],
    metadata: Dict[Tuple[int, int], int],
    capacity_chars: set
) -> Tuple[Dict[Tuple[int, int], int], Tuple[int, int]]:
    """标准化元数据坐标为 1-based (x,y)（含边界），原点左下（数学坐标）。

    逻辑：
    - 统计按原坐标 (x,y) 匹配容量单元格字符数量（as-is）。
    - 统计按 (x+1, y+1) 偏移后的匹配数量（offset）。
    - 若 offset 匹配更多，则采用偏移；否则保持原样。
    - 返回：规范化后的 metadata 以及采用的 (dx, dy)。
    """
    h = len(map_lines)
    w = len(map_lines[0]) if h > 0 else 0

    # 边界检测（四周是否均为 W）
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
    debug(f"元数据匹配统计: as_is={as_is}, offset(+1,+1)={off11}, has_border={has_border}")

    use_offset = off11 > as_is
    if use_offset:
        debug("采用 interior→absolute 偏移: (x+1,y+1)")
        normalized = {
            (x + 1, y + 1): v
            for (x, y), v in metadata.items()
            if 1 <= (x + 1) <= w and 1 <= (y + 1) <= h
        }
        return normalized, (1, 1)
    else:
        debug("采用原始坐标 as-is")
        return dict(metadata), (0, 0)


def build_map_json(
    map_lines: List[str],
    metadata: Dict[Tuple[int, int], int],
    strict: bool,
    meta_table_caps: Optional[Dict[Tuple[int,int], Dict[str,int]]] = None,
    meta_table_default: Optional[Dict[Tuple[int,int], int]] = None,
) -> Tuple[Dict[str, object], List[Tuple[int, int]]]:
    """从地图与元数据生成 map JSON 结构；返回 (map_dict, consumed_meta_keys)
    strict=True 时，若存在未匹配的 metadata 坐标，抛出异常。
    """
    # 宽高（包含边界）
    width = len(map_lines[0])
    height = len(map_lines)

    debug(f"地图宽高 (含边界): width={width}, height={height}")

    # 校验每行长度一致
    for i, ln in enumerate(map_lines, start=1):
        if len(ln) != width:
            raise ValueError(f"第 {i} 行长度 {len(ln)} 与首行 {width} 不一致")

    # 字符→类型映射
    element_mapping: Dict[str, str] = {
        # terrains
        'M': 'mountain',
        'R': 'river',
        'G': 'grass',  # 固定 grass
        'F': 'forest',
        'T': 'table',
        'W': 'wall',    # 新增：内部墙体（边界外圈的 W 仍忽略）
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

    # 依据 element_mapping 推导哪些字符属于“可赋容量”的单元格
    capacity_chars = { ch for ch, tp in element_mapping.items() if tp in capacity_types }

    # 规范化 metadata 坐标体系（自动判断是否需要 +1 偏移）
    metadata_norm, applied_offset = _normalize_metadata_coords(map_lines, metadata, capacity_chars)
    debug(f"metadata 坐标偏移: {applied_offset}")
    # 对 table 扩展元数据也应用相同偏移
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

    # 遍历地图：按行列扫描（r 从顶部 1 开始，c 从左侧 1 开始），输出为数学坐标 (x=c, y=height-r+1)
    for r, line in enumerate(map_lines, start=1):
        for c, ch in enumerate(line, start=1):
            # 跳过空地；W 在下方专门处理（区分内/外圈）
            if ch == '.':
                continue
            if ch in ('a', 'A'):
                agent_idx += 1
                x_math, y_math = c, (height - r + 1)
                agents.append({"pos": [x_math, y_math], "name": f"agent{agent_idx}"})
                continue
            if ch in element_mapping:
                etype = element_mapping[ch]
                # 忽略最外圈边界的 W（边界墙由整体 wall_shape 统一构建）
                if ch == 'W' and (r == 1 or r == height or c == 1 or c == width):
                    continue
                x_math, y_math = c, (height - r + 1)
                element = {"type": etype, "pos": [x_math, y_math]}
                # 附加容量（仅部分类型）
                if etype in capacity_types and (x_math, y_math) in metadata_norm:
                    element["capacity"] = int(metadata_norm[(x_math, y_math)])
                    consumed_meta.append((x_math, y_math))
                # 表格：按类型容量与默认 per-type 容量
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
        raise ValueError(f"检测到未知字符: {details}")

    # 检查未匹配的元数据坐标
    unused = [pos for pos in metadata_norm.keys() if pos not in set(consumed_meta)]
    if unused:
        msg_lines = [
            "存在未匹配到元素的 METADATA (pos(x,y)=value)，请检查坐标是否对应 wood/sand/stone/table/diamond/item/nest:",
            *[f"  - pos{pos}={metadata[pos]} (地图该处不是可赋容量的元素)" for pos in unused]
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
    debug(f"解析完成：agents={len(agents)}, elements={len(elements)}")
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
# JSON 自定义格式化（置于 main 之前，避免运行时未定义）
# ================

def dumps_with_inline_arrays(data: Dict[str, object], inline_paths: Optional[List[Tuple[str, ...]]] = None, indent: int = 2) -> str:
    """将 JSON 序列化为字符串，其中指定路径的列表元素一行一个对象。

    默认 inline_paths 包含 ('map','agents') 和 ('map','elements')。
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
                # 每个元素单行输出
                lines = []
                for idx, el in enumerate(node):
                    compact = json.dumps(el, ensure_ascii=False, separators=(',', ': '))
                    lines.append(f"{' ' * (indent * (level + 1))}{compact}")
                inner = (",\n".join(lines))
                return "[\n" + inner + "\n" + (' ' * (indent * level)) + "]"
            else:
                # 常规递归格式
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

    debug(f"输入文件: {args.input}")
    debug(f"输出文件: {args.output}")
    debug(f"strict 模式: {args.strict}")

    with open(args.input, 'r', encoding=args.encoding) as f:
        txt = f.read()

    data = parse_txt_to_json(txt, strict=args.strict)

    # 简单打印概要
    debug(f"JSON 概要: map.width={data['map']['width']} map.height={data['map']['height']} agents={len(data['map']['agents'])} elements={len(data['map']['elements'])}")
    if data['map'].get('agent_config'):
        debug(f"agent_config: {data['map']['agent_config']}")
    if data.get('task'):
        debug(f"task: name={data['task'].get('name')} scoring={data['task'].get('scoring')}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        # 使用自定义的“行内数组元素”格式化输出
        f.write(dumps_with_inline_arrays(data))

    print(f"转换完成！结果已保存到 {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
