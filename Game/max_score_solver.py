#!/usr/bin/env python3
"""
Max-score planner under time budget for custom maps.

Given a custom map JSON, compute the maximum score achievable within a
fixed number of rounds (time steps) using a fast multi-strategy greedy planner.

Assumptions:
- Grid is 4-neighbor (Manhattan), movement is one step per edge.
- Mountains/rivers/walls and the outer boundary ring are blocked; forest passable.
- No inter-agent collisions or path conflicts (agents move independently).
- Bulk pick/drop: one PICK(k) + one DROP(k) per trip → fixed +2 time (independent of k).
- Only items placed on tables count for score; each item = 1 point by default.
- Score is sum over types of min(delivered[type], target[type]) (×1 by default).
- Table per-type and total capacities are enforced if present.

Usage:
    python custom_map/max_score_solver.py <map.json> [--rounds 50] \
           [--score-values wood=1,sand=1,stone=1]

Output: prints a JSON with max_score, per-type contributions, and a summary.

Note: This uses deterministic greedy/beam-like heuristics, not an exact ILP.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------
# Grid & pathing
# ----------------------------
DIRS: List[Tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def in_bounds(x: int, y: int, W: int, H: int) -> bool:
    return 0 <= x < W and 0 <= y < H


def pos_to_grid_xy(pos_rc: List[int] | Tuple[int, int], W: int, H: int, fmt: str = "xy") -> Tuple[int, int]:
    """Convert 1-based position to grid indices (x_idx, y_idx) for top-left origin.
    fmt:
      - 'xy': pos=[x,y] bottom-left origin → (x-1, H-y)
      - 'rc': pos=[row,col] top-left origin → (col-1, row-1)
    """
    a, b = int(pos_rc[0]), int(pos_rc[1])
    if fmt == "rc":
        return (b - 1, a - 1)
    x = a - 1
    y = H - b
    return (x, y)


def build_blocked(elements: List[Dict[str, Any]], W: int, H: int, pos_format: str = "xy") -> set[Tuple[int, int]]:
    """Blocked cells include:
    - Outer boundary ring
    - Internal impassables: wall, mountain, river, legacy 'block'
    Positions are [row, col] 1-based in JSON → convert to (x, y) 0-based.
    """
    blocked: set[Tuple[int, int]] = set()
    for x in range(W):
        blocked.add((x, 0))
        blocked.add((x, H - 1))
    for y in range(H):
        blocked.add((0, y))
        blocked.add((W - 1, y))
    for e in elements:
        t = e.get("type")
        pos = e.get("pos")
        if not pos:
            continue
        x, y = pos_to_grid_xy(pos, W, H, pos_format)
        if t in ("mountain", "river", "wall", "block"):
            if in_bounds(x, y, W, H):
                blocked.add((x, y))
    return blocked


def bfs_dist(a: Tuple[int, int], b: Tuple[int, int], W: int, H: int, blocked: set[Tuple[int, int]]) -> int:
    """Shortest 4-neighbor distance from a to b in steps; inf if unreachable."""
    if a == b:
        return 0
    q: deque[Tuple[int, int]] = deque([a])
    dist: Dict[Tuple[int, int], int] = {a: 0}
    while q:
        x, y = q.popleft()
        if (x, y) == b:
            return dist[(x, y)]
        nd = dist[(x, y)] + 1
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if in_bounds(nx, ny, W, H) and (nx, ny) not in blocked and (nx, ny) not in dist:
                dist[(nx, ny)] = nd
                q.append((nx, ny))
    return math.inf


def bfs_path(a: Tuple[int, int], b: Tuple[int, int], W: int, H: int, blocked: set[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
    """Return shortest path as list of cells from a to b (inclusive); None if unreachable."""
    if a == b:
        return [a]
    q: deque[Tuple[int, int]] = deque([a])
    dist: Dict[Tuple[int, int], int] = {a: 0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    while q:
        x, y = q.popleft()
        if (x, y) == b:
            break
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if in_bounds(nx, ny, W, H) and (nx, ny) not in blocked and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                parent[(nx, ny)] = (x, y)
                q.append((nx, ny))
    if b not in dist:
        return None
    path: List[Tuple[int, int]] = []
    cur = b
    while cur != a:
        path.append(cur)
        cur = parent[cur]
    path.append(a)
    path.reverse()
    return path


def actions_from_path(path: List[Tuple[int, int]]) -> List[str]:
    if not path or len(path) < 2:
        return []
    acts: List[str] = []
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        dx, dy = x2 - x1, y2 - y1
        if dx == 1:
            acts.append("RIGHT")
        elif dx == -1:
            acts.append("LEFT")
        elif dy == 1:
            acts.append("DOWN")
        elif dy == -1:
            acts.append("UP")
    return acts


# ----------------------------
# Parse JSON
# ----------------------------
@dataclass
class TableCaps:
    per_type: Dict[str, int]
    total: Optional[int]


def parse_map(js: Dict[str, Any], pos_format: str = "xy"):
    M = js["map"]
    W, H = int(M["width"]), int(M["height"])
    agents = [(a.get("name", f"agent_{i}"), pos_to_grid_xy(a["pos"], W, H, pos_format)) for i, a in enumerate(M.get("agents", []))]
    elements = M.get("elements", [])
    blocked = build_blocked(elements, W, H, pos_format)

    tables: List[Tuple[int, int]] = []
    table_caps: Dict[Tuple[int, int], TableCaps] = {}
    resources: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for e in elements:
        t = e.get("type")
        pos_rc = e.get("pos")
        pos_xy = pos_to_grid_xy(pos_rc, W, H, pos_format) if pos_rc else None
        if pos_xy is None:
            continue
        if t == "table":
            tables.append(pos_xy)
            total_cap: Optional[int] = None
            try:
                total_cap = int(e.get("capacity")) if e.get("capacity") is not None else None
            except Exception:
                total_cap = None
            tc = e.get("type_caps") or {}
            ptd = e.get("per_type_default")
            caps: Dict[str, int] = {}
            if ptd is not None:
                try:
                    d = int(ptd)
                    for it in ("wood", "sand", "stone"):
                        caps[it] = d
                except Exception:
                    pass
            if isinstance(tc, dict):
                for k, v in tc.items():
                    try:
                        caps[str(k)] = int(v)
                    except Exception:
                        pass
            if not caps:
                # Treat as very large if unspecified
                caps = {"wood": 10**9, "sand": 10**9, "stone": 10**9}
            table_caps[pos_xy] = TableCaps(per_type=caps, total=(int(total_cap) if total_cap is not None else 10**9))
        elif t in ("wood", "sand", "stone"):
            cap = int(e.get("capacity", 0))
            resources[t].append({"pos": pos_xy, "cap": cap})

    targets = {k: int(v) for k, v in (js.get("task", {}).get("scoring", {}) or {}).items()}
    item_cap = int(M.get("agent_config", {}).get("item_number", 4))
    return W, H, agents, blocked, tables, table_caps, resources, targets, item_cap


# ----------------------------
# Greedy max-score under time budget
# ----------------------------
def compute_max_score(
    js: Dict[str, Any],
    rounds: int = 50,
    score_values: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    # pos_format handled outside in main; fallback to 'xy' if not present in js
    pos_format = js.get("map", {}).get("__pos_format", "xy") if isinstance(js.get("map", {}), dict) else "xy"
    W, H, agents, blocked, tables, table_caps, resources, targets, item_cap = parse_map(js, pos_format=pos_format)

    if score_values is None:
        # Default scoring: each item is 1 point, only table deposits count
        score_values = {"wood": 1, "sand": 1, "stone": 1}

    absolute_score_cap = sum(
        int(target) * int(score_values.get(t, 1))
        for t, target in targets.items()
    )

    @lru_cache(maxsize=None)
    def dist(a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return bfs_dist(a, b, W, H, blocked)

    type_order = {"wood": 0, "sand": 1, "stone": 2}

    def initial_site_caps() -> Dict[Tuple[str, Tuple[int, int]], int]:
        return {
            (t, r["pos"]): int(r["cap"])
            for t, rl in resources.items()
            for r in rl
        }

    def initial_table_type_caps() -> Dict[Tuple[int, int], Dict[str, int]]:
        return {tb: dict(caps.per_type) for tb, caps in table_caps.items()}

    def initial_table_total_caps() -> Dict[Tuple[int, int], int]:
        return {
            tb: (caps.total if caps.total is not None else 10**9)
            for tb, caps in table_caps.items()
        }

    def make_result(
        delivered: Dict[str, int],
        plan: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        total_score = 0
        per_type = {}
        for t, target in targets.items():
            contr = min(delivered.get(t, 0), target)
            val = int(score_values.get(t, 1))
            s = contr * val
            per_type[t] = {
                "delivered": int(delivered.get(t, 0)),
                "contributed": int(contr),
                "target": int(target),
                "score_value": val,
                "score": int(s),
            }
            total_score += s
        return {
            "rounds": int(rounds),
            "max_score": int(total_score),
            "per_type": per_type,
            "delivered": {k: int(v) for k, v in delivered.items()},
            "agents": [name for name, _ in agents],
            "plan": plan,
        }

    def result_rank(result: Dict[str, Any]) -> Tuple[int, int, int, int]:
        delivered_total = sum(int(v) for v in result.get("delivered", {}).values())
        trip_count = sum(len(v) for v in result.get("plan", {}).values())
        time_used = sum(
            int(trip.get("time_cost", 0))
            for trips in result.get("plan", {}).values()
            for trip in trips
        )
        return (int(result.get("max_score", 0)), delivered_total, -time_used, -trip_count)

    def run_greedy(strategy: str, mode: str) -> Dict[str, Any]:
        site_caps = initial_site_caps()
        tb_type_rem = initial_table_type_caps()
        tb_total_rem = initial_table_total_caps()
        rem_time: List[int] = [int(rounds) for _ in agents]
        cur_loc: List[Tuple[int, int]] = [pos for _, pos in agents]
        delivered: Dict[str, int] = defaultdict(int)
        contributed: Dict[str, int] = defaultdict(int)
        plan: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in agents}

        def target_done() -> bool:
            return bool(targets) and all(contributed.get(t, 0) >= targets.get(t, 0) for t in targets)

        def type_resource_left(item_type: str) -> int:
            return sum(int(v) for (t, _), v in site_caps.items() if t == item_type)

        def type_table_left(item_type: str) -> int:
            total = 0
            for tb in tables:
                total += max(0, min(tb_type_rem.get(tb, {}).get(item_type, 0), tb_total_rem.get(tb, 0)))
            return total

        def iter_candidates(ai: int):
            if rem_time[ai] <= 0 or target_done():
                return
            start = cur_loc[ai]
            for (t, rpos), rcap in site_caps.items():
                need = max(0, targets.get(t, 0) - contributed.get(t, 0))
                if need <= 0 or rcap <= 0:
                    continue
                c1 = dist(start, rpos)
                if not math.isfinite(c1):
                    continue
                for tb in tables:
                    type_rem = tb_type_rem.get(tb, {}).get(t, 0)
                    total_rem = tb_total_rem.get(tb, 0)
                    if type_rem <= 0 or total_rem <= 0:
                        continue
                    c2 = dist(rpos, tb)
                    if not math.isfinite(c2):
                        continue
                    cost = int(c1 + c2 + 2)
                    if cost > rem_time[ai]:
                        continue
                    k = min(int(item_cap), int(need), int(rcap), int(type_rem), int(total_rem))
                    if k <= 0:
                        continue
                    val = int(score_values.get(t, 1))
                    benefit = int(k * val)
                    target = max(1, int(targets.get(t, 0)))
                    progress = contributed.get(t, 0) / target
                    need_ratio = need / target
                    bottleneck = max(1, min(type_resource_left(t), type_table_left(t)))
                    pressure = need / bottleneck
                    yield {
                        "ai": ai,
                        "type": t,
                        "rpos": rpos,
                        "tb": tb,
                        "k": int(k),
                        "cost": int(cost),
                        "benefit": int(benefit),
                        "bpt": benefit / max(cost, 1),
                        "need": int(need),
                        "need_ratio": float(need_ratio),
                        "progress": float(progress),
                        "pressure": float(pressure),
                        "c1": int(c1),
                        "c2": int(c2),
                    }

        def candidate_key(c: Dict[str, Any]) -> Tuple[Any, ...]:
            stable = (
                -int(c["ai"]),
                -type_order.get(str(c["type"]), 99),
                -int(c["rpos"][0]),
                -int(c["rpos"][1]),
                -int(c["tb"][0]),
                -int(c["tb"][1]),
            )
            bpt = float(c["bpt"])
            benefit = int(c["benefit"])
            cost = int(c["cost"])
            need_ratio = float(c["need_ratio"])
            progress = float(c["progress"])
            pressure = float(c["pressure"])
            finishes_type = 1 if int(c["k"]) >= int(c["need"]) else 0

            if strategy == "benefit":
                main = (benefit, bpt, -cost, pressure, need_ratio)
            elif strategy == "shortest":
                main = (-cost, bpt, benefit, pressure, need_ratio)
            elif strategy == "balance":
                main = (-progress, bpt, benefit, -cost, pressure)
            elif strategy == "pressure":
                main = (pressure, bpt, benefit, -cost, need_ratio)
            elif strategy == "finish":
                main = (finishes_type, need_ratio, benefit, bpt, -cost)
            elif strategy == "load":
                main = (int(c["k"]), bpt, benefit, -cost, pressure)
            else:
                main = (bpt, benefit, -cost, pressure, need_ratio)
            return main + stable

        def best_for_agent(ai: int) -> Optional[Dict[str, Any]]:
            best = None
            best_key = None
            for cand in iter_candidates(ai) or []:
                key = candidate_key(cand)
                if best is None or key > best_key:
                    best = cand
                    best_key = key
            return best

        def best_global() -> Optional[Dict[str, Any]]:
            best = None
            best_key = None
            for ai in range(len(agents)):
                for cand in iter_candidates(ai) or []:
                    key = candidate_key(cand)
                    if best is None or key > best_key:
                        best = cand
                        best_key = key
            return best

        def apply_candidate(c: Dict[str, Any]) -> None:
            ai = int(c["ai"])
            t = str(c["type"])
            rpos = c["rpos"]
            tb = c["tb"]
            k = int(c["k"])
            cost = int(c["cost"])

            start_pos = cur_loc[ai]
            rem_time[ai] -= cost
            cur_loc[ai] = tb
            delivered[t] += k
            contributed[t] += min(k, max(0, targets.get(t, 0) - contributed.get(t, 0)))
            site_caps[(t, rpos)] -= k
            tb_type_rem[tb][t] -= k
            tb_total_rem[tb] -= k

            p1 = bfs_path(start_pos, rpos, W, H, blocked)
            p2 = bfs_path(rpos, tb, W, H, blocked)
            trip = {
                "from": start_pos,
                "to_resource": rpos,
                "to_table": tb,
                "type": t,
                "k": int(k),
                "time_cost": int(cost),
                "path_to_resource": p1,
                "path_to_table": p2,
                "actions": (
                    actions_from_path(p1 or [])
                    + [f"PICK({int(k)})"]
                    + actions_from_path(p2 or [])
                    + [f"DROP({int(k)})"]
                ),
            }
            plan[agents[ai][0]].append(trip)

        if mode == "round_robin":
            made_progress = True
            while made_progress and not target_done():
                made_progress = False
                order = sorted(range(len(agents)), key=lambda i: (-rem_time[i], i))
                for ai in order:
                    cand = best_for_agent(ai)
                    if cand is not None:
                        apply_candidate(cand)
                        made_progress = True
                        if target_done():
                            break
        else:
            while not target_done():
                cand = best_global()
                if cand is None:
                    break
                apply_candidate(cand)

        return make_result(delivered, plan)

    strategies = ("bpt", "benefit", "shortest", "balance", "pressure", "finish", "load")
    modes = ("global", "round_robin")
    best_result: Optional[Dict[str, Any]] = None
    for strategy in strategies:
        for mode in modes:
            result = run_greedy(strategy, mode)
            if best_result is None or result_rank(result) > result_rank(best_result):
                best_result = result
            if absolute_score_cap > 0 and int(best_result.get("max_score", 0)) >= absolute_score_cap:
                return best_result

    if best_result is None:
        return make_result(defaultdict(int), {name: [] for name, _ in agents})
    return best_result


def parse_score_values(arg: str) -> Dict[str, int]:
    # e.g., "wood=2,sand=1,stone=3"
    res: Dict[str, int] = {}
    if not arg:
        return res
    for part in arg.split(','):
        if not part:
            continue
        if '=' not in part:
            continue
        k, v = part.split('=', 1)
        k = k.strip()
        try:
            res[k] = int(v)
        except Exception:
            pass
    return res


def main():
    ap = argparse.ArgumentParser(description="Compute max achievable score within rounds for a custom map")
    ap.add_argument("map_json", help="Path to custom map JSON")
    ap.add_argument("--rounds", type=int, default=50, help="Time budget in rounds (default: 50)")
    ap.add_argument(
        "--score-values",
        dest="score_values",
        default="wood=1,sand=1,stone=1",
        help="Comma-separated score values per type (default: wood=1,sand=1,stone=1)",
    )
    ap.add_argument("--out", dest="out_path", default=None, help="Optional path to write JSON result")
    ap.add_argument("--pos-format", dest="pos_format", choices=["xy", "rc"], default="xy", help="Position format in map JSON: 'xy' (x,y bottom-left) or 'rc' (row,col top-left)")
    args = ap.parse_args()

    try:
        with open(args.map_json, "r", encoding="utf-8") as f:
            js = json.load(f)
    except Exception as e:
        raise SystemExit(f"Failed to read JSON map '{args.map_json}': {e}")

    # Annotate pos format preference for downstream parsing
    try:
        if isinstance(js.get("map"), dict):
            js["map"]["__pos_format"] = args.pos_format
    except Exception:
        pass

    score_values = parse_score_values(args.score_values)
    try:
        result = compute_max_score(js, rounds=args.rounds, score_values=score_values)
    except Exception as e:
        raise SystemExit(f"Planning failed: {e}")

    if args.out_path:
        os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
        with open(args.out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
