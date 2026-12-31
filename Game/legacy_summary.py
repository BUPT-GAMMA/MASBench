#!/usr/bin/env python3
# Compatibility for earlier outputs only. Use summarize_results.py for API records.
"""
Standalone result summarizer.

This script scans experiment log roots, writes the intermediate by-map summary
files, then writes the final pivot CSV with optional normalization by
max_score_solver.py.

It supports both the older env-flag-driven log layouts and the newer
preset-first `.preset_logs` format. For preset-first runs, grouping prefers
`mechanism_preset` over the stored `mechanisms.routing` block because the
latter may still reflect stale env-var defaults.

Final token output reports:
- message_exchange_llm_generated_tokens: LLM-generated tokens in the sent
  message body (excluding deterministic protocol text)
- message_phase_completion_tokens: full message-phase LLM completion tokens,
  including routing/protocol decisions that do not appear in sent messages

The final CSV also keeps the older message_completion_tokens/all_completion_tokens
names as compatibility aliases.

For older reasoning-model logs that only stored raw provider completion
tokens, the script falls back to estimating visible completion from logged
response text when the stored counters are clearly inflated.

It intentionally does not implement any map-selection / filtering rules from
the older analysis scripts. The final pivot keeps raw per-map score columns,
but its summary score/statistics fields are computed from normalized scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _safe_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    try:
        s = str(v).strip()
        if not s:
            return None
        return int(float(s))
    except Exception:
        return None


_TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[\u4e00-\u9fff]|[^\w\s]", re.UNICODE)


def _estimate_text_tokens(text: Any) -> int:
    raw = str(text or "").strip()
    if not raw:
        return 0
    return len(_TOKEN_PATTERN.findall(raw))


def _looks_like_protocol_v2_message(text: str) -> bool:
    lines = [str(line or "").strip() for line in str(text or "").splitlines() if str(line or "").strip()]
    if not lines:
        return False
    has_id = any(line.startswith("ID:") for line in lines)
    has_loc = any(line.startswith("LOC:") for line in lines)
    return has_id and has_loc


def _split_sent_message_parts(item: Dict[str, Any]) -> Dict[str, str]:
    text = str(item.get("message") or "").strip()
    if not text:
        return {
            "full_text": "",
            "llm_generated_text": "",
            "deterministic_text": "",
        }

    llm_text = ""
    deterministic_text = ""
    parts = item.get("message_parts")
    if isinstance(parts, dict):
        llm_text = str(parts.get("llm_generated_text") or "").strip()
        deterministic_text = str(parts.get("deterministic_text") or "").strip()
    if not llm_text and not deterministic_text:
        llm_text = str(item.get("llm_generated_text") or "").strip()
        deterministic_text = str(item.get("deterministic_text") or "").strip()

    if llm_text or deterministic_text:
        return {
            "full_text": text,
            "llm_generated_text": llm_text,
            "deterministic_text": deterministic_text,
        }

    if not _looks_like_protocol_v2_message(text):
        return {
            "full_text": text,
            "llm_generated_text": text,
            "deterministic_text": "",
        }

    lines = [str(line or "").strip() for line in text.splitlines() if str(line or "").strip()]
    note_body = ""
    deterministic_lines: List[str] = []
    for line in lines:
        if line.startswith("NOTE:") and not note_body:
            note_body = line.split(":", 1)[1].strip() if ":" in line else ""
            deterministic_lines.append("NOTE:")
        else:
            deterministic_lines.append(line)
    return {
        "full_text": text,
        "llm_generated_text": note_body,
        "deterministic_text": "\n".join(deterministic_lines).strip(),
    }


def _load_message_exchange_stats_from_run_dir(run_dir: Path) -> Optional[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    seen: set[str] = set()
    unique_pairs: set[tuple[str, str]] = set()
    for game_log_path in sorted(run_dir.glob("game_log_*.json")):
        try:
            with game_log_path.open("r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            continue
        if not isinstance(records, list):
            continue
        for row in records:
            if not isinstance(row, dict):
                continue
            for msg in row.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                try:
                    key = json.dumps(
                        {
                            "round": msg.get("round"),
                            "agent_name": msg.get("agent_name"),
                            "message": msg.get("message"),
                            "recipients": msg.get("recipients"),
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                except Exception:
                    key = repr(msg)
                if key in seen:
                    continue
                seen.add(key)
                payload = dict(msg)
                messages.append(payload)
                sender = str(payload.get("agent_name") or "").strip()
                recipients = payload.get("recipients")
                if sender and isinstance(recipients, list):
                    for recipient in recipients:
                        recipient_name = str(recipient or "").strip()
                        if recipient_name:
                            unique_pairs.add((sender, recipient_name))
    if not messages:
        return None

    stats: Dict[str, Any] = {
        "method": "text_estimate_v1",
        "total": 0,
        "estimated_total": 0,
        "llm_generated_total": 0,
        "estimated_llm_generated_total": 0,
        "deterministic_total": 0,
        "estimated_deterministic_total": 0,
        "messages_count": 0,
        "deliveries_count": 0,
        "unique_pairs_count": len(unique_pairs),
        "by_agent": {},
    }
    for item in messages:
        sender = str(item.get("agent_name") or "").strip()
        parts = _split_sent_message_parts(item)
        recipients = item.get("recipients")
        recipient_count = len(recipients) if isinstance(recipients, list) and recipients else 1
        token_count = _estimate_text_tokens(parts["full_text"])
        llm_generated_count = _estimate_text_tokens(parts["llm_generated_text"])
        deterministic_count = _estimate_text_tokens(parts["deterministic_text"])
        if (llm_generated_count + deterministic_count) != token_count:
            deterministic_count = max(0, token_count - llm_generated_count)
        weighted = token_count * max(1, int(recipient_count))
        weighted_llm = llm_generated_count * max(1, int(recipient_count))
        weighted_det = deterministic_count * max(1, int(recipient_count))
        stats["total"] += weighted
        stats["estimated_total"] += weighted
        stats["llm_generated_total"] += weighted_llm
        stats["estimated_llm_generated_total"] += weighted_llm
        stats["deterministic_total"] += weighted_det
        stats["estimated_deterministic_total"] += weighted_det
        stats["messages_count"] += 1
        stats["deliveries_count"] += max(1, int(recipient_count))
        if not sender:
            continue
        by_agent = stats["by_agent"].setdefault(
            sender,
            {
                "estimated_total": 0,
                "estimated_llm_generated_total": 0,
                "estimated_deterministic_total": 0,
                "messages_count": 0,
                "deliveries_count": 0,
            },
        )
        by_agent["estimated_total"] += weighted
        by_agent["estimated_llm_generated_total"] += weighted_llm
        by_agent["estimated_deterministic_total"] += weighted_det
        by_agent["messages_count"] += 1
        by_agent["deliveries_count"] += max(1, int(recipient_count))
    return stats


def _load_message_phase_diagnostics_from_run_dir(run_dir: Path) -> Optional[Dict[str, Any]]:
    decisions_count = 0
    send_yes_count = 0
    send_no_count = 0
    error_counts: Dict[str, int] = {}
    first_choice_yes = 0
    first_choice_total = 0
    repeat_pair_bias_values: List[float] = []
    anti_sticky_hits = 0
    protocol_draft_preserve_yes = 0
    protocol_draft_preserve_total = 0
    protocol_fact_override_yes = 0
    protocol_fact_override_total = 0
    protocol_question_preserve_yes = 0
    protocol_question_preserve_total = 0
    protocol_coordination_preserve_yes = 0
    protocol_coordination_preserve_total = 0
    for agent_log_path in sorted(run_dir.glob("agent_log_*.json")):
        try:
            with agent_log_path.open("r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            continue
        if not isinstance(records, list):
            continue
        for row in records:
            if not isinstance(row, dict):
                continue
            message_phase = ((row.get("subactions") or {}).get("message_phase") or {})
            for decision in message_phase.get("decisions") or []:
                if not isinstance(decision, dict):
                    continue
                decisions_count += 1
                if decision.get("send") is True:
                    send_yes_count += 1
                elif decision.get("send") is False:
                    send_no_count += 1
                meta = decision.get("meta") or {}
                if isinstance(meta, dict):
                    error_reason = str(meta.get("error_reason") or meta.get("error") or "").strip()
                    if error_reason:
                        error_counts[error_reason] = error_counts.get(error_reason, 0) + 1
                    if meta.get("anti_sticky_filtered"):
                        anti_sticky_hits += 1
                    if decision.get("send") is True:
                        rank_raw = meta.get("candidate_rank_used")
                        candidate_names = meta.get("candidate_names")
                        if isinstance(candidate_names, list) and candidate_names and isinstance(rank_raw, (int, float)):
                            first_choice_total += 1
                            if int(rank_raw) == 1:
                                first_choice_yes += 1
                        recipient = str(decision.get("recipient") or "").strip()
                        recent_counts = meta.get("recent_target_counts") or {}
                        if recipient and isinstance(recent_counts, dict):
                            bias_raw = recent_counts.get(recipient)
                            if isinstance(bias_raw, (int, float)):
                                repeat_pair_bias_values.append(float(bias_raw))
            for sent in message_phase.get("sent") or []:
                if not isinstance(sent, dict):
                    continue
                meta = sent.get("meta") or {}
                if not isinstance(meta, dict):
                    continue
                draft_message = str(meta.get("draft_message") or "").strip()
                draft_semantics = meta.get("draft_semantics") or {}
                if draft_message:
                    protocol_draft_preserve_total += 1
                    note_source = str(meta.get("note_source") or "").strip()
                    llm_generated_text = str(meta.get("llm_generated_text") or "").strip()
                    if note_source == "draft_rewrite" and llm_generated_text:
                        protocol_draft_preserve_yes += 1
                override_raw = meta.get("protocol_overrode_draft_fact")
                if isinstance(override_raw, bool):
                    protocol_fact_override_total += 1
                    if override_raw:
                        protocol_fact_override_yes += 1
                if isinstance(draft_semantics, dict):
                    if str(draft_semantics.get("question_clause") or "").strip() or isinstance(meta.get("protocol_preserved_question"), bool):
                        protocol_question_preserve_total += 1
                        if bool(meta.get("protocol_preserved_question")):
                            protocol_question_preserve_yes += 1
                    if str(draft_semantics.get("coordination_clause") or "").strip() or isinstance(meta.get("protocol_preserved_coordination"), bool):
                        protocol_coordination_preserve_total += 1
                        if bool(meta.get("protocol_preserved_coordination")):
                            protocol_coordination_preserve_yes += 1
    if decisions_count <= 0:
        return None
    return {
        "decisions_count": decisions_count,
        "messages_sent_count": send_yes_count,
        "send_yes_count": send_yes_count,
        "send_no_count": send_no_count,
        "send_no_rate": (float(send_no_count) / float(decisions_count)) if decisions_count else None,
        "error_counts": error_counts,
        "first_choice_rate": (float(first_choice_yes) / float(first_choice_total)) if first_choice_total else None,
        "repeat_pair_bias": (sum(repeat_pair_bias_values) / len(repeat_pair_bias_values)) if repeat_pair_bias_values else None,
        "anti_sticky_hit_rate": (float(anti_sticky_hits) / float(decisions_count)) if decisions_count else None,
        "protocol_draft_preserve_rate": (float(protocol_draft_preserve_yes) / float(protocol_draft_preserve_total)) if protocol_draft_preserve_total else None,
        "protocol_fact_override_rate": (float(protocol_fact_override_yes) / float(protocol_fact_override_total)) if protocol_fact_override_total else None,
        "protocol_question_preserve_rate": (float(protocol_question_preserve_yes) / float(protocol_question_preserve_total)) if protocol_question_preserve_total else None,
        "protocol_coordination_preserve_rate": (float(protocol_coordination_preserve_yes) / float(protocol_coordination_preserve_total)) if protocol_coordination_preserve_total else None,
    }


def _load_visible_completion_estimates_from_agent_logs(run_dir: Path) -> Optional[Dict[str, Any]]:
    action_tokens = 0
    message_tokens = 0
    action_count = 0
    message_count = 0
    seen_actions: set[str] = set()
    seen_messages: set[str] = set()

    for agent_log_path in sorted(run_dir.glob("agent_log_*.json")):
        try:
            with agent_log_path.open("r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            continue
        if not isinstance(records, list):
            continue
        for row_index, row in enumerate(records):
            if not isinstance(row, dict):
                continue
            round_id = row.get("round")
            agent_id = row.get("agent_id")
            response = row.get("response")
            if isinstance(response, str) and response.strip():
                key = json.dumps(
                    {
                        "path": str(agent_log_path),
                        "row": row_index,
                        "round": round_id,
                        "agent": agent_id,
                        "response": response,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if key not in seen_actions:
                    seen_actions.add(key)
                    action_tokens += _estimate_text_tokens(response)
                    action_count += 1

            message_phase = ((row.get("subactions") or {}).get("message_phase") or {})
            if not isinstance(message_phase, dict):
                continue
            for decision_index, decision in enumerate(message_phase.get("decisions") or []):
                if not isinstance(decision, dict):
                    continue
                decision_response = decision.get("response")
                if not isinstance(decision_response, str) or not decision_response.strip():
                    continue
                key = json.dumps(
                    {
                        "path": str(agent_log_path),
                        "row": row_index,
                        "decision": decision_index,
                        "round": round_id,
                        "agent": agent_id,
                        "recipient": decision.get("recipient"),
                        "response": decision_response,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if key in seen_messages:
                    continue
                seen_messages.add(key)
                message_tokens += _estimate_text_tokens(decision_response)
                message_count += 1

    total_tokens = action_tokens + message_tokens
    if action_count <= 0 and message_count <= 0:
        return None
    return {
        "method": "visible_response_text_estimate_v1",
        "action_completion_tokens": action_tokens,
        "message_completion_tokens": message_tokens,
        "overall_completion_tokens": total_tokens,
        "action_completion_count": action_count,
        "message_completion_count": message_count,
    }


def _raw_completion_looks_inflated(raw_tokens: Optional[int], visible_estimate: Optional[int]) -> bool:
    if not isinstance(raw_tokens, (int, float)) or not isinstance(visible_estimate, (int, float)):
        return False
    if raw_tokens <= 0 or visible_estimate <= 0:
        return False
    return raw_tokens >= max(5000, visible_estimate * 6) and (raw_tokens - visible_estimate) >= 5000


def _extract_preset_signature(record: Dict[str, Any], run_dir: Path) -> Optional[Dict[str, Any]]:
    """Build a stable grouping signature for preset-first logs."""
    if not isinstance(record, dict):
        return None

    preset = str(record.get("mechanism_preset") or "").strip()
    if not preset:
        return None

    sig: Dict[str, Any] = {
        "enabled": None,
        "mode": preset,
        "ring_mode": None,
        "mechanism_preset": preset,
        "source": "mechanism_preset",
        "routing_name": "",
        "protocol_name": "none",
        "protocol_enabled": False,
    }

    low = preset.lower()
    if low == "base":
        sig["enabled"] = False
        sig["memory_enabled"] = False
        sig["protocol_v2_enabled"] = False
        sig["routing_strategy"] = "base"
        sig["routing_name"] = "base"
        sig["protocol_name"] = "none"
        sig["protocol_enabled"] = False
        return sig

    if low.endswith("_memory_only"):
        sig["enabled"] = False
        sig["memory_enabled"] = True
        sig["protocol_v2_enabled"] = False
        sig["routing_strategy"] = "disabled"
        sig["routing_name"] = "memory_only"
        sig["protocol_name"] = "none"
        sig["protocol_enabled"] = False
        return sig

    fair_prefix = "stable_fair_"
    if low.startswith(fair_prefix):
        # The pivot groups by mode. Keep unversioned logs and revised
        # policies in separate rows even when they reuse a preset name.
        effective = record.get("mechanism_effective_config")
        config = effective.get("routing") if isinstance(effective, dict) else None
        version = config.get("implementation_version") if isinstance(config, dict) else None
        if version is not None:
            sig["mode"] = f"{preset}@v{version}"
        suffix = low[len(fair_prefix):].strip()
        protocol_enabled = suffix.startswith("protocol_")
        routing_name = suffix[len("protocol_"):] if protocol_enabled else suffix
        sig["enabled"] = True
        sig["memory_enabled"] = True
        sig["protocol_v2_enabled"] = protocol_enabled
        sig["protocol_enabled"] = bool(protocol_enabled)
        sig["protocol_name"] = "protocol_v2" if protocol_enabled else "none"
        sig["routing_strategy"] = routing_name or "unknown"
        sig["routing_name"] = routing_name or "unknown"
        return sig

    if "_routing_" in low:
        sig["enabled"] = True
        sig["memory_enabled"] = True
        suffix = low.split("_routing_", 1)[1].strip()
        protocol_enabled = False
        if suffix.startswith("protocol_"):
            protocol_enabled = True
            suffix = suffix[len("protocol_"):].strip()
        sig["protocol_v2_enabled"] = protocol_enabled
        sig["protocol_enabled"] = bool(sig["protocol_v2_enabled"])
        sig["protocol_name"] = "protocol_v2" if sig["protocol_enabled"] else "none"
        sig["routing_strategy"] = suffix or "unknown"
        sig["routing_name"] = str(sig.get("routing_strategy") or "")
        return sig

    mechanism_classes = record.get("mechanism_classes")
    if isinstance(mechanism_classes, dict):
        sig["mechanism_classes"] = mechanism_classes
    sig["run_dir"] = run_dir.name
    return sig


def list_sorted_subdirs(base_dir: Path) -> List[Path]:
    if not base_dir.is_dir():
        return []
    subdirs = [p for p in base_dir.iterdir() if p.is_dir()]
    subdirs.sort(key=lambda p: p.name)
    return subdirs


def find_start_index(subdirs: List[Path], start_from_name: str) -> int:
    start_key = Path(start_from_name).name
    lo, hi = 0, len(subdirs)
    while lo < hi:
        mid = (lo + hi) // 2
        if subdirs[mid].name < start_key:
            lo = mid + 1
        else:
            hi = mid
    return lo


def find_end_exclusive_index(subdirs: List[Path], end_name: str) -> int:
    end_key = Path(end_name).name
    lo, hi = 0, len(subdirs)
    while lo < hi:
        mid = (lo + hi) // 2
        if subdirs[mid].name <= end_key:
            lo = mid + 1
        else:
            hi = mid
    return lo


def detect_model_from_dirname(name: str) -> str:
    n = name.lower()
    if "gemini" in n:
        return "gemini"
    if "deepseek" in n:
        return "deepseek"
    return "other"


def read_meta_log(meta_path: Path) -> Optional[Dict[str, Any]]:
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _select_primary_record(meta: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    if "launcher" in meta or "routing" in meta or "mechanisms" in meta:
        return meta
    for val in meta.values():
        if isinstance(val, dict) and ("launcher" in val or "routing" in val or "mechanisms" in val):
            return val
    for val in meta.values():
        if isinstance(val, dict):
            return val
    return {}


def extract_entry(run_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    record = _select_primary_record(meta)
    launcher = record.get("launcher", {}) if isinstance(record, dict) else {}
    mechanism_preset = record.get("mechanism_preset") if isinstance(record, dict) else None
    routing = _extract_preset_signature(record, run_dir)
    max_round = _safe_int(record.get("max_round")) if isinstance(record, dict) else None
    message_phase_prompt_tokens: Optional[int] = None
    message_phase_completion_tokens: Optional[int] = None
    message_phase_total_tokens: Optional[int] = None
    overall_completion_tokens: Optional[int] = None
    overall_completion_raw_tokens: Optional[int] = None
    overall_reasoning_tokens: Optional[int] = None
    message_exchange_tokens: Optional[int] = None
    message_exchange_llm_generated_tokens: Optional[int] = None
    message_exchange_deterministic_tokens: Optional[int] = None
    messages_sent_count: Optional[int] = None
    unique_pairs_count: Optional[int] = None
    send_no_rate: Optional[float] = None
    first_choice_rate: Optional[float] = None
    repeat_pair_bias: Optional[float] = None
    anti_sticky_hit_rate: Optional[float] = None
    protocol_draft_preserve_rate: Optional[float] = None
    protocol_fact_override_rate: Optional[float] = None
    protocol_question_preserve_rate: Optional[float] = None
    protocol_coordination_preserve_rate: Optional[float] = None

    if routing is None and isinstance(record, dict):
        if "routing" in record:
            routing = record.get("routing")
        else:
            mechanisms = record.get("mechanisms")
            if isinstance(mechanisms, dict):
                routing = mechanisms.get("routing")

    if isinstance(record, dict):
        tokens_container = record.get("tokens")
        if not isinstance(tokens_container, dict):
            finish = record.get("finish")
            if isinstance(finish, dict):
                tokens_container = finish.get("tokens")
        if isinstance(tokens_container, dict):
            overall = tokens_container.get("overall")
            if isinstance(overall, dict):
                overall_completion_tokens = _safe_int(overall.get("completion_total"))
                overall_completion_raw_tokens = _safe_int(overall.get("completion_raw_total"))
                overall_reasoning_tokens = _safe_int(overall.get("reasoning_total"))
            message_phase = tokens_container.get("message_phase")
            if isinstance(message_phase, dict):
                message_phase_prompt_tokens = _safe_int(message_phase.get("prompt_total"))
                message_phase_completion_tokens = _safe_int(message_phase.get("completion_total"))
                message_phase_total_tokens = _safe_int(message_phase.get("total"))
                total_val = message_phase.get("total")
                try:
                    is_zero = float(total_val) == 0.0
                except Exception:
                    is_zero = False
                if is_zero and not mechanism_preset:
                    routing = {"enabled": True, "mode": "memory", "ring_mode": "memory"}
            message_exchange = tokens_container.get("message_exchange")
            if isinstance(message_exchange, dict):
                message_exchange_tokens = _safe_int(message_exchange.get("estimated_total"))
                if message_exchange_tokens is None:
                    message_exchange_tokens = _safe_int(message_exchange.get("total"))
                message_exchange_llm_generated_tokens = _safe_int(message_exchange.get("estimated_llm_generated_total"))
                if message_exchange_llm_generated_tokens is None:
                    message_exchange_llm_generated_tokens = _safe_int(message_exchange.get("llm_generated_total"))
                message_exchange_deterministic_tokens = _safe_int(message_exchange.get("estimated_deterministic_total"))
                if message_exchange_deterministic_tokens is None:
                    message_exchange_deterministic_tokens = _safe_int(message_exchange.get("deterministic_total"))

    if message_exchange_tokens is None:
        exchange_stats = _load_message_exchange_stats_from_run_dir(run_dir)
        if isinstance(exchange_stats, dict):
            message_exchange_tokens = _safe_int(exchange_stats.get("estimated_total"))
            if message_exchange_tokens is None:
                message_exchange_tokens = _safe_int(exchange_stats.get("total"))
            message_exchange_llm_generated_tokens = _safe_int(exchange_stats.get("estimated_llm_generated_total"))
            if message_exchange_llm_generated_tokens is None:
                message_exchange_llm_generated_tokens = _safe_int(exchange_stats.get("llm_generated_total"))
            message_exchange_deterministic_tokens = _safe_int(exchange_stats.get("estimated_deterministic_total"))
            if message_exchange_deterministic_tokens is None:
                message_exchange_deterministic_tokens = _safe_int(exchange_stats.get("deterministic_total"))
            messages_sent_count = _safe_int(exchange_stats.get("messages_count"))
            unique_pairs_count = _safe_int(exchange_stats.get("unique_pairs_count"))
    else:
        exchange_stats = _load_message_exchange_stats_from_run_dir(run_dir)
        if isinstance(exchange_stats, dict):
            messages_sent_count = _safe_int(exchange_stats.get("messages_count"))
            unique_pairs_count = _safe_int(exchange_stats.get("unique_pairs_count"))
            if message_exchange_llm_generated_tokens is None:
                message_exchange_llm_generated_tokens = _safe_int(exchange_stats.get("estimated_llm_generated_total"))
                if message_exchange_llm_generated_tokens is None:
                    message_exchange_llm_generated_tokens = _safe_int(exchange_stats.get("llm_generated_total"))
            if message_exchange_deterministic_tokens is None:
                message_exchange_deterministic_tokens = _safe_int(exchange_stats.get("estimated_deterministic_total"))
                if message_exchange_deterministic_tokens is None:
                    message_exchange_deterministic_tokens = _safe_int(exchange_stats.get("deterministic_total"))

    visible_completion_estimates: Optional[Dict[str, Any]] = None
    has_completion_breakdown = (
        overall_completion_raw_tokens is not None
        or overall_reasoning_tokens is not None
    )
    if not has_completion_breakdown:
        maybe_need_visible_fallback = False
        if isinstance(message_phase_completion_tokens, (int, float)) and message_phase_completion_tokens >= 5000:
            maybe_need_visible_fallback = True
        if isinstance(overall_completion_tokens, (int, float)) and overall_completion_tokens >= 5000:
            maybe_need_visible_fallback = True
        if maybe_need_visible_fallback:
            visible_completion_estimates = _load_visible_completion_estimates_from_agent_logs(run_dir)
            if isinstance(visible_completion_estimates, dict):
                visible_message_completion = _safe_int(visible_completion_estimates.get("message_completion_tokens"))
                if _raw_completion_looks_inflated(message_phase_completion_tokens, visible_message_completion):
                    message_phase_completion_tokens = visible_message_completion
                    if isinstance(message_phase_prompt_tokens, (int, float)):
                        message_phase_total_tokens = int(message_phase_prompt_tokens) + int(message_phase_completion_tokens)
                visible_overall_completion = _safe_int(visible_completion_estimates.get("overall_completion_tokens"))
                if _raw_completion_looks_inflated(overall_completion_tokens, visible_overall_completion):
                    overall_completion_tokens = visible_overall_completion

    phase_stats = _load_message_phase_diagnostics_from_run_dir(run_dir)
    if isinstance(phase_stats, dict):
        send_no_rate_raw = phase_stats.get("send_no_rate")
        if isinstance(send_no_rate_raw, (int, float)):
            send_no_rate = float(send_no_rate_raw)
        first_choice_raw = phase_stats.get("first_choice_rate")
        if isinstance(first_choice_raw, (int, float)):
            first_choice_rate = float(first_choice_raw)
        repeat_pair_bias_raw = phase_stats.get("repeat_pair_bias")
        if isinstance(repeat_pair_bias_raw, (int, float)):
            repeat_pair_bias = float(repeat_pair_bias_raw)
        anti_sticky_raw = phase_stats.get("anti_sticky_hit_rate")
        if isinstance(anti_sticky_raw, (int, float)):
            anti_sticky_hit_rate = float(anti_sticky_raw)
        protocol_draft_preserve_raw = phase_stats.get("protocol_draft_preserve_rate")
        if isinstance(protocol_draft_preserve_raw, (int, float)):
            protocol_draft_preserve_rate = float(protocol_draft_preserve_raw)
        protocol_fact_override_raw = phase_stats.get("protocol_fact_override_rate")
        if isinstance(protocol_fact_override_raw, (int, float)):
            protocol_fact_override_rate = float(protocol_fact_override_raw)
        protocol_question_preserve_raw = phase_stats.get("protocol_question_preserve_rate")
        if isinstance(protocol_question_preserve_raw, (int, float)):
            protocol_question_preserve_rate = float(protocol_question_preserve_raw)
        protocol_coordination_preserve_raw = phase_stats.get("protocol_coordination_preserve_rate")
        if isinstance(protocol_coordination_preserve_raw, (int, float)):
            protocol_coordination_preserve_rate = float(protocol_coordination_preserve_raw)
        if messages_sent_count is None:
            sent_raw = phase_stats.get("messages_sent_count")
            if isinstance(sent_raw, (int, float)):
                messages_sent_count = int(sent_raw)
        if unique_pairs_count is None and messages_sent_count == 0:
            unique_pairs_count = 0

    script = launcher.get("script") if isinstance(launcher, dict) else None
    launch_tag = record.get("launch_tag") if isinstance(record, dict) else None
    if script:
        script_name = os.path.basename(script)
    elif launch_tag:
        script_name = str(launch_tag)
    elif mechanism_preset:
        script_name = f"preset:{mechanism_preset}"
    else:
        script_name = "unknown"
    start_time = launcher.get("start_time") if isinstance(launcher, dict) else None
    source = launcher.get("source") if isinstance(launcher, dict) else None

    map_name = record.get("map") if isinstance(record, dict) else None
    model_name = record.get("model") if isinstance(record, dict) else None
    num_agents = _safe_int(record.get("num_agents")) if isinstance(record, dict) else None
    routing_name = None
    protocol_name = None
    protocol_enabled = None
    if isinstance(routing, dict):
        routing_name = routing.get("routing_name") or routing.get("routing_strategy") or routing.get("mode")
        protocol_name = routing.get("protocol_name") or ("protocol_v2" if routing.get("protocol_enabled") else "none")
        protocol_enabled = bool(routing.get("protocol_enabled"))

    final_score = None
    if isinstance(record, dict):
        if "final_score" in record:
            final_score = record.get("final_score")
        else:
            finish = record.get("finish")
            if isinstance(finish, dict):
                final_score = finish.get("final_score")

    pair_coverage_ratio = None
    if isinstance(unique_pairs_count, (int, float)) and isinstance(num_agents, int) and num_agents > 1:
        pair_coverage_ratio = float(unique_pairs_count) / float(num_agents * (num_agents - 1))

    return {
        "dir": run_dir.name,
        "script": script_name,
        "model": model_name,
        "map": map_name,
        "max_round": max_round,
        "start_time": start_time,
        "source": source,
        "mechanism_preset": mechanism_preset,
        "routing": routing,
        "routing_name": routing_name,
        "protocol_name": protocol_name,
        "protocol_enabled": protocol_enabled,
        "num_agents": num_agents,
        "final_score": final_score,
        "message_phase_prompt_tokens": message_phase_prompt_tokens,
        "message_phase_completion_tokens": message_phase_completion_tokens,
        "message_phase_total_tokens": message_phase_total_tokens,
        "overall_completion_tokens": overall_completion_tokens,
        "message_exchange_tokens": message_exchange_tokens,
        "message_exchange_llm_generated_tokens": message_exchange_llm_generated_tokens,
        "message_exchange_deterministic_tokens": message_exchange_deterministic_tokens,
        "messages_sent_count": messages_sent_count,
        "unique_pairs_count": unique_pairs_count,
        "pair_coverage_ratio": pair_coverage_ratio,
        "send_no_rate": send_no_rate,
        "first_choice_rate": first_choice_rate,
        "repeat_pair_bias": repeat_pair_bias,
        "anti_sticky_hit_rate": anti_sticky_hit_rate,
        "protocol_draft_preserve_rate": protocol_draft_preserve_rate,
        "protocol_fact_override_rate": protocol_fact_override_rate,
        "protocol_question_preserve_rate": protocol_question_preserve_rate,
        "protocol_coordination_preserve_rate": protocol_coordination_preserve_rate,
    }


def process_scan(
    base_dir: Path,
    start_from: Optional[str] = None,
    end_until: Optional[str] = None,
    min_max_round: Optional[int] = 50,
    verbose: bool = False,
) -> Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    base_key = base_dir.name
    grouped: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {base_key: {}}

    subdirs = list_sorted_subdirs(base_dir)
    if not subdirs:
        if verbose:
            print(f"[warn] No subdirectories under {base_dir}")
        return grouped

    start_idx = find_start_index(subdirs, start_from) if start_from is not None else 0
    end_excl = find_end_exclusive_index(subdirs, end_until) if end_until is not None else len(subdirs)

    if start_idx >= end_excl:
        if verbose:
            print(f"[warn] Empty range for {base_dir.name}: start_idx={start_idx}, end_excl={end_excl}")
        return grouped

    for run_dir in subdirs[start_idx:end_excl]:
        if any(run_dir.glob("benchmark_*.json")) or any(run_dir.glob("unscored_*.json")):
            raise ValueError("API runs require summarize_results.py. Use a separate legacy log directory.")
        meta_path = run_dir / "meta_log.json"
        meta = read_meta_log(meta_path)
        if meta is None:
            if verbose:
                print(f"[skip] Missing or invalid meta: {meta_path}")
            continue

        model_key = detect_model_from_dirname(run_dir.name)
        entry = extract_entry(run_dir, meta)
        if not entry.get("map"):
            if verbose:
                print(f"[skip] Missing map in meta: {meta_path}")
            continue
        entry_max_round = entry.get("max_round")
        if (
            isinstance(min_max_round, int)
            and min_max_round > 0
            and isinstance(entry_max_round, int)
            and entry_max_round < min_max_round
        ):
            if verbose:
                print(
                    f"[skip] max_round {entry_max_round} < {min_max_round}: {run_dir.name}"
                )
            continue
        script_key = entry.get("script") or "unknown"

        base_bucket = grouped[base_key]
        if model_key not in base_bucket:
            base_bucket[model_key] = {}
        if script_key not in base_bucket[model_key]:
            base_bucket[model_key][script_key] = []
        base_bucket[model_key][script_key].append(entry)

    return grouped


def merge_groupings(dest: Dict[str, Any], src: Dict[str, Any]) -> None:
    for base_key, base_map in src.items():
        if base_key not in dest:
            dest[base_key] = {}
        for model_key, model_map in base_map.items():
            if model_key not in dest[base_key]:
                dest[base_key][model_key] = {}
            for script_key, entries in model_map.items():
                if script_key not in dest[base_key][model_key]:
                    dest[base_key][model_key][script_key] = []
                dest[base_key][model_key][script_key].extend(entries)


def _routing_key(routing: Any) -> str:
    try:
        return json.dumps(routing, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(routing)


def aggregate_by_map_model(summary: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]) -> Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    aggregated: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    for base_key, base_map in summary.items():
        map_groups: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        for model_map in base_map.values():
            for _script_name, entries in model_map.items():
                for e in entries:
                    map_name = e.get("map") or "unknown"
                    model_name = e.get("model") or "unknown"
                    routing = e.get("routing")
                    score = e.get("final_score")
                    msg_phase_prompt_tok = e.get("message_phase_prompt_tokens")
                    msg_phase_tok = e.get("message_phase_completion_tokens")
                    msg_phase_total_tok = e.get("message_phase_total_tokens")
                    overall_completion_tok = e.get("overall_completion_tokens")
                    msg_exchange_tok = e.get("message_exchange_tokens")
                    msg_exchange_llm_tok = e.get("message_exchange_llm_generated_tokens")
                    msg_exchange_det_tok = e.get("message_exchange_deterministic_tokens")
                    messages_sent_count = e.get("messages_sent_count")
                    unique_pairs_count = e.get("unique_pairs_count")
                    send_no_rate = e.get("send_no_rate")
                    first_choice_rate = e.get("first_choice_rate")
                    repeat_pair_bias = e.get("repeat_pair_bias")
                    anti_sticky_hit_rate = e.get("anti_sticky_hit_rate")
                    protocol_draft_preserve_rate = e.get("protocol_draft_preserve_rate")
                    protocol_fact_override_rate = e.get("protocol_fact_override_rate")
                    protocol_question_preserve_rate = e.get("protocol_question_preserve_rate")
                    protocol_coordination_preserve_rate = e.get("protocol_coordination_preserve_rate")
                    pair_coverage_ratio = e.get("pair_coverage_ratio")
                    if map_name not in map_groups:
                        map_groups[map_name] = {}
                    if model_name not in map_groups[map_name]:
                        map_groups[map_name][model_name] = {}
                    bucket = map_groups[map_name][model_name]
                    key = _routing_key(routing)
                    if key not in bucket:
                        bucket[key] = {
                            "routing": routing,
                            "scores": [],
                            "message_exchange_tokens": [],
                            "message_exchange_llm_generated_tokens": [],
                            "message_exchange_deterministic_tokens": [],
                            "messages_sent_count": [],
                            "unique_pairs_count": [],
                            "send_no_rate": [],
                            "first_choice_rate": [],
                            "repeat_pair_bias": [],
                            "anti_sticky_hit_rate": [],
                            "protocol_draft_preserve_rate": [],
                            "protocol_fact_override_rate": [],
                            "protocol_question_preserve_rate": [],
                            "protocol_coordination_preserve_rate": [],
                            "pair_coverage_ratio": [],
                            "message_prompt_tokens": [],
                            "message_phase_completion_tokens": [],
                            "message_phase_total_tokens": [],
                            "overall_completion_tokens": [],
                        }
                    if isinstance(score, (int, float)):
                        bucket[key]["scores"].append(score)
                        bucket[key]["message_exchange_tokens"].append(
                            msg_exchange_tok if isinstance(msg_exchange_tok, (int, float)) else None
                        )
                        bucket[key]["message_exchange_llm_generated_tokens"].append(
                            msg_exchange_llm_tok if isinstance(msg_exchange_llm_tok, (int, float)) else None
                        )
                        bucket[key]["message_exchange_deterministic_tokens"].append(
                            msg_exchange_det_tok if isinstance(msg_exchange_det_tok, (int, float)) else None
                        )
                        bucket[key]["messages_sent_count"].append(
                            messages_sent_count if isinstance(messages_sent_count, (int, float)) else None
                        )
                        bucket[key]["unique_pairs_count"].append(
                            unique_pairs_count if isinstance(unique_pairs_count, (int, float)) else None
                        )
                        bucket[key]["send_no_rate"].append(
                            send_no_rate if isinstance(send_no_rate, (int, float)) else None
                        )
                        bucket[key]["first_choice_rate"].append(
                            first_choice_rate if isinstance(first_choice_rate, (int, float)) else None
                        )
                        bucket[key]["repeat_pair_bias"].append(
                            repeat_pair_bias if isinstance(repeat_pair_bias, (int, float)) else None
                        )
                        bucket[key]["anti_sticky_hit_rate"].append(
                            anti_sticky_hit_rate if isinstance(anti_sticky_hit_rate, (int, float)) else None
                        )
                        bucket[key]["protocol_draft_preserve_rate"].append(
                            protocol_draft_preserve_rate if isinstance(protocol_draft_preserve_rate, (int, float)) else None
                        )
                        bucket[key]["protocol_fact_override_rate"].append(
                            protocol_fact_override_rate if isinstance(protocol_fact_override_rate, (int, float)) else None
                        )
                        bucket[key]["protocol_question_preserve_rate"].append(
                            protocol_question_preserve_rate if isinstance(protocol_question_preserve_rate, (int, float)) else None
                        )
                        bucket[key]["protocol_coordination_preserve_rate"].append(
                            protocol_coordination_preserve_rate if isinstance(protocol_coordination_preserve_rate, (int, float)) else None
                        )
                        bucket[key]["pair_coverage_ratio"].append(
                            pair_coverage_ratio if isinstance(pair_coverage_ratio, (int, float)) else None
                        )
                        bucket[key]["message_prompt_tokens"].append(
                            msg_phase_prompt_tok if isinstance(msg_phase_prompt_tok, (int, float)) else None
                        )
                        bucket[key]["message_phase_completion_tokens"].append(
                            msg_phase_tok if isinstance(msg_phase_tok, (int, float)) else None
                        )
                        bucket[key]["message_phase_total_tokens"].append(
                            msg_phase_total_tok if isinstance(msg_phase_total_tok, (int, float)) else None
                        )
                        bucket[key]["overall_completion_tokens"].append(
                            overall_completion_tok if isinstance(overall_completion_tok, (int, float)) else None
                        )
        aggregated[base_key] = {}
        for map_name, model_map in map_groups.items():
            aggregated[base_key][map_name] = {}
            for model_name, routing_map in model_map.items():
                groups_list: List[Dict[str, Any]] = []
                for g in routing_map.values():
                    scores = [s for s in g.get("scores", []) if isinstance(s, (int, float))]
                    total = sum(scores)
                    avg = (total / len(scores)) if scores else None
                    msg_exchange = [t for t in g.get("message_exchange_tokens", []) if isinstance(t, (int, float))]
                    msg_exchange_llm = [t for t in g.get("message_exchange_llm_generated_tokens", []) if isinstance(t, (int, float))]
                    msg_exchange_det = [t for t in g.get("message_exchange_deterministic_tokens", []) if isinstance(t, (int, float))]
                    msg_sent = [t for t in g.get("messages_sent_count", []) if isinstance(t, (int, float))]
                    uniq_pairs = [t for t in g.get("unique_pairs_count", []) if isinstance(t, (int, float))]
                    send_no = [t for t in g.get("send_no_rate", []) if isinstance(t, (int, float))]
                    first_choice = [t for t in g.get("first_choice_rate", []) if isinstance(t, (int, float))]
                    repeat_bias = [t for t in g.get("repeat_pair_bias", []) if isinstance(t, (int, float))]
                    anti_sticky = [t for t in g.get("anti_sticky_hit_rate", []) if isinstance(t, (int, float))]
                    draft_preserve = [t for t in g.get("protocol_draft_preserve_rate", []) if isinstance(t, (int, float))]
                    fact_override = [t for t in g.get("protocol_fact_override_rate", []) if isinstance(t, (int, float))]
                    question_preserve = [t for t in g.get("protocol_question_preserve_rate", []) if isinstance(t, (int, float))]
                    coordination_preserve = [t for t in g.get("protocol_coordination_preserve_rate", []) if isinstance(t, (int, float))]
                    pair_coverage = [t for t in g.get("pair_coverage_ratio", []) if isinstance(t, (int, float))]
                    msg_exchange_total = sum(msg_exchange)
                    msg_exchange_avg = (msg_exchange_total / len(msg_exchange)) if msg_exchange else None
                    msg_exchange_llm_total = sum(msg_exchange_llm)
                    msg_exchange_llm_avg = (msg_exchange_llm_total / len(msg_exchange_llm)) if msg_exchange_llm else None
                    msg_exchange_det_total = sum(msg_exchange_det)
                    msg_exchange_det_avg = (msg_exchange_det_total / len(msg_exchange_det)) if msg_exchange_det else None
                    msg_sent_total = sum(msg_sent)
                    msg_sent_avg = (msg_sent_total / len(msg_sent)) if msg_sent else None
                    uniq_pairs_total = sum(uniq_pairs)
                    uniq_pairs_avg = (uniq_pairs_total / len(uniq_pairs)) if uniq_pairs else None
                    send_no_avg = (sum(send_no) / len(send_no)) if send_no else None
                    first_choice_avg = (sum(first_choice) / len(first_choice)) if first_choice else None
                    repeat_bias_avg = (sum(repeat_bias) / len(repeat_bias)) if repeat_bias else None
                    anti_sticky_avg = (sum(anti_sticky) / len(anti_sticky)) if anti_sticky else None
                    draft_preserve_avg = (sum(draft_preserve) / len(draft_preserve)) if draft_preserve else None
                    fact_override_avg = (sum(fact_override) / len(fact_override)) if fact_override else None
                    question_preserve_avg = (sum(question_preserve) / len(question_preserve)) if question_preserve else None
                    coordination_preserve_avg = (sum(coordination_preserve) / len(coordination_preserve)) if coordination_preserve else None
                    pair_coverage_avg = (sum(pair_coverage) / len(pair_coverage)) if pair_coverage else None
                    msg_prompt = [t for t in g.get("message_prompt_tokens", []) if isinstance(t, (int, float))]
                    msg_prompt_total = sum(msg_prompt)
                    msg_prompt_avg = (msg_prompt_total / len(msg_prompt)) if msg_prompt else None
                    msg = [t for t in g.get("message_phase_completion_tokens", []) if isinstance(t, (int, float))]
                    msg_total = sum(msg)
                    msg_avg = (msg_total / len(msg)) if msg else None
                    msg_total_all = [t for t in g.get("message_phase_total_tokens", []) if isinstance(t, (int, float))]
                    msg_total_sum = sum(msg_total_all)
                    msg_total_avg = (msg_total_sum / len(msg_total_all)) if msg_total_all else None
                    overall_completion = [t for t in g.get("overall_completion_tokens", []) if isinstance(t, (int, float))]
                    overall_completion_total = sum(overall_completion)
                    overall_completion_avg = (overall_completion_total / len(overall_completion)) if overall_completion else None
                    g["scores"] = scores
                    g["total_score"] = total
                    g["avg_score"] = avg
                    g["total_message_exchange_tokens"] = msg_exchange_total
                    g["avg_message_exchange_tokens"] = msg_exchange_avg
                    g["total_message_exchange_llm_generated_tokens"] = msg_exchange_llm_total
                    g["avg_message_exchange_llm_generated_tokens"] = msg_exchange_llm_avg
                    g["total_message_exchange_deterministic_tokens"] = msg_exchange_det_total
                    g["avg_message_exchange_deterministic_tokens"] = msg_exchange_det_avg
                    g["total_messages_sent_count"] = msg_sent_total
                    g["avg_messages_sent_count"] = msg_sent_avg
                    g["total_unique_pairs_count"] = uniq_pairs_total
                    g["avg_unique_pairs_count"] = uniq_pairs_avg
                    g["avg_send_no_rate"] = send_no_avg
                    g["avg_first_choice_rate"] = first_choice_avg
                    g["avg_repeat_pair_bias"] = repeat_bias_avg
                    g["avg_anti_sticky_hit_rate"] = anti_sticky_avg
                    g["avg_protocol_draft_preserve_rate"] = draft_preserve_avg
                    g["avg_protocol_fact_override_rate"] = fact_override_avg
                    g["avg_protocol_question_preserve_rate"] = question_preserve_avg
                    g["avg_protocol_coordination_preserve_rate"] = coordination_preserve_avg
                    g["avg_pair_coverage_ratio"] = pair_coverage_avg
                    g["total_message_prompt_tokens"] = msg_prompt_total
                    g["avg_message_prompt_tokens"] = msg_prompt_avg
                    g["total_message_completion_tokens"] = msg_total
                    g["avg_message_completion_tokens"] = msg_avg
                    g["total_message_llm_tokens"] = msg_total_sum
                    g["avg_message_llm_tokens"] = msg_total_avg
                    g["total_all_completion_tokens"] = overall_completion_total
                    g["avg_all_completion_tokens"] = overall_completion_avg
                    groups_list.append(g)
                aggregated[base_key][map_name][model_name] = groups_list
    return aggregated


def transpose_map_model(aggregated: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]) -> Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    result: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}

    def _base_sort_key(base_key: str) -> Tuple[int, str]:
        if base_key == ".memory_both_and_routing_logs":
            idx = 0
        elif base_key == ".preset_logs":
            idx = 1
        elif base_key == ".all_features_logs":
            idx = 3
        else:
            idx = 2
        return (idx, base_key)

    for base_key in sorted(aggregated.keys(), key=_base_sort_key):
        map_map = aggregated[base_key]
        for map_name, model_map in map_map.items():
            result.setdefault(map_name, {})
            for model_name, groups in model_map.items():
                result[map_name].setdefault(model_name, {})
                result[map_name][model_name][base_key] = groups
    return result


def build_by_script_map(summary: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    by_script: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for base_key, base_map in summary.items():
        for model_map in base_map.values():
            for script_name, entries in model_map.items():
                by_script.setdefault(script_name, {})
                target = by_script[script_name]
                for e in entries:
                    run_dir = e.get("dir") or ""
                    if not run_dir:
                        continue
                    target[run_dir] = {
                        "routing": e.get("routing"),
                        "final_score": e.get("final_score"),
                        "message_exchange_tokens": e.get("message_exchange_tokens"),
                        "message_exchange_llm_generated_tokens": e.get("message_exchange_llm_generated_tokens"),
                        "message_exchange_deterministic_tokens": e.get("message_exchange_deterministic_tokens"),
                        "message_phase_prompt_tokens": e.get("message_phase_prompt_tokens"),
                        "message_phase_completion_tokens": e.get("message_phase_completion_tokens"),
                        "message_phase_total_tokens": e.get("message_phase_total_tokens"),
                        "overall_completion_tokens": e.get("overall_completion_tokens"),
                        "base": base_key,
                    }
    return by_script


def build_intermediate_rows(
    transposed: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]],
    scores_per_group: Optional[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _base_sort_key(base_key: str) -> Tuple[int, str]:
        if base_key == ".memory_both_and_routing_logs":
            idx = 0
        elif base_key == ".preset_logs":
            idx = 1
        elif base_key == ".all_features_logs":
            idx = 3
        else:
            idx = 2
        return (idx, base_key)

    def _group_sort_key(group: Dict[str, Any]) -> Tuple[int, str]:
        routing = group.get("routing") if isinstance(group, dict) else {}
        mode = str((routing or {}).get("mode") or "").strip().lower() if isinstance(routing, dict) else ""
        return (0 if mode == "base" else 1, mode)

    fixed_mode = isinstance(scores_per_group, int) and scores_per_group > 0
    expected_runs_by_combo: Dict[Tuple[str, str, str], int] = {}

    if not fixed_mode:
        for map_name in sorted(transposed.keys()):
            model_map = transposed[map_name]
            for model_name in sorted(model_map.keys()):
                base_map = model_map[model_name]
                for base_key in sorted(base_map.keys(), key=_base_sort_key):
                    groups = sorted(base_map[base_key] or [], key=_group_sort_key)
                    for group in groups:
                        routing = group.get("routing") or {}
                        mode = routing.get("mode") if isinstance(routing, dict) else None
                        score_count = len([s for s in (group.get("scores") or []) if isinstance(s, (int, float))])
                        combo_key = (str(model_name), str(base_key), str(mode or ""))
                        expected_runs_by_combo[combo_key] = max(expected_runs_by_combo.get(combo_key, 0), score_count)

    for map_name in sorted(transposed.keys()):
        model_map = transposed[map_name]
        for model_name in sorted(model_map.keys()):
            base_map = model_map[model_name]
            for base_key in sorted(base_map.keys(), key=_base_sort_key):
                groups = sorted(base_map[base_key] or [], key=_group_sort_key)
                for group in groups:
                    routing = group.get("routing") or {}
                    mode = routing.get("mode") if isinstance(routing, dict) else None
                    if fixed_mode:
                        expected_runs = int(scores_per_group or 0)
                    else:
                        expected_runs = expected_runs_by_combo.get((str(model_name), str(base_key), str(mode or "")), 0)
                    scores_all = [s for s in (group.get("scores") or []) if isinstance(s, (int, float))]
                    msg_exchange_all_raw = group.get("message_exchange_tokens") or []
                    if not isinstance(msg_exchange_all_raw, list):
                        msg_exchange_all_raw = []
                    msg_exchange_llm_all_raw = group.get("message_exchange_llm_generated_tokens") or []
                    if not isinstance(msg_exchange_llm_all_raw, list):
                        msg_exchange_llm_all_raw = []
                    msg_exchange_det_all_raw = group.get("message_exchange_deterministic_tokens") or []
                    if not isinstance(msg_exchange_det_all_raw, list):
                        msg_exchange_det_all_raw = []
                    messages_sent_all_raw = group.get("messages_sent_count") or []
                    if not isinstance(messages_sent_all_raw, list):
                        messages_sent_all_raw = []
                    unique_pairs_all_raw = group.get("unique_pairs_count") or []
                    if not isinstance(unique_pairs_all_raw, list):
                        unique_pairs_all_raw = []
                    send_no_rate_all_raw = group.get("send_no_rate") or []
                    if not isinstance(send_no_rate_all_raw, list):
                        send_no_rate_all_raw = []
                    first_choice_rate_all_raw = group.get("first_choice_rate") or []
                    if not isinstance(first_choice_rate_all_raw, list):
                        first_choice_rate_all_raw = []
                    repeat_pair_bias_all_raw = group.get("repeat_pair_bias") or []
                    if not isinstance(repeat_pair_bias_all_raw, list):
                        repeat_pair_bias_all_raw = []
                    anti_sticky_all_raw = group.get("anti_sticky_hit_rate") or []
                    if not isinstance(anti_sticky_all_raw, list):
                        anti_sticky_all_raw = []
                    draft_preserve_all_raw = group.get("protocol_draft_preserve_rate") or []
                    if not isinstance(draft_preserve_all_raw, list):
                        draft_preserve_all_raw = []
                    fact_override_all_raw = group.get("protocol_fact_override_rate") or []
                    if not isinstance(fact_override_all_raw, list):
                        fact_override_all_raw = []
                    question_preserve_all_raw = group.get("protocol_question_preserve_rate") or []
                    if not isinstance(question_preserve_all_raw, list):
                        question_preserve_all_raw = []
                    coordination_preserve_all_raw = group.get("protocol_coordination_preserve_rate") or []
                    if not isinstance(coordination_preserve_all_raw, list):
                        coordination_preserve_all_raw = []
                    pair_coverage_all_raw = group.get("pair_coverage_ratio") or []
                    if not isinstance(pair_coverage_all_raw, list):
                        pair_coverage_all_raw = []
                    msg_prompt_all_raw = group.get("message_prompt_tokens") or []
                    if not isinstance(msg_prompt_all_raw, list):
                        msg_prompt_all_raw = []
                    msg_tokens_all_raw = group.get("message_phase_completion_tokens") or []
                    if not isinstance(msg_tokens_all_raw, list):
                        msg_tokens_all_raw = []
                    msg_total_all_raw = group.get("message_phase_total_tokens") or []
                    if not isinstance(msg_total_all_raw, list):
                        msg_total_all_raw = []
                    all_completion_all_raw = group.get("overall_completion_tokens") or []
                    if not isinstance(all_completion_all_raw, list):
                        all_completion_all_raw = []

                    if fixed_mode:
                        selected_scores = scores_all[-scores_per_group:]
                        selected_exchange_raw = msg_exchange_all_raw[-scores_per_group:]
                        selected_exchange_llm_raw = msg_exchange_llm_all_raw[-scores_per_group:]
                        selected_exchange_det_raw = msg_exchange_det_all_raw[-scores_per_group:]
                        selected_messages_sent_raw = messages_sent_all_raw[-scores_per_group:]
                        selected_unique_pairs_raw = unique_pairs_all_raw[-scores_per_group:]
                        selected_send_no_rate_raw = send_no_rate_all_raw[-scores_per_group:]
                        selected_first_choice_rate_raw = first_choice_rate_all_raw[-scores_per_group:]
                        selected_repeat_pair_bias_raw = repeat_pair_bias_all_raw[-scores_per_group:]
                        selected_anti_sticky_raw = anti_sticky_all_raw[-scores_per_group:]
                        selected_draft_preserve_raw = draft_preserve_all_raw[-scores_per_group:]
                        selected_fact_override_raw = fact_override_all_raw[-scores_per_group:]
                        selected_question_preserve_raw = question_preserve_all_raw[-scores_per_group:]
                        selected_coordination_preserve_raw = coordination_preserve_all_raw[-scores_per_group:]
                        selected_pair_coverage_raw = pair_coverage_all_raw[-scores_per_group:]
                        selected_prompt_raw = msg_prompt_all_raw[-scores_per_group:]
                        selected_msg_raw = msg_tokens_all_raw[-scores_per_group:]
                        selected_total_raw = msg_total_all_raw[-scores_per_group:]
                        selected_all_completion_raw = msg_tokens_all_raw[-scores_per_group:]
                    else:
                        selected_scores = scores_all
                        selected_exchange_raw = msg_exchange_all_raw
                        selected_exchange_llm_raw = msg_exchange_llm_all_raw
                        selected_exchange_det_raw = msg_exchange_det_all_raw
                        selected_messages_sent_raw = messages_sent_all_raw
                        selected_unique_pairs_raw = unique_pairs_all_raw
                        selected_send_no_rate_raw = send_no_rate_all_raw
                        selected_first_choice_rate_raw = first_choice_rate_all_raw
                        selected_repeat_pair_bias_raw = repeat_pair_bias_all_raw
                        selected_anti_sticky_raw = anti_sticky_all_raw
                        selected_draft_preserve_raw = draft_preserve_all_raw
                        selected_fact_override_raw = fact_override_all_raw
                        selected_question_preserve_raw = question_preserve_all_raw
                        selected_coordination_preserve_raw = coordination_preserve_all_raw
                        selected_pair_coverage_raw = pair_coverage_all_raw
                        selected_prompt_raw = msg_prompt_all_raw
                        selected_msg_raw = msg_tokens_all_raw
                        selected_total_raw = msg_total_all_raw
                        selected_all_completion_raw = msg_tokens_all_raw

                    numeric_exchange = [t for t in selected_exchange_raw if isinstance(t, (int, float))]
                    numeric_exchange_llm = [t for t in selected_exchange_llm_raw if isinstance(t, (int, float))]
                    numeric_exchange_det = [t for t in selected_exchange_det_raw if isinstance(t, (int, float))]
                    numeric_messages_sent = [t for t in selected_messages_sent_raw if isinstance(t, (int, float))]
                    numeric_unique_pairs = [t for t in selected_unique_pairs_raw if isinstance(t, (int, float))]
                    numeric_send_no_rate = [t for t in selected_send_no_rate_raw if isinstance(t, (int, float))]
                    numeric_first_choice_rate = [t for t in selected_first_choice_rate_raw if isinstance(t, (int, float))]
                    numeric_repeat_pair_bias = [t for t in selected_repeat_pair_bias_raw if isinstance(t, (int, float))]
                    numeric_anti_sticky = [t for t in selected_anti_sticky_raw if isinstance(t, (int, float))]
                    numeric_draft_preserve = [t for t in selected_draft_preserve_raw if isinstance(t, (int, float))]
                    numeric_fact_override = [t for t in selected_fact_override_raw if isinstance(t, (int, float))]
                    numeric_question_preserve = [t for t in selected_question_preserve_raw if isinstance(t, (int, float))]
                    numeric_coordination_preserve = [t for t in selected_coordination_preserve_raw if isinstance(t, (int, float))]
                    numeric_pair_coverage = [t for t in selected_pair_coverage_raw if isinstance(t, (int, float))]
                    numeric_prompt = [t for t in selected_prompt_raw if isinstance(t, (int, float))]
                    numeric_msg = [t for t in selected_msg_raw if isinstance(t, (int, float))]
                    numeric_total = [t for t in selected_total_raw if isinstance(t, (int, float))]
                    numeric_all_completion = [t for t in selected_all_completion_raw if isinstance(t, (int, float))]
                    score_total = sum(selected_scores)
                    score_count = len(selected_scores)
                    score_avg = (score_total / score_count) if score_count else None
                    exchange_total = sum(numeric_exchange)
                    exchange_count = len(numeric_exchange)
                    exchange_avg = (exchange_total / exchange_count) if exchange_count else None
                    exchange_llm_total = sum(numeric_exchange_llm)
                    exchange_llm_count = len(numeric_exchange_llm)
                    exchange_llm_avg = (exchange_llm_total / exchange_llm_count) if exchange_llm_count else None
                    exchange_det_total = sum(numeric_exchange_det)
                    exchange_det_count = len(numeric_exchange_det)
                    exchange_det_avg = (exchange_det_total / exchange_det_count) if exchange_det_count else None
                    messages_sent_total = sum(numeric_messages_sent)
                    messages_sent_count = len(numeric_messages_sent)
                    messages_sent_avg = (messages_sent_total / messages_sent_count) if messages_sent_count else None
                    unique_pairs_total = sum(numeric_unique_pairs)
                    unique_pairs_count = len(numeric_unique_pairs)
                    unique_pairs_avg = (unique_pairs_total / unique_pairs_count) if unique_pairs_count else None
                    send_no_rate_avg = (sum(numeric_send_no_rate) / len(numeric_send_no_rate)) if numeric_send_no_rate else None
                    first_choice_rate_avg = (sum(numeric_first_choice_rate) / len(numeric_first_choice_rate)) if numeric_first_choice_rate else None
                    repeat_pair_bias_avg = (sum(numeric_repeat_pair_bias) / len(numeric_repeat_pair_bias)) if numeric_repeat_pair_bias else None
                    anti_sticky_hit_rate_avg = (sum(numeric_anti_sticky) / len(numeric_anti_sticky)) if numeric_anti_sticky else None
                    draft_preserve_rate_avg = (sum(numeric_draft_preserve) / len(numeric_draft_preserve)) if numeric_draft_preserve else None
                    fact_override_rate_avg = (sum(numeric_fact_override) / len(numeric_fact_override)) if numeric_fact_override else None
                    question_preserve_rate_avg = (sum(numeric_question_preserve) / len(numeric_question_preserve)) if numeric_question_preserve else None
                    coordination_preserve_rate_avg = (sum(numeric_coordination_preserve) / len(numeric_coordination_preserve)) if numeric_coordination_preserve else None
                    pair_coverage_ratio_avg = (sum(numeric_pair_coverage) / len(numeric_pair_coverage)) if numeric_pair_coverage else None
                    prompt_total = sum(numeric_prompt)
                    prompt_count = len(numeric_prompt)
                    prompt_avg = (prompt_total / prompt_count) if prompt_count else None
                    msg_total = sum(numeric_msg)
                    msg_count = len(numeric_msg)
                    msg_avg = (msg_total / msg_count) if msg_count else None
                    llm_total = sum(numeric_total)
                    llm_count = len(numeric_total)
                    llm_avg = (llm_total / llm_count) if llm_count else None
                    all_completion_total = sum(numeric_all_completion)
                    all_completion_count = len(numeric_all_completion)
                    all_completion_avg = (all_completion_total / all_completion_count) if all_completion_count else None
                    score_per_1k_comm = (score_avg / (exchange_llm_avg / 1000.0)) if exchange_llm_avg not in (None, 0) and score_avg is not None else None
                    score_per_1k_comm_llm = (score_avg / (exchange_llm_avg / 1000.0)) if exchange_llm_avg not in (None, 0) and score_avg is not None else None
                    score_per_1k_llm = (score_avg / (llm_avg / 1000.0)) if llm_avg not in (None, 0) and score_avg is not None else None
                    missing_runs = max(0, int(expected_runs) - int(score_count))

                    rows.append(
                        {
                            "map": map_name,
                            "model": model_name,
                            "base": base_key,
                            "routing_enabled": routing.get("enabled") if isinstance(routing, dict) else None,
                            "routing_mode": routing.get("mode") if isinstance(routing, dict) else None,
                            "routing_name": routing.get("routing_name") if isinstance(routing, dict) else None,
                            "protocol_name": routing.get("protocol_name") if isinstance(routing, dict) else None,
                            "protocol_enabled": routing.get("protocol_enabled") if isinstance(routing, dict) else None,
                            "routing_ring_mode": routing.get("ring_mode") if isinstance(routing, dict) else None,
                            "selected_scores": selected_scores,
                            "score_count": score_count,
                            "total_score": score_total,
                            "avg_score": score_avg,
                            "selected_message_exchange_tokens": selected_exchange_raw,
                            "selected_message_exchange_llm_generated_tokens": selected_exchange_llm_raw,
                            "selected_message_exchange_deterministic_tokens": selected_exchange_det_raw,
                            "message_exchange_count": exchange_count,
                            "total_message_exchange_tokens": exchange_total,
                            "avg_message_exchange_tokens": exchange_avg,
                            "message_exchange_llm_generated_count": exchange_llm_count,
                            "total_message_exchange_llm_generated_tokens": exchange_llm_total,
                            "avg_message_exchange_llm_generated_tokens": exchange_llm_avg,
                            "message_exchange_deterministic_count": exchange_det_count,
                            "total_message_exchange_deterministic_tokens": exchange_det_total,
                            "avg_message_exchange_deterministic_tokens": exchange_det_avg,
                            "selected_messages_sent_count": selected_messages_sent_raw,
                            "messages_sent_count": messages_sent_count,
                            "total_messages_sent_count": messages_sent_total,
                            "messages_sent_avg": messages_sent_avg,
                            "selected_unique_pairs_count": selected_unique_pairs_raw,
                            "unique_pairs_count": unique_pairs_count,
                            "total_unique_pairs_count": unique_pairs_total,
                            "unique_pairs_avg": unique_pairs_avg,
                            "selected_send_no_rate": selected_send_no_rate_raw,
                            "send_no_rate_count": len(numeric_send_no_rate),
                            "send_no_rate_avg": send_no_rate_avg,
                            "selected_first_choice_rate": selected_first_choice_rate_raw,
                            "first_choice_rate_count": len(numeric_first_choice_rate),
                            "first_choice_rate_avg": first_choice_rate_avg,
                            "selected_repeat_pair_bias": selected_repeat_pair_bias_raw,
                            "repeat_pair_bias_count": len(numeric_repeat_pair_bias),
                            "repeat_pair_bias_avg": repeat_pair_bias_avg,
                            "selected_anti_sticky_hit_rate": selected_anti_sticky_raw,
                            "anti_sticky_hit_rate_count": len(numeric_anti_sticky),
                            "anti_sticky_hit_rate_avg": anti_sticky_hit_rate_avg,
                            "selected_protocol_draft_preserve_rate": selected_draft_preserve_raw,
                            "protocol_draft_preserve_rate_count": len(numeric_draft_preserve),
                            "protocol_draft_preserve_rate_avg": draft_preserve_rate_avg,
                            "selected_protocol_fact_override_rate": selected_fact_override_raw,
                            "protocol_fact_override_rate_count": len(numeric_fact_override),
                            "protocol_fact_override_rate_avg": fact_override_rate_avg,
                            "selected_protocol_question_preserve_rate": selected_question_preserve_raw,
                            "protocol_question_preserve_rate_count": len(numeric_question_preserve),
                            "protocol_question_preserve_rate_avg": question_preserve_rate_avg,
                            "selected_protocol_coordination_preserve_rate": selected_coordination_preserve_raw,
                            "protocol_coordination_preserve_rate_count": len(numeric_coordination_preserve),
                            "protocol_coordination_preserve_rate_avg": coordination_preserve_rate_avg,
                            "selected_pair_coverage_ratio": selected_pair_coverage_raw,
                            "pair_coverage_ratio_count": len(numeric_pair_coverage),
                            "pair_coverage_ratio_avg": pair_coverage_ratio_avg,
                            "selected_message_prompt_tokens": selected_prompt_raw,
                            "message_prompt_count": prompt_count,
                            "total_message_prompt_tokens": prompt_total,
                            "avg_message_prompt_tokens": prompt_avg,
                            "selected_message_completion_tokens": selected_exchange_llm_raw,
                            "message_completion_count": exchange_llm_count,
                            "total_message_completion_tokens": exchange_llm_total,
                            "avg_message_completion_tokens": exchange_llm_avg,
                            "selected_message_llm_total_tokens": selected_total_raw,
                            "message_llm_total_count": llm_count,
                            "total_message_llm_total_tokens": llm_total,
                            "avg_message_llm_total_tokens": llm_avg,
                            "selected_message_phase_completion_tokens": selected_all_completion_raw,
                            "message_phase_completion_count": all_completion_count,
                            "total_message_phase_completion_tokens": all_completion_total,
                            "avg_message_phase_completion_tokens": all_completion_avg,
                            "selected_all_completion_tokens": selected_all_completion_raw,
                            "all_completion_count": msg_count,
                            "total_all_completion_tokens": msg_total,
                            "avg_all_completion_tokens": msg_avg,
                            "expected_runs": int(expected_runs),
                            "missing_runs": missing_runs,
                            "count_vs_expected": f"{score_count}/{expected_runs}" if expected_runs else str(score_count),
                            "is_complete": bool(expected_runs > 0 and score_count >= expected_runs),
                            "score_per_1k_comm_tokens": score_per_1k_comm,
                            "score_per_1k_comm_llm_generated_tokens": score_per_1k_comm_llm,
                            "score_per_1k_llm_tokens": score_per_1k_llm,
                        }
                    )
    return rows


def write_intermediate_csv(rows: List[Dict[str, Any]], csv_path: Path, scores_per_group: Optional[int]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fixed_mode = isinstance(scores_per_group, int) and scores_per_group > 0

    base_fields = [
        "map",
        "model",
        "base",
        "routing_enabled",
        "routing_mode",
        "routing_name",
        "protocol_name",
        "protocol_enabled",
        "routing_ring_mode",
    ]

    repeated_specs = [
        ("selected_scores", "score"),
        ("selected_message_exchange_tokens", "message_exchange_tokens"),
        ("selected_message_exchange_llm_generated_tokens", "message_exchange_llm_generated_tokens"),
        ("selected_message_exchange_deterministic_tokens", "message_exchange_deterministic_tokens"),
        ("selected_messages_sent_count", "messages_sent_count"),
        ("selected_unique_pairs_count", "unique_pairs_count"),
        ("selected_send_no_rate", "send_no_rate"),
        ("selected_first_choice_rate", "first_choice_rate"),
        ("selected_repeat_pair_bias", "repeat_pair_bias"),
        ("selected_anti_sticky_hit_rate", "anti_sticky_hit_rate"),
        ("selected_protocol_draft_preserve_rate", "protocol_draft_preserve_rate"),
        ("selected_protocol_fact_override_rate", "protocol_fact_override_rate"),
        ("selected_protocol_question_preserve_rate", "protocol_question_preserve_rate"),
        ("selected_protocol_coordination_preserve_rate", "protocol_coordination_preserve_rate"),
        ("selected_pair_coverage_ratio", "pair_coverage_ratio"),
        ("selected_message_prompt_tokens", "message_prompt_tokens"),
        ("selected_message_completion_tokens", "message_completion_tokens"),
        ("selected_message_llm_total_tokens", "message_llm_total_tokens"),
        ("selected_message_phase_completion_tokens", "message_phase_completion_tokens"),
        ("selected_all_completion_tokens", "all_completion_tokens"),
    ]

    summary_fields = [
        "expected_runs",
        "missing_runs",
        "count_vs_expected",
        "is_complete",
        "total_score",
        "avg_score",
        "message_exchange_count",
        "total_message_exchange_tokens",
        "avg_message_exchange_tokens",
        "message_exchange_llm_generated_count",
        "total_message_exchange_llm_generated_tokens",
        "avg_message_exchange_llm_generated_tokens",
        "message_exchange_deterministic_count",
        "total_message_exchange_deterministic_tokens",
        "avg_message_exchange_deterministic_tokens",
        "messages_sent_count",
        "total_messages_sent_count",
        "messages_sent_avg",
        "unique_pairs_count",
        "total_unique_pairs_count",
        "unique_pairs_avg",
        "send_no_rate_count",
        "send_no_rate_avg",
        "first_choice_rate_count",
        "first_choice_rate_avg",
        "repeat_pair_bias_count",
        "repeat_pair_bias_avg",
        "anti_sticky_hit_rate_count",
        "anti_sticky_hit_rate_avg",
        "protocol_draft_preserve_rate_count",
        "protocol_draft_preserve_rate_avg",
        "protocol_fact_override_rate_count",
        "protocol_fact_override_rate_avg",
        "protocol_question_preserve_rate_count",
        "protocol_question_preserve_rate_avg",
        "protocol_coordination_preserve_rate_count",
        "protocol_coordination_preserve_rate_avg",
        "pair_coverage_ratio_count",
        "pair_coverage_ratio_avg",
        "message_prompt_count",
        "total_message_prompt_tokens",
        "avg_message_prompt_tokens",
        "message_completion_count",
        "total_message_completion_tokens",
        "avg_message_completion_tokens",
        "message_llm_total_count",
        "total_message_llm_total_tokens",
        "avg_message_llm_total_tokens",
        "message_phase_completion_count",
        "total_message_phase_completion_tokens",
        "avg_message_phase_completion_tokens",
        "all_completion_count",
        "total_all_completion_tokens",
        "avg_all_completion_tokens",
        "score_per_1k_comm_tokens",
        "score_per_1k_comm_llm_generated_tokens",
        "score_per_1k_llm_tokens",
    ]

    def _pad(values: Any, count: int) -> List[Any]:
        raw = list(values) if isinstance(values, list) else []
        return raw + [None] * max(0, count - len(raw))

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if fixed_mode:
            header = list(base_fields)
            for _row_key, prefix in repeated_specs:
                header.extend([f"{prefix}_{i+1}" for i in range(scores_per_group)])
            header.extend(summary_fields)
            writer.writerow(header)
        else:
            header = list(base_fields)
            for _row_key, prefix in repeated_specs:
                header.extend([f"{prefix}_values", f"{prefix}_count" if prefix != 'score' else "count"])
            header.extend(summary_fields)
            writer.writerow(header)

        for row in rows:
            base_values = [
                row.get("map"),
                row.get("model"),
                row.get("base"),
                row.get("routing_enabled"),
                row.get("routing_mode"),
                row.get("routing_name"),
                row.get("protocol_name"),
                row.get("protocol_enabled"),
                row.get("routing_ring_mode"),
            ]
            if fixed_mode:
                out_row = list(base_values)
                for row_key, _prefix in repeated_specs:
                    out_row.extend(_pad(row.get(row_key), scores_per_group))
                out_row.extend([row.get(field) for field in summary_fields])
                writer.writerow(out_row)
            else:
                out_row = list(base_values)
                for row_key, prefix in repeated_specs:
                    values = row.get(row_key) if isinstance(row.get(row_key), list) else []
                    numeric = [v for v in values if isinstance(v, (int, float))]
                    out_row.append(";".join(str(v) for v in numeric))
                    if prefix == 'score':
                        out_row.append(row.get('score_count'))
                    else:
                        count_field = f"{prefix}_count"
                        out_row.append(row.get(count_field))
                out_row.extend([row.get(field) for field in summary_fields])
                writer.writerow(out_row)


def _resolve_map_path(map_name: str, map_dir: str) -> Optional[Path]:
    direct = Path(map_name)
    if direct.is_file():
        return direct
    nested = Path(map_dir) / map_name
    if nested.is_file():
        return nested
    return None


def _compute_map_coefficients(
    maps: List[str],
    *,
    solver: str,
    map_dir: str,
    rounds: int,
    pos_format: str,
    score_values: str,
    verbose: bool = False,
) -> Dict[str, float]:
    coeffs: Dict[str, float] = {}
    for map_name in maps:
        path = _resolve_map_path(map_name, map_dir)
        if path is None:
            coeffs[map_name] = 1.0
            continue
        try:
            cmd = [
                "python3",
                solver,
                str(path),
                "--rounds",
                str(rounds),
                "--pos-format",
                pos_format,
                "--score-values",
                score_values,
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
            payload = json.loads(out)
            max_score = float(payload.get("max_score", 0))
            if verbose:
                print(f"Map: {map_name}, Max Score: {max_score}")
            coeffs[map_name] = (100.0 / max_score) if max_score > 0 else 1.0
        except Exception:
            if verbose:
                print(f"[warn] Could not compute max score for map: {map_name}")
            coeffs[map_name] = 1.0
    return coeffs


def pivot_rows(
    rows: List[Dict[str, Any]],
    *,
    bases: Optional[List[str]],
    metric: str,
    norm_by_max: bool,
    solver: str,
    map_dir: str,
    rounds: int,
    pos_format: str,
    score_values: str,
    verbose: bool = False,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    all_maps: List[str] = []
    seen_maps: set[str] = set()
    data: Dict[Tuple[str, str, str], Dict[str, Optional[float]]] = {}
    msg_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    msg_llm_generated_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    msg_deterministic_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    messages_sent: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    unique_pairs: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    send_no_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    first_choice_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    repeat_pair_biases: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    anti_sticky_hit_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    protocol_draft_preserve_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    protocol_fact_override_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    protocol_question_preserve_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    protocol_coordination_preserve_rates: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    pair_coverage_ratios: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    routing_names_by_key: Dict[Tuple[str, str, str], str] = {}
    protocol_names_by_key: Dict[Tuple[str, str, str], str] = {}
    protocol_enabled_by_key: Dict[Tuple[str, str, str], bool] = {}
    llm_prompt_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    llm_completion_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    llm_total_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    all_completion_tokens: Dict[Tuple[str, str, str], Dict[str, float]] = {}

    def _metric_token_value(row: Dict[str, Any], avg_key: str, total_key: str) -> Any:
        primary_key = avg_key if metric == "avg" else total_key
        fallback_key = total_key if metric == "avg" else avg_key
        token_value = row.get(primary_key)
        if token_value in (None, ""):
            token_value = row.get(fallback_key)
        return token_value

    for row in rows:
        base = row.get("base")
        if bases is not None and base not in bases:
            continue
        map_name = (row.get("map") or "").strip()
        if not map_name:
            continue
        model = (row.get("model") or "").strip()
        mode = (row.get("routing_mode") or "").strip()
        if not model or not base or not mode:
            continue

        value = row.get("avg_score") if metric == "avg" else row.get("total_score")
        routing_name_val = (row.get("routing_name") or "").strip()
        protocol_name_val = (row.get("protocol_name") or "").strip()
        protocol_enabled_val = row.get("protocol_enabled")
        msg_tok = row.get("avg_message_exchange_tokens")
        if msg_tok in (None, ""):
            msg_tok = row.get("total_message_exchange_tokens")
        msg_llm_tok = row.get("avg_message_exchange_llm_generated_tokens")
        if msg_llm_tok in (None, ""):
            msg_llm_tok = row.get("total_message_exchange_llm_generated_tokens")
        msg_det_tok = row.get("avg_message_exchange_deterministic_tokens")
        if msg_det_tok in (None, ""):
            msg_det_tok = row.get("total_message_exchange_deterministic_tokens")
        llm_prompt_tok = _metric_token_value(row, "avg_message_prompt_tokens", "total_message_prompt_tokens")
        llm_completion_tok = _metric_token_value(row, "avg_message_exchange_llm_generated_tokens", "total_message_exchange_llm_generated_tokens")
        llm_total_tok = _metric_token_value(row, "avg_message_llm_total_tokens", "total_message_llm_total_tokens")
        all_completion_tok = _metric_token_value(row, "avg_message_phase_completion_tokens", "total_message_phase_completion_tokens")
        if all_completion_tok in (None, ""):
            all_completion_tok = _metric_token_value(row, "avg_all_completion_tokens", "total_all_completion_tokens")
        messages_sent_val = row.get("messages_sent_avg")
        if messages_sent_val in (None, ""):
            messages_sent_val = row.get("total_messages_sent_count")
        unique_pairs_val = row.get("unique_pairs_avg")
        if unique_pairs_val in (None, ""):
            unique_pairs_val = row.get("total_unique_pairs_count")
        send_no_rate_val = row.get("send_no_rate_avg")
        first_choice_rate_val = row.get("first_choice_rate_avg")
        repeat_pair_bias_val = row.get("repeat_pair_bias_avg")
        anti_sticky_hit_val = row.get("anti_sticky_hit_rate_avg")
        protocol_draft_preserve_val = row.get("protocol_draft_preserve_rate_avg")
        protocol_fact_override_val = row.get("protocol_fact_override_rate_avg")
        protocol_question_preserve_val = row.get("protocol_question_preserve_rate_avg")
        protocol_coordination_preserve_val = row.get("protocol_coordination_preserve_rate_avg")
        pair_coverage_ratio_val = row.get("pair_coverage_ratio_avg")

        key = (model, base, mode)
        if routing_name_val:
            routing_names_by_key[key] = routing_name_val
        if protocol_name_val:
            protocol_names_by_key[key] = protocol_name_val
        if isinstance(protocol_enabled_val, bool):
            protocol_enabled_by_key[key] = protocol_enabled_val
        data.setdefault(key, {})[map_name] = float(value) if isinstance(value, (int, float)) else None
        if isinstance(msg_tok, (int, float)):
            msg_tokens.setdefault(key, {})[map_name] = float(msg_tok)
        if isinstance(msg_llm_tok, (int, float)):
            msg_llm_generated_tokens.setdefault(key, {})[map_name] = float(msg_llm_tok)
        if isinstance(msg_det_tok, (int, float)):
            msg_deterministic_tokens.setdefault(key, {})[map_name] = float(msg_det_tok)
        if isinstance(messages_sent_val, (int, float)):
            messages_sent.setdefault(key, {})[map_name] = float(messages_sent_val)
        if isinstance(unique_pairs_val, (int, float)):
            unique_pairs.setdefault(key, {})[map_name] = float(unique_pairs_val)
        if isinstance(send_no_rate_val, (int, float)):
            send_no_rates.setdefault(key, {})[map_name] = float(send_no_rate_val)
        if isinstance(first_choice_rate_val, (int, float)):
            first_choice_rates.setdefault(key, {})[map_name] = float(first_choice_rate_val)
        if isinstance(repeat_pair_bias_val, (int, float)):
            repeat_pair_biases.setdefault(key, {})[map_name] = float(repeat_pair_bias_val)
        if isinstance(anti_sticky_hit_val, (int, float)):
            anti_sticky_hit_rates.setdefault(key, {})[map_name] = float(anti_sticky_hit_val)
        if isinstance(protocol_draft_preserve_val, (int, float)):
            protocol_draft_preserve_rates.setdefault(key, {})[map_name] = float(protocol_draft_preserve_val)
        if isinstance(protocol_fact_override_val, (int, float)):
            protocol_fact_override_rates.setdefault(key, {})[map_name] = float(protocol_fact_override_val)
        if isinstance(protocol_question_preserve_val, (int, float)):
            protocol_question_preserve_rates.setdefault(key, {})[map_name] = float(protocol_question_preserve_val)
        if isinstance(protocol_coordination_preserve_val, (int, float)):
            protocol_coordination_preserve_rates.setdefault(key, {})[map_name] = float(protocol_coordination_preserve_val)
        if isinstance(pair_coverage_ratio_val, (int, float)):
            pair_coverage_ratios.setdefault(key, {})[map_name] = float(pair_coverage_ratio_val)
        if isinstance(llm_prompt_tok, (int, float)):
            llm_prompt_tokens.setdefault(key, {})[map_name] = float(llm_prompt_tok)
        if isinstance(llm_completion_tok, (int, float)):
            llm_completion_tokens.setdefault(key, {})[map_name] = float(llm_completion_tok)
        if isinstance(llm_total_tok, (int, float)):
            llm_total_tokens.setdefault(key, {})[map_name] = float(llm_total_tok)
        if isinstance(all_completion_tok, (int, float)):
            all_completion_tokens.setdefault(key, {})[map_name] = float(all_completion_tok)

        if map_name not in seen_maps:
            seen_maps.add(map_name)
            all_maps.append(map_name)

    all_maps.sort()
    coeffs: Dict[str, float] = {}
    if all_maps:
        coeffs = _compute_map_coefficients(
            all_maps,
            solver=solver,
            map_dir=map_dir,
            rounds=rounds,
            pos_format=pos_format,
            score_values=score_values,
            verbose=verbose,
        )

    def _routing_order(mode: str) -> Tuple[int, str]:
        m = (mode or "").strip().lower()
        if m == "base":
            return (-1, m)
        if m.endswith("_memory_only"):
            return (0, m)
        if "_routing_" in m:
            suffix = m.split("_routing_", 1)[1].strip()
            if suffix.startswith("protocol_"):
                bare = suffix[len("protocol_"):].strip()
                proto_order = {
                    "random": 4,
                    "basic": 5,
                    "enhanced": 6,
                }
                return (proto_order.get(bare, 99), m)
            bare_order = {
                "random": 1,
                "basic": 2,
                "enhanced": 3,
                "ring": 7,
                "star": 8,
            }
            return (bare_order.get(suffix, 99), m)
        order = {
            "memory": 0,
            "random": 1,
            "basic": 2,
            "enhanced": 3,
        }
        return (order.get(m, 99), m)

    def _base_order(base_key: str) -> Tuple[int, str]:
        order = {".memory_both_and_routing_logs": 0, ".preset_logs": 1, ".all_features_logs": 2}
        return (order.get(base_key, 2), base_key)

    out_rows: List[Dict[str, Any]] = []
    for (model, base, mode), by_map in sorted(
        data.items(), key=lambda item: (item[0][0], _base_order(item[0][1]), _routing_order(item[0][2]))
    ):
        out_row: Dict[str, Any] = {
            "model": model,
            "base": base,
            "routing_mode": mode,
            "routing_name": routing_names_by_key.get((model, base, mode), ""),
            "protocol_name": protocol_names_by_key.get((model, base, mode), "none"),
            "protocol_enabled": protocol_enabled_by_key.get((model, base, mode), False),
        }
        values: List[float] = []
        values_scaled: List[float] = []
        msg_values: List[float] = []
        msg_llm_values: List[float] = []
        msg_deterministic_values: List[float] = []
        messages_sent_values: List[float] = []
        unique_pairs_values: List[float] = []
        send_no_rate_values: List[float] = []
        first_choice_rate_values: List[float] = []
        repeat_pair_bias_values: List[float] = []
        anti_sticky_hit_values: List[float] = []
        protocol_draft_preserve_values: List[float] = []
        protocol_fact_override_values: List[float] = []
        protocol_question_preserve_values: List[float] = []
        protocol_coordination_preserve_values: List[float] = []
        pair_coverage_ratio_values: List[float] = []
        llm_prompt_values: List[float] = []
        llm_completion_values: List[float] = []
        llm_total_values: List[float] = []
        all_completion_values: List[float] = []
        efficiency_score_values: List[float] = []
        efficiency_message_completion_values: List[float] = []
        efficiency_message_phase_score_values: List[float] = []
        efficiency_message_phase_completion_values: List[float] = []
        by_map_msg = msg_tokens.get((model, base, mode), {})
        by_map_msg_llm = msg_llm_generated_tokens.get((model, base, mode), {})
        by_map_msg_det = msg_deterministic_tokens.get((model, base, mode), {})
        by_map_messages_sent = messages_sent.get((model, base, mode), {})
        by_map_unique_pairs = unique_pairs.get((model, base, mode), {})
        by_map_send_no_rate = send_no_rates.get((model, base, mode), {})
        by_map_first_choice_rate = first_choice_rates.get((model, base, mode), {})
        by_map_repeat_pair_bias = repeat_pair_biases.get((model, base, mode), {})
        by_map_anti_sticky = anti_sticky_hit_rates.get((model, base, mode), {})
        by_map_protocol_draft_preserve = protocol_draft_preserve_rates.get((model, base, mode), {})
        by_map_protocol_fact_override = protocol_fact_override_rates.get((model, base, mode), {})
        by_map_protocol_question_preserve = protocol_question_preserve_rates.get((model, base, mode), {})
        by_map_protocol_coordination_preserve = protocol_coordination_preserve_rates.get((model, base, mode), {})
        by_map_pair_coverage = pair_coverage_ratios.get((model, base, mode), {})
        by_map_llm_prompt = llm_prompt_tokens.get((model, base, mode), {})
        by_map_llm_completion = llm_completion_tokens.get((model, base, mode), {})
        by_map_llm_total = llm_total_tokens.get((model, base, mode), {})
        by_map_all_completion = all_completion_tokens.get((model, base, mode), {})

        for map_name in all_maps:
            value = by_map.get(map_name)
            normalized_value = None
            if isinstance(value, (int, float)):
                normalized_value = float(value) * float(coeffs.get(map_name, 1.0))
            msg_tok = by_map_msg.get(map_name)
            msg_llm_tok = by_map_msg_llm.get(map_name)
            msg_det_tok = by_map_msg_det.get(map_name)
            messages_sent_val = by_map_messages_sent.get(map_name)
            unique_pairs_val = by_map_unique_pairs.get(map_name)
            send_no_rate_val = by_map_send_no_rate.get(map_name)
            first_choice_rate_val = by_map_first_choice_rate.get(map_name)
            repeat_pair_bias_val = by_map_repeat_pair_bias.get(map_name)
            anti_sticky_hit_val = by_map_anti_sticky.get(map_name)
            protocol_draft_preserve_val = by_map_protocol_draft_preserve.get(map_name)
            protocol_fact_override_val = by_map_protocol_fact_override.get(map_name)
            protocol_question_preserve_val = by_map_protocol_question_preserve.get(map_name)
            protocol_coordination_preserve_val = by_map_protocol_coordination_preserve.get(map_name)
            pair_coverage_ratio_val = by_map_pair_coverage.get(map_name)
            llm_prompt_tok = by_map_llm_prompt.get(map_name)
            llm_completion_tok = by_map_llm_completion.get(map_name)
            llm_total_tok = by_map_llm_total.get(map_name)
            all_completion_tok = by_map_all_completion.get(map_name)
            if (
                isinstance(normalized_value, (int, float))
                and isinstance(llm_completion_tok, (int, float))
                and llm_completion_tok > 0
            ):
                efficiency_score_values.append(float(normalized_value))
                efficiency_message_completion_values.append(float(llm_completion_tok))
            if (
                isinstance(normalized_value, (int, float))
                and isinstance(all_completion_tok, (int, float))
                and all_completion_tok > 0
            ):
                efficiency_message_phase_score_values.append(float(normalized_value))
                efficiency_message_phase_completion_values.append(float(all_completion_tok))
            out_row[map_name] = value
            out_row[f"normalized_score__{map_name}"] = normalized_value
            out_row[f"message_exchange_llm_generated_tokens__{map_name}"] = llm_completion_tok
            out_row[f"message_phase_completion_tokens__{map_name}"] = all_completion_tok
            out_row[f"message_completion_tokens__{map_name}"] = llm_completion_tok
            out_row[f"all_completion_tokens__{map_name}"] = all_completion_tok
            out_row[f"comm_tokens__{map_name}"] = msg_tok
            out_row[f"comm_llm_generated_tokens__{map_name}"] = msg_llm_tok
            out_row[f"comm_deterministic_tokens__{map_name}"] = msg_det_tok
            out_row[f"messages_sent__{map_name}"] = messages_sent_val
            out_row[f"unique_pairs__{map_name}"] = unique_pairs_val
            out_row[f"send_no_rate__{map_name}"] = send_no_rate_val
            out_row[f"first_choice_rate__{map_name}"] = first_choice_rate_val
            out_row[f"repeat_pair_bias__{map_name}"] = repeat_pair_bias_val
            out_row[f"anti_sticky_hit_rate__{map_name}"] = anti_sticky_hit_val
            out_row[f"protocol_draft_preserve_rate__{map_name}"] = protocol_draft_preserve_val
            out_row[f"protocol_fact_override_rate__{map_name}"] = protocol_fact_override_val
            out_row[f"protocol_question_preserve_rate__{map_name}"] = protocol_question_preserve_val
            out_row[f"protocol_coordination_preserve_rate__{map_name}"] = protocol_coordination_preserve_val
            out_row[f"pair_coverage_ratio__{map_name}"] = pair_coverage_ratio_val
            out_row[f"llm_prompt_tokens__{map_name}"] = llm_prompt_tok
            out_row[f"llm_completion_tokens__{map_name}"] = llm_completion_tok
            out_row[f"llm_tokens__{map_name}"] = llm_total_tok
            if isinstance(value, (int, float)):
                values.append(float(value))
                values_scaled.append(float(normalized_value))
            if isinstance(msg_tok, (int, float)):
                msg_values.append(float(msg_tok))
            if isinstance(msg_llm_tok, (int, float)):
                msg_llm_values.append(float(msg_llm_tok))
            if isinstance(msg_det_tok, (int, float)):
                msg_deterministic_values.append(float(msg_det_tok))
            if isinstance(messages_sent_val, (int, float)):
                messages_sent_values.append(float(messages_sent_val))
            if isinstance(unique_pairs_val, (int, float)):
                unique_pairs_values.append(float(unique_pairs_val))
            if isinstance(send_no_rate_val, (int, float)):
                send_no_rate_values.append(float(send_no_rate_val))
            if isinstance(first_choice_rate_val, (int, float)):
                first_choice_rate_values.append(float(first_choice_rate_val))
            if isinstance(repeat_pair_bias_val, (int, float)):
                repeat_pair_bias_values.append(float(repeat_pair_bias_val))
            if isinstance(anti_sticky_hit_val, (int, float)):
                anti_sticky_hit_values.append(float(anti_sticky_hit_val))
            if isinstance(protocol_draft_preserve_val, (int, float)):
                protocol_draft_preserve_values.append(float(protocol_draft_preserve_val))
            if isinstance(protocol_fact_override_val, (int, float)):
                protocol_fact_override_values.append(float(protocol_fact_override_val))
            if isinstance(protocol_question_preserve_val, (int, float)):
                protocol_question_preserve_values.append(float(protocol_question_preserve_val))
            if isinstance(protocol_coordination_preserve_val, (int, float)):
                protocol_coordination_preserve_values.append(float(protocol_coordination_preserve_val))
            if isinstance(pair_coverage_ratio_val, (int, float)):
                pair_coverage_ratio_values.append(float(pair_coverage_ratio_val))
            if isinstance(llm_prompt_tok, (int, float)):
                llm_prompt_values.append(float(llm_prompt_tok))
            if isinstance(llm_completion_tok, (int, float)):
                llm_completion_values.append(float(llm_completion_tok))
            if isinstance(llm_total_tok, (int, float)):
                llm_total_values.append(float(llm_total_tok))
            if isinstance(all_completion_tok, (int, float)):
                all_completion_values.append(float(all_completion_tok))

        count = len(values)
        total = sum(values)
        avg = (total / count) if count else None
        total_scaled = sum(values_scaled)
        avg_scaled = (total_scaled / count) if count else None
        msg_count = len(msg_values)
        msg_total = sum(msg_values)
        msg_avg = (msg_total / msg_count) if msg_count else None
        msg_llm_count = len(msg_llm_values)
        msg_llm_total = sum(msg_llm_values)
        msg_llm_avg = (msg_llm_total / msg_llm_count) if msg_llm_count else None
        msg_det_count = len(msg_deterministic_values)
        msg_det_total = sum(msg_deterministic_values)
        msg_det_avg = (msg_det_total / msg_det_count) if msg_det_count else None
        messages_sent_count = len(messages_sent_values)
        messages_sent_total = sum(messages_sent_values)
        messages_sent_avg = (messages_sent_total / messages_sent_count) if messages_sent_count else None
        unique_pairs_count = len(unique_pairs_values)
        unique_pairs_total = sum(unique_pairs_values)
        unique_pairs_avg = (unique_pairs_total / unique_pairs_count) if unique_pairs_count else None
        send_no_rate_count = len(send_no_rate_values)
        send_no_rate_avg = (sum(send_no_rate_values) / send_no_rate_count) if send_no_rate_count else None
        first_choice_rate_count = len(first_choice_rate_values)
        first_choice_rate_avg = (sum(first_choice_rate_values) / first_choice_rate_count) if first_choice_rate_count else None
        repeat_pair_bias_count = len(repeat_pair_bias_values)
        repeat_pair_bias_avg = (sum(repeat_pair_bias_values) / repeat_pair_bias_count) if repeat_pair_bias_count else None
        anti_sticky_hit_count = len(anti_sticky_hit_values)
        anti_sticky_hit_avg = (sum(anti_sticky_hit_values) / anti_sticky_hit_count) if anti_sticky_hit_count else None
        protocol_draft_preserve_count = len(protocol_draft_preserve_values)
        protocol_draft_preserve_avg = (sum(protocol_draft_preserve_values) / protocol_draft_preserve_count) if protocol_draft_preserve_count else None
        protocol_fact_override_count = len(protocol_fact_override_values)
        protocol_fact_override_avg = (sum(protocol_fact_override_values) / protocol_fact_override_count) if protocol_fact_override_count else None
        protocol_question_preserve_count = len(protocol_question_preserve_values)
        protocol_question_preserve_avg = (sum(protocol_question_preserve_values) / protocol_question_preserve_count) if protocol_question_preserve_count else None
        protocol_coordination_preserve_count = len(protocol_coordination_preserve_values)
        protocol_coordination_preserve_avg = (sum(protocol_coordination_preserve_values) / protocol_coordination_preserve_count) if protocol_coordination_preserve_count else None
        pair_coverage_ratio_count = len(pair_coverage_ratio_values)
        pair_coverage_ratio_avg = (sum(pair_coverage_ratio_values) / pair_coverage_ratio_count) if pair_coverage_ratio_count else None
        llm_prompt_count = len(llm_prompt_values)
        llm_prompt_total = sum(llm_prompt_values)
        llm_prompt_avg = (llm_prompt_total / llm_prompt_count) if llm_prompt_count else None
        llm_completion_count = len(llm_completion_values)
        llm_completion_total = sum(llm_completion_values)
        llm_completion_avg = (llm_completion_total / llm_completion_count) if llm_completion_count else None
        llm_total_count = len(llm_total_values)
        llm_total_sum = sum(llm_total_values)
        llm_total_avg = (llm_total_sum / llm_total_count) if llm_total_count else None
        all_completion_count = len(all_completion_values)
        all_completion_total = sum(all_completion_values)
        all_completion_avg = (all_completion_total / all_completion_count) if all_completion_count else None
        expected_maps_count = len(all_maps)
        missing_maps = [map_name for map_name in all_maps if not isinstance(by_map.get(map_name), (int, float))]
        score_avg_for_stats = avg_scaled
        score_per_1k_comm = (
            score_avg_for_stats / (msg_avg / 1000.0)
            if score_avg_for_stats is not None and msg_avg not in (None, 0)
            else None
        )
        score_per_1k_comm_llm = (
            score_avg_for_stats / (msg_llm_avg / 1000.0)
            if score_avg_for_stats is not None and msg_llm_avg not in (None, 0)
            else None
        )
        score_per_1k_llm = (
            score_avg_for_stats / (llm_total_avg / 1000.0)
            if score_avg_for_stats is not None and llm_total_avg not in (None, 0)
            else None
        )
        efficiency_message_completion_total = sum(efficiency_message_completion_values)
        score_per_1k_message_completion = (
            sum(efficiency_score_values) / (efficiency_message_completion_total / 1000.0)
            if efficiency_score_values and efficiency_message_completion_total > 0
            else None
        )
        efficiency_message_phase_completion_total = sum(efficiency_message_phase_completion_values)
        score_per_1k_message_phase_completion = (
            sum(efficiency_message_phase_score_values) / (efficiency_message_phase_completion_total / 1000.0)
            if efficiency_message_phase_score_values and efficiency_message_phase_completion_total > 0
            else None
        )

        out_row["expected_maps_count"] = expected_maps_count
        out_row["maps_count"] = count
        out_row["is_complete"] = bool(expected_maps_count > 0 and count >= expected_maps_count)
        out_row["missing_maps"] = ";".join(missing_maps)
        out_row["raw_score_sum_over_maps"] = total
        out_row["raw_score_avg_over_maps"] = avg
        out_row["sum_over_maps"] = total_scaled
        out_row["avg_over_maps"] = avg_scaled
        out_row["sum_over_maps_scaled"] = total_scaled
        out_row["avg_over_maps_scaled"] = avg_scaled
        out_row["normalized_score_sum_over_maps"] = total_scaled
        out_row["normalized_score_avg_over_maps"] = avg_scaled
        out_row["message_exchange_tokens_maps_count"] = msg_count
        out_row["message_exchange_tokens_sum_over_maps"] = msg_total
        out_row["message_exchange_tokens_avg_over_maps"] = msg_avg
        out_row["message_exchange_llm_generated_tokens_maps_count"] = msg_llm_count
        out_row["message_exchange_llm_generated_tokens_sum_over_maps"] = msg_llm_total
        out_row["message_exchange_llm_generated_tokens_avg_over_maps"] = msg_llm_avg
        out_row["message_phase_completion_tokens_maps_count"] = all_completion_count
        out_row["message_phase_completion_tokens_sum_over_maps"] = all_completion_total
        out_row["message_phase_completion_tokens_avg_over_maps"] = all_completion_avg
        out_row["message_exchange_deterministic_tokens_maps_count"] = msg_det_count
        out_row["message_exchange_deterministic_tokens_sum_over_maps"] = msg_det_total
        out_row["message_exchange_deterministic_tokens_avg_over_maps"] = msg_det_avg
        out_row["messages_sent_maps_count"] = messages_sent_count
        out_row["messages_sent_sum_over_maps"] = messages_sent_total
        out_row["messages_sent_avg"] = messages_sent_avg
        out_row["unique_pairs_maps_count"] = unique_pairs_count
        out_row["unique_pairs_sum_over_maps"] = unique_pairs_total
        out_row["unique_pairs_avg"] = unique_pairs_avg
        out_row["send_no_rate_maps_count"] = send_no_rate_count
        out_row["send_no_rate_avg"] = send_no_rate_avg
        out_row["first_choice_rate_maps_count"] = first_choice_rate_count
        out_row["first_choice_rate_avg"] = first_choice_rate_avg
        out_row["repeat_pair_bias_maps_count"] = repeat_pair_bias_count
        out_row["repeat_pair_bias_avg"] = repeat_pair_bias_avg
        out_row["anti_sticky_hit_rate_maps_count"] = anti_sticky_hit_count
        out_row["anti_sticky_hit_rate_avg"] = anti_sticky_hit_avg
        out_row["protocol_draft_preserve_rate_maps_count"] = protocol_draft_preserve_count
        out_row["protocol_draft_preserve_rate_avg"] = protocol_draft_preserve_avg
        out_row["protocol_fact_override_rate_maps_count"] = protocol_fact_override_count
        out_row["protocol_fact_override_rate_avg"] = protocol_fact_override_avg
        out_row["protocol_question_preserve_rate_maps_count"] = protocol_question_preserve_count
        out_row["protocol_question_preserve_rate_avg"] = protocol_question_preserve_avg
        out_row["protocol_coordination_preserve_rate_maps_count"] = protocol_coordination_preserve_count
        out_row["protocol_coordination_preserve_rate_avg"] = protocol_coordination_preserve_avg
        out_row["pair_coverage_ratio_maps_count"] = pair_coverage_ratio_count
        out_row["pair_coverage_ratio_avg"] = pair_coverage_ratio_avg
        out_row["llm_prompt_tokens_maps_count"] = llm_prompt_count
        out_row["llm_prompt_tokens_sum_over_maps"] = llm_prompt_total
        out_row["llm_prompt_tokens_avg_over_maps"] = llm_prompt_avg
        out_row["llm_completion_tokens_maps_count"] = llm_completion_count
        out_row["llm_completion_tokens_sum_over_maps"] = llm_completion_total
        out_row["llm_completion_tokens_avg_over_maps"] = llm_completion_avg
        out_row["message_completion_tokens_maps_count"] = msg_llm_count
        out_row["message_completion_tokens_sum_over_maps"] = msg_llm_total
        out_row["message_completion_tokens_avg_over_maps"] = msg_llm_avg
        out_row["llm_tokens_maps_count"] = llm_total_count
        out_row["llm_tokens_sum_over_maps"] = llm_total_sum
        out_row["llm_tokens_avg_over_maps"] = llm_total_avg
        out_row["all_completion_tokens_maps_count"] = all_completion_count
        out_row["all_completion_tokens_sum_over_maps"] = all_completion_total
        out_row["all_completion_tokens_avg_over_maps"] = all_completion_avg
        out_row["score_per_1k_message_phase_completion_tokens"] = score_per_1k_message_phase_completion
        out_row["score_per_1k_message_completion_tokens"] = score_per_1k_message_completion
        out_row["score_per_1k_comm_tokens"] = score_per_1k_comm
        out_row["score_per_1k_comm_llm_generated_tokens"] = score_per_1k_comm_llm
        out_row["score_per_1k_llm_tokens"] = score_per_1k_llm
        out_rows.append(out_row)

    return all_maps, out_rows


def write_final_csv(out_path: Path, maps: List[str], rows: List[Dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    message_exchange_llm_generated_cols = [f"message_exchange_llm_generated_tokens__{map_name}" for map_name in maps]
    message_phase_completion_cols = [f"message_phase_completion_tokens__{map_name}" for map_name in maps]
    message_completion_cols = [f"message_completion_tokens__{map_name}" for map_name in maps]
    all_completion_cols = [f"all_completion_tokens__{map_name}" for map_name in maps]
    normalized_score_cols = [f"normalized_score__{map_name}" for map_name in maps]
    fieldnames = [
        "model",
        "base",
        "routing_mode",
        "routing_name",
        "protocol_name",
        "protocol_enabled",
    ] + maps + message_exchange_llm_generated_cols + message_phase_completion_cols + message_completion_cols + all_completion_cols + normalized_score_cols + [
        "expected_maps_count",
        "maps_count",
        "is_complete",
        "missing_maps",
        "raw_score_sum_over_maps",
        "raw_score_avg_over_maps",
        "sum_over_maps",
        "avg_over_maps",
        "normalized_score_sum_over_maps",
        "normalized_score_avg_over_maps",
        "message_exchange_llm_generated_tokens_maps_count",
        "message_exchange_llm_generated_tokens_sum_over_maps",
        "message_exchange_llm_generated_tokens_avg_over_maps",
        "message_phase_completion_tokens_maps_count",
        "message_phase_completion_tokens_sum_over_maps",
        "message_phase_completion_tokens_avg_over_maps",
        "message_completion_tokens_maps_count",
        "message_completion_tokens_sum_over_maps",
        "message_completion_tokens_avg_over_maps",
        "all_completion_tokens_maps_count",
        "all_completion_tokens_sum_over_maps",
        "all_completion_tokens_avg_over_maps",
        "score_per_1k_message_phase_completion_tokens",
        "score_per_1k_message_completion_tokens",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


_MAP_SIZE_RE = re.compile(r"^(\d+x\d+)_")


def _map_size_key(map_name: Any) -> Optional[str]:
    name = Path(str(map_name or "")).name
    match = _MAP_SIZE_RE.match(name)
    return match.group(1) if match else None


def _parse_map_sizes(raw: str) -> List[str]:
    sizes: List[str] = []
    for item in str(raw or "").split(","):
        size = item.strip()
        if size and size not in sizes:
            sizes.append(size)
    return sizes


def write_map_size_outputs(
    *,
    args: argparse.Namespace,
    transposed: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]],
    intermediate_rows: List[Dict[str, Any]],
) -> List[Tuple[str, Path, Path, Path]]:
    out_dir = Path(args.split_out_dir)
    map_sizes = _parse_map_sizes(args.split_map_sizes)
    written: List[Tuple[str, Path, Path, Path]] = []

    for map_size in map_sizes:
        size_transposed = {
            map_name: payload
            for map_name, payload in transposed.items()
            if _map_size_key(map_name) == map_size
        }
        size_rows = [
            row
            for row in intermediate_rows
            if _map_size_key(row.get("map")) == map_size
        ]
        if not size_rows:
            if args.verbose:
                print(f"[skip] No rows for map size: {map_size}")
            continue

        json_path = out_dir / f"summary_by_map_model_with_tokens_{map_size}.json"
        csv_path = out_dir / f"summary_by_map_model_with_tokens_{map_size}.csv"
        final_path = out_dir / f"model_base_mode_table_with_tokens_{map_size}.csv"

        _write_json(str(json_path), size_transposed, verbose=args.verbose)
        write_intermediate_csv(size_rows, csv_path, args.scores_per_group)
        if args.verbose:
            print(f"[ok] Wrote CSV: {csv_path}")

        maps, pivoted_rows = pivot_rows(
            size_rows,
            bases=args.bases,
            metric=args.metric,
            norm_by_max=args.norm_by_max,
            solver=args.solver,
            map_dir=args.map_dir,
            rounds=args.rounds,
            pos_format=args.pos_format,
            score_values=args.score_values,
            verbose=args.verbose,
        )
        write_final_csv(final_path, maps, pivoted_rows)
        if args.verbose:
            print(f"[ok] Wrote final pivot CSV: {final_path}")
        written.append((map_size, json_path, csv_path, final_path))

    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan experiment logs, write intermediate by-map summaries, "
            "and write the final pivot CSV in one step."
        )
    )
    parser.add_argument(
        "--scan",
        action="append",
        nargs="+",
        required=True,
        help=(
            "Scan a base directory with optional START and END bounds. "
            "Forms: 'BASE', 'BASE START', or 'BASE START END'. "
            "Use --two-arg-mode end to interpret two-arg form as 'BASE END'."
        ),
    )
    parser.add_argument(
        "--two-arg-mode",
        choices=["start", "end"],
        default="start",
        help="Interpret the second value of a two-arg --scan as START (default) or END.",
    )
    parser.add_argument(
        "--scores-per-group",
        type=int,
        default=None,
        help=(
            "Intermediate CSV mode: if set to N, keep the most recent N scores/token values "
            "per (map, model, base, routing); otherwise store all scores in compact columns."
        ),
    )
    parser.add_argument(
        "--mid-json",
        default="analysis/summary_by_map_model_with_tokens.json",
        help="Path for the intermediate map-first JSON summary.",
    )
    parser.add_argument(
        "--mid-csv",
        default="analysis/summary_by_map_model_with_tokens.csv",
        help="Path for the intermediate by-map CSV summary.",
    )
    parser.add_argument(
        "--final-out",
        default="analysis/model_base_mode_table_with_tokens.csv",
        help="Path for the final pivot CSV.",
    )
    parser.add_argument(
        "--split-map-size",
        action="store_true",
        help=(
            "Also write map-size-specific JSON/intermediate CSV/final pivot CSV outputs. "
            "Each split is re-pivoted so summary columns are recomputed within that map size."
        ),
    )
    parser.add_argument(
        "--split-map-sizes",
        default="15x15,18x18",
        help="Comma-separated map-size prefixes to split when --split-map-size is enabled.",
    )
    parser.add_argument(
        "--split-out-dir",
        default="results/by_map_size_with_tokens",
        help="Output directory for --split-map-size files.",
    )
    parser.add_argument(
        "--by-script-json",
        default=None,
        help="Optional path for a raw by-script JSON dump.",
    )
    parser.add_argument(
        "--metric",
        choices=["avg", "total"],
        default="avg",
        help=(
            "Raw per-map metric to pivot before normalization: avg_score or total_score "
            "from the intermediate summary."
        ),
    )
    parser.add_argument(
        "--base",
        dest="bases",
        action="append",
        default=None,
        help="Optional base filter for the final pivot (can be repeated). Example: --base .routing_logs",
    )
    parser.add_argument(
        "--norm-by-max",
        action="store_true",
        help=(
            "Deprecated compatibility flag. Final pivot CSV always includes normalized score columns "
            "computed by dividing by (max_score/100)."
        ),
    )
    parser.add_argument(
        "--solver",
        default="max_score_solver.py",
        help="Path to max_score_solver.py used for normalized score columns (default: max_score_solver.py).",
    )
    parser.add_argument(
        "--map-dir",
        default="custom_map",
        help="Directory used to resolve map JSON names for normalized score columns (default: custom_map).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=50,
        help="Rounds budget passed to the solver for normalized score columns (default: 50).",
    )
    parser.add_argument(
        "--pos-format",
        choices=["xy", "rc"],
        default="xy",
        help="Position format passed to the solver for normalized score columns (default: xy).",
    )
    parser.add_argument(
        "--score-values",
        default="wood=1,sand=1,stone=1",
        help="Score values passed to the solver for normalized score columns (default: wood=1,sand=1,stone=1).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress while scanning and writing files.",
    )
    parser.add_argument(
        "--min-max-round",
        type=int,
        default=50,
        help=(
            "Ignore runs whose parsed max_round is below this threshold. "
            "Use 0 to include smoke/debug runs. Default: 50."
        ),
    )
    return parser


def _resolve_scan_spec(scan_spec: List[str], two_arg_mode: str) -> Tuple[Path, Optional[str], Optional[str]]:
    if not (1 <= len(scan_spec) <= 3):
        raise SystemExit(f"--scan expects 1 to 3 args per occurrence, got {len(scan_spec)}: {scan_spec}")

    base_dir_str = scan_spec[0]
    start_from: Optional[str] = None
    end_until: Optional[str] = None

    if len(scan_spec) == 2:
        if two_arg_mode == "start":
            start_from = scan_spec[1]
        else:
            end_until = scan_spec[1]
    elif len(scan_spec) == 3:
        start_from = scan_spec[1]
        end_until = scan_spec[2]

    return Path(base_dir_str).expanduser().resolve(), start_from, end_until


def _write_json(path_str: str, payload: Dict[str, Any], verbose: bool = False) -> Path:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(f"[ok] Wrote JSON: {path}")
    return path


def main() -> None:
    args = build_arg_parser().parse_args()

    summary: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    for scan_spec in args.scan:
        base_dir, start_from, end_until = _resolve_scan_spec(scan_spec, args.two_arg_mode)
        grouping = process_scan(
            base_dir,
            start_from=start_from,
            end_until=end_until,
            min_max_round=args.min_max_round,
            verbose=args.verbose,
        )
        merge_groupings(summary, grouping)

    aggregated_map_model = aggregate_by_map_model(summary)
    transposed = transpose_map_model(aggregated_map_model)

    _write_json(args.mid_json, transposed, verbose=args.verbose)
    if args.by_script_json:
        by_script = build_by_script_map(summary)
        _write_json(args.by_script_json, by_script, verbose=args.verbose)

    intermediate_rows = build_intermediate_rows(transposed, args.scores_per_group)
    mid_csv_path = Path(args.mid_csv)
    write_intermediate_csv(intermediate_rows, mid_csv_path, args.scores_per_group)
    if args.verbose:
        print(f"[ok] Wrote CSV: {mid_csv_path}")

    maps, pivoted_rows = pivot_rows(
        intermediate_rows,
        bases=args.bases,
        metric=args.metric,
        norm_by_max=args.norm_by_max,
        solver=args.solver,
        map_dir=args.map_dir,
        rounds=args.rounds,
        pos_format=args.pos_format,
        score_values=args.score_values,
        verbose=args.verbose,
    )
    final_path = Path(args.final_out)
    write_final_csv(final_path, maps, pivoted_rows)
    if args.verbose:
        print(f"[ok] Wrote final pivot CSV: {final_path}")

    split_outputs: List[Tuple[str, Path, Path, Path]] = []
    if args.split_map_size:
        split_outputs = write_map_size_outputs(
            args=args,
            transposed=transposed,
            intermediate_rows=intermediate_rows,
        )

    print(f"Intermediate JSON: {Path(args.mid_json)}")
    print(f"Intermediate CSV:  {mid_csv_path}")
    print(f"Final CSV:         {final_path}")
    for map_size, json_path, csv_path, split_final_path in split_outputs:
        print(f"{map_size} JSON:         {json_path}")
        print(f"{map_size} CSV:          {csv_path}")
        print(f"{map_size} final CSV:    {split_final_path}")


if __name__ == "__main__":
    main()
