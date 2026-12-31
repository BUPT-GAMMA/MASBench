"""Game adapter for MASBench's shared event ledger and score scale."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

from . import evaluation

atomic_json = evaluation.atomic_json
condition = evaluation.condition
make_record = evaluation.make_record
text_only = evaluation.client.text_only
text_options = evaluation.client.text_options
transport_totals = evaluation.results.transport_totals
from . import compute_max_score


def map_info(document: dict, rounds: int) -> dict:
    """The planner only sees the original map. Never expose its output to actors."""
    digest = sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    reference = compute_max_score(deepcopy(document), rounds=rounds)["max_score"]
    return {"instance_sha256": digest, "reference_score": reference}


def normalize_score(raw: int, reference: int) -> float | None:
    if raw < 0 or reference < 0:
        raise ValueError("Scores cannot be negative")
    return min(100.0, 100.0 * raw / reference) if reference else None


def delivery_summary(contributions, num_agents):
    """Per-agent units delivered. Entropy is conditional on at least one deposit."""
    if len(contributions) != num_agents or num_agents < 2:
        raise ValueError("Every Game participant must have one contribution record")
    delivered = {}
    for actor, units in contributions.items():
        if any(type(v) is not int or v < 0 for v in units.values()):
            raise ValueError("Expected nonnegative integer deposits")
        delivered[actor] = sum(units.values())
    total = sum(delivered.values())
    entropy = None
    if total:
        positive = [n / total for n in delivered.values() if n]
        value = -math.fsum(p * math.log2(p) for p in positive) / math.log2(num_agents)
        entropy = min(1.0, max(0.0, value))
    return dict(delivered_units=delivered, contribution_entropy=entropy)


def settings(meta):
    def requests_token_bytes(provider):
        return (provider or "OPENAI").upper() != "GEMINI" and bool(text_options())

    providers = meta["provider"]
    logprobs = ([requests_token_bytes(p) for p in providers]
                if isinstance(providers, list) else requests_token_bytes(providers))
    effective = deepcopy(meta["mechanism_effective_config"])
    effective.get("routing", {}).pop("seed", None)
    return dict(
        rounds=meta["max_round"],
        effective=effective,
        provider=meta["provider"],
        messages=meta["messages_enabled"],
        visible_only=text_only(),
        logprobs=logprobs,
        generation=meta["generation"],
        explicit_interaction=meta["explicit_interaction"],
        auto_clamp=meta["auto_clamp"],
    )


def write_result(directory, stamp, meta, raw_score, usage, messages, rounds, *, contributions=None):
    """Never emit an apparently scored benchmark record for an undefined reference."""
    reference = meta.get("reference_score")
    if not reference or raw_score is None:
        path = Path(directory) / f"unscored_{stamp}.json"
        atomic_json(
            path,
            {
                "status": "unscored",
                "reference_score": reference,
                "raw_score": raw_score,
                "map": meta.get("map"),
                "usage": usage,
            },
        )
        return path
    config = condition("game", meta["mechanism_preset"])
    if meta["messages_enabled"] != (config.routing != "off"):
        raise ValueError("Channel availability disagrees with the registered routing policy")
    level = {(15, 15): "simple", (18, 18): "complex"}.get((meta["width"], meta["height"]), "custom")
    receipts = []
    sends = {event["call_id"]: event for event in usage["messages"]}
    for msg in messages:
        body = msg.get("message_parts", {}).get("llm_generated_text", msg.get("message"))
        if not body:
            continue
        if "source_call_id" not in msg:
            raise ValueError("Unattributed model message in Game log")
        event = sends.get(msg["source_call_id"])
        if (
            event is None
            or event["actor"] != msg["agent_name"]
            or event["recipients"] != msg["recipients"]
            or event["turn"] != msg["round"] + 1
        ):
            raise ValueError("Game sender, recipient or send time disagrees with ledger")
        if msg.get("received_round") not in (None, event["turn"] + 1):
            raise ValueError("A Game message can only arrive on the next turn")
        wire = msg["message"]
        prefix = msg.get("message_parts", {}).get("deterministic_text", "")
        if wire != prefix + body or bool(prefix) != (config.protocol == "state_obs_msg"):
            raise ValueError("Game message parts do not reconstruct the transmitted text")
        receipts.append({
            "call_id": msg["source_call_id"],
            "received_round": msg.get("received_round"),
            "body_bytes": len(body.encode("utf-8")),
            "sent_bytes": len(wire.encode("utf-8")),
        })
    if sorted(m["call_id"] for m in receipts) != sorted(m["call_id"] for m in usage["messages"]):
        raise ValueError("Game send log and API ledger disagree")
    diagnostics = {} if contributions is None else delivery_summary(contributions, meta["num_agents"])
    record = make_record(
        config,
        instance=meta.get("map") or meta["instance_sha256"],
        run=meta["seed"],
        model=meta["model"],
        level=level,
        score=normalize_score(raw_score, reference),
        dataset="game-maps-v1",
        settings=settings(meta),
        usage=usage,
        receipts=receipts,
        transport=transport_totals(receipts),
        instance_sha256=meta["instance_sha256"],
        raw_score=raw_score,
        reference_score=reference,
        rounds_played=rounds,
        view_size=meta["view_size"],
        num_agents=meta["num_agents"],
        communication_size=meta["communication_size"],
        carrying_capacity=meta["carrying_capacity"],
        **diagnostics,
    )
    path = Path(directory) / f"benchmark_{stamp}.json"
    atomic_json(path, record)
    return path
