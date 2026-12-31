"""One scheduling episode, independently configurable by mechanism and model."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re

from .evaluation import atomic_json, condition, make_record, efficiency
from .evaluation.client import text_only, text_options
from .mechanisms import SharedMemory, agreement_prompt, dump, member_prompt, preprocess
from .scoring import Scenario, ratified


def run_meeting(
    scenario_dir,
    api,
    *,
    configuration="base",
    max_rounds=5,
    conversion=1,
    mode="serial",
    logs_root=None,
    provider="openai",
    run_id=0,
):
    if max_rounds < 1 or conversion < 0 or mode not in {"serial", "parallel"}:
        raise ValueError("Invalid round budget, dialogue window or initialization mode")
    if api.ledger.calls:
        raise ValueError("Create a new API adapter per episode")
    config = condition("scheduling", configuration)
    scenario = Scenario.load(scenario_dir)
    names = [s["member_name"] for s in scenario.schedules]
    phased = config.protocol == "phased"
    stateful = config.memory != "recent_dialogue"
    private = {}
    memory = SharedMemory()
    started = datetime.now(timezone.utc)
    root = Path(logs_root) if logs_root else Path(__file__).resolve().parents[1] / "logs/meeting"
    folder = root / (
        started.strftime("%Y%m%dT%H%M%S%fZ_") + re.sub(r"[^\w.-]", "_", api.model) + "_" + config.name
    )
    folder.mkdir(parents=True, exist_ok=False)
    if config.memory == "availability_and_state":
        dates = preprocess(api, scenario.schedules, mode)
        private = {name: "Verified free intervals by day: " + dump(dates[name]) for name in names}
    else:
        for schedule in scenario.schedules:
            busy = [[a["date"], a["duration"], a.get("description", "")] for a in schedule["activities"]]
            private[schedule["member_name"]] = "Busy intervals by day: " + dump(busy)

    previous, trace = [], []
    agreed, report = False, ""
    for turn in range(1, max_rounds + 1):
        current, decisions = [], []
        history = []
        if not stateful and conversion:
            history = [line for group in previous[-conversion:] for line in group]
        phase = memory.phase if phased else "free"
        for name in names:
            prompt = member_prompt(
                name, private[name], history + current, config, memory, turn, max_rounds
            )
            reply = api.request(
                "message", name, turn, prompt, structured=config.protocol != "free", operation=phase
            )
            if reply.text.strip():
                # Keep JSON whitespace intact. One generation, four recipients.
                api.ledger.deliver(reply.call, [n for n in names if n != name], payload=reply.text)
                current.append({"member": name, "message": reply.text})
                decisions.append(reply.fields)
        leader = api.request(
            "agreement", "Leader", turn, agreement_prompt(current, memory, phased), operation=phase
        ).fields
        conclusion = leader.get("conclusion")
        agreed = (
            leader.get("is_complete") is True
            and isinstance(conclusion, str)
            and bool(conclusion.strip())
            and len(current) == len(names)
            and (not phased or (phase == "VOTE" and ratified(conclusion, memory.candidates, decisions)))
        )
        instruction = leader.get("next_instruction")
        if stateful:
            memory.update(
                api, turn, current, instruction if isinstance(instruction, str) else "", phased
            )
        else:
            previous.append(current)
        trace.append(
            dict(
                round=turn,
                phase=phase,
                messages=current,
                leader=leader,
                agreed=agreed,
                state=memory.public(phased) if stateful else None,
            )
        )
        if agreed:
            report = conclusion
            break
    extraction = {}
    if agreed:
        extraction = api.request(
            "extract",
            "Evaluator",
            turn,
            "Extract one agreed Day N HH:MM-HH:MM window from this report. "
            'Return JSON {"found":true,"day":1,"start_time":"HH:MM","end_time":"HH:MM"}. '
            'If absent or ambiguous, return {"found":false}. Report: ' + report,
        ).fields
    evaluation = scenario.evaluate(agreed, report, extraction)
    usage = api.ledger.report()
    score = 100.0 if evaluation["status"] == "ok" else 0.0
    settings = dict(
        provider=provider,
        max_rounds=max_rounds,
        duration_minutes=20,
        recent_rounds=conversion if not stateful else None,
        thinking=api.thinking,
        preprocessing_mode=mode if config.memory == "availability_and_state" else None,
        generation=api.generation.describe(),
        request_attempts=api.attempts,
        stream=api.stream,
        visible_only=text_only(),
        logprobs=bool(text_options()),
    )
    row = make_record(
        config,
        instance="/".join(scenario.path.parts[-2:]),
        run=run_id,
        model=api.model,
        level=scenario.level,
        score=score,
        usage=usage,
        settings=settings,
        dataset="scheduling-5x5-10min-v1",
        instance_sha256=scenario.digest,
        window_count=len(scenario.solutions),
    )
    totals = usage["end_to_end"]
    meta = dict(
        task_type="meeting",
        model=api.model,
        schedule_dir=str(scenario.path),
        start_time=started.isoformat(),
        style=config.protocol,
        use_memory=stateful,
        configuration=config.name,
        duration_minutes=20,
        rounds_used=turn,
        max_rounds=max_rounds,
        completed=agreed,
        final_conclusion=report,
        members=names,
        evaluation=evaluation,
        benchmark=row,
        token_usage={
            "total": dict(
                prompt=totals["input"],
                completion=totals["output"],
                completion_reasoning=totals["reasoning"],
                completion_visible=totals["visible"],
                total=totals["total"],
            ),
            "by_phase": usage["by_stage"],
        },
        score=score,
        comm_tokens=usage["communication"],
        comm_tokens_fixed=usage["fixed_communication"],
        eff=efficiency(score, usage["communication"]),
        eff_fixed=efficiency(score, usage["fixed_communication"]),
    )
    (folder / "log.txt").write_text("".join(dump(x) + "\n" for x in trace), encoding="utf-8")
    atomic_json(folder / "meta.json", meta)
    return folder / "meta.json", meta
