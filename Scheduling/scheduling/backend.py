"""One OpenAI-compatible request adapter for all Scheduling model families."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .evaluation import Ledger
from .evaluation.generation import Generation
from .evaluation.client import collect_stream, text_only, text_options
from .evaluation.usage import get


@dataclass
class Reply:
    text: str
    fields: dict
    call: int


def valid_fields(fields, stage, operation):
    if not isinstance(fields, dict) or not fields:
        return False
    if stage == "message":
        required = {
            "DISCUSS": ("blocks",),
            "COLLECT": ("p",),
            "VOTE": ("v",),
            "free": ("votes", "proposals"),
        }[operation]
        return all(isinstance(fields.get(k), list) for k in required)
    if stage == "agreement":
        return type(fields.get("is_complete")) is bool
    if stage == "extract":
        return type(fields.get("found")) is bool
    if stage == "preprocess":
        key = "all_gaps" if operation.startswith("gaps:") else "valid_slots"
        return isinstance(fields.get(key), list)
    if stage == "memory":
        return all(isinstance(fields.get(k), list) for k in ("candidate_slots", "rejected_slots"))
    return True


class Backend:
    def __init__(self, client, model, *, thinking="auto", generation=None, stream=False, attempts=3):
        if attempts < 1:
            raise ValueError("At least one request attempt is required")
        self.client = client
        self.model = model
        self.thinking = thinking
        self.generation = generation or Generation.resolve(model)
        if thinking not in ("auto", "true", "false"):
            raise ValueError("Choose auto, true or false for --thinking")
        if thinking != "auto" and not (
            model.startswith(("qwen", "deepseek"))
            or thinking == "true"
            and model.startswith(("gpt-5", "gpt-6"))
        ):
            raise ValueError("This model has no matching thinking override. Use --thinking auto.")
        self.stream = stream
        self.attempts = attempts
        self.ledger = Ledger()

    def request(self, stage, actor, turn, prompt, *, structured=True, operation=None):
        options = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        options.update(self.generation.request(self.model))
        if stage == "message":
            options.update(text_options())
        if self.thinking != "auto" and self.model.startswith("qwen"):
            options["extra_body"] = {"enable_thinking": self.thinking == "true"}
        if self.thinking != "auto" and self.model.startswith("deepseek"):
            options["extra_body"] = {
                "thinking": {"type": "enabled" if self.thinking == "true" else "disabled"}
            }
        if self.thinking == "true" and self.model.startswith(("gpt-5", "gpt-6")):
            options["reasoning_effort"] = "high"
        if self.stream:
            options.update(stream=True, stream_options={"include_usage": True})
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.client.chat.completions.create(**options)
                if self.stream:
                    response = collect_stream(response)
            except Exception as exc:
                self.ledger.record(
                    stage,
                    actor=actor,
                    model=self.model,
                    turn=turn,
                    status="request_failed",
                    attempt=attempt,
                    operation=operation,
                )
                if attempt == self.attempts or get(exc, "status_code") in (400, 401, 403, 404):
                    raise
                continue
            choices = get(response, "choices") or []
            text = get(get(choices[0], "message"), "content") if len(choices) == 1 else None
            text = text or ""
            fields = {}
            valid = bool(text.strip())
            if structured:
                # Parse a copy. The broadcast preserves the exact generated JSON.
                body = text.strip()
                if stage != "message":
                    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)
                try:
                    fields = json.loads(body)
                    valid = valid_fields(fields, stage, operation)
                except ValueError:
                    valid = False
            call = self.ledger.record(
                stage,
                actor=actor,
                model=self.model,
                turn=turn,
                text=text,
                response=response,
                attempt=attempt,
                visible_only=text_only(),
                operation=operation,
                status="ok" if valid else "malformed",
            )
            if valid:
                return Reply(text, fields, call)
        # All malformed attempts still contribute to API use. No synthetic message is sent.
        return Reply("", {}, call)
