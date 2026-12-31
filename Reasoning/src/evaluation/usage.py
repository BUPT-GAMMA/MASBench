"""One ledger per run. Count calls at the API boundary and messages at delivery.

Usage events never contain prompts, hidden reasoning or API credentials.
Only use provider counts attributable to the sent text. Otherwise tokenize the
sent body with the shared encoding. Never substitute a local count for API usage.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from functools import lru_cache
from threading import RLock
from typing import Iterable

MESSAGE_STAGES = frozenset({"message", "route_send", "route_to", "route"})
STAGES = MESSAGE_STAGES | {"action", "preprocess", "memory", "agreement", "extract"}
LEGACY_VERSION = "api-usage-v1"
VERSION = "api-first-cl100k-v1"
ENCODING = "cl100k_base"
API_METHODS = frozenset({"full_visible_output", "api_token_spans"})
FALLBACK_REASONS = frozenset(
    {
        "no_visible_count",
        "no_token_boundaries",
        "inconsistent_token_count",
        "multiple_candidates",
        "inconsistent_usage",
        "unmatched_token_bytes",
        "boundary_inside_token",
        "rewritten_or_ambiguous",
    }
)


@lru_cache(maxsize=1)
def fixed_encoder():
    """Use one vocabulary for the fallback and for the all-message control."""
    try:
        import tiktoken

        return tiktoken.get_encoding(ENCODING)
    except Exception as exc:
        raise RuntimeError(
            "Cannot load cl100k_base. Install the dependencies in requirements.txt, "
            "then run once with internet access or point TIKTOKEN_CACHE_DIR at a populated cache."
        ) from exc


def fixed_length(body: str) -> int:
    """Encode the actual body once. Even special-token strings are ordinary text."""
    return len(fixed_encoder().encode_ordinary(body))


def get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def plain(obj):
    """Convert the provider's usage object (only) to JSON values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if hasattr(obj, "model_dump"):
        return plain(obj.model_dump(exclude_none=True))
    if is_dataclass(obj):
        return plain(asdict(obj))
    if hasattr(type(obj), "to_dict"):
        # The legacy Gemini SDK uses a proto-plus class method.
        try:
            return plain(obj.to_dict())
        except TypeError:
            return plain(type(obj).to_dict(obj))
    if isinstance(obj, (list, tuple)):
        return [plain(x) for x in obj]
    if hasattr(obj, "items"):
        return {str(k): plain(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: plain(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return None


def _number(source, *keys):
    for key in keys:
        n = get(source, key)
        if n is not None:
            return n if type(n) is int and n >= 0 else None
    return None


def complete_sum(values: Iterable[int | None]) -> int | None:
    total = 0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def api_counts(usage, *, provider="openai", visible_only=False, legacy=False):
    """Normalize API counts. output includes reasoning, visible excludes it.

    Only set visible_only for an endpoint known to report text output alone.
    Native Gemini reports candidates and thoughts separately. For OpenAI
    completions, reasoning is already included. Never charge cached input twice.
    """
    if provider == "gemini":
        inp = _number(usage, "prompt_token_count", "promptTokenCount")
        visible = _number(usage, "candidates_token_count", "candidatesTokenCount")
        reasoning = _number(usage, "thoughts_token_count", "thoughtsTokenCount")
        total = _number(usage, "total_token_count", "totalTokenCount")
        output = complete_sum((visible, reasoning)) if reasoning is not None else None
        if output is None and total is not None and inp is not None and total >= inp:
            # The text-only adapters never send tool calls.
            if not _number(usage, "tool_use_prompt_token_count", "toolUsePromptTokenCount"):
                output = total - inp
        if output is None and visible_only:
            output = visible
    elif provider == "openai":
        inp = _number(usage, "prompt_tokens", "input_tokens")
        output = _number(usage, "completion_tokens", "output_tokens")
        total = _number(usage, "total_tokens")
        completion = get(usage, "completion_tokens_details")
        output_details = get(usage, "output_tokens_details")
        details = (completion or output_details,) if legacy else (completion, output_details)
        reasoning = next(
            (n for d in (*details, usage) if (n := _number(d, "reasoning_tokens")) is not None),
            None,
        )
        visible = None
        if output is not None:
            if reasoning is not None and reasoning <= output:
                visible = output - reasoning
            elif reasoning is None and (visible_only or output == 0):
                visible = output
        if any(
            _number(d, "rejected_prediction_tokens") or _number(d, "audio_tokens") for d in details
        ):
            visible = None
    else:
        raise ValueError(f"Unknown usage convention: {provider}")
    if total is None:
        total = complete_sum((inp, output))
    if visible is not None and output is not None and visible > output:
        visible = None
    return dict(input=inp, output=output, reasoning=reasoning, visible=visible, total=total)


def token_pieces(response) -> list[bytes] | None:
    """Read exact provider token bytes without running a local tokenizer."""
    choices = get(response, "choices")
    if choices and len(choices) == 1:
        tokens = get(get(choices[0], "logprobs"), "content")
        if tokens:
            raw = [get(x, "bytes") for x in tokens]
            if all(
                isinstance(b, (tuple, list))
                and b
                and all(type(n) is int and 0 <= n < 256 for n in b)
                for b in raw
            ):
                return [bytes(b) for b in raw]
    candidates = get(response, "candidates")
    if candidates and len(candidates) == 1:
        tokens = get(get(candidates[0], "logprobs_result"), "chosen_candidates")
        if tokens and all(isinstance(get(t, "token"), str) and get(t, "token") for t in tokens):
            return [get(t, "token").encode("utf-8") for t in tokens]
    return None


def _source_problem(response, provider, raw, counts):
    """Whole-request totals cannot be charged to one of several completions."""
    candidates = get(response, "candidates" if provider == "gemini" else "choices")
    if candidates is not None and len(candidates) != 1:
        return "multiple_candidates"
    inp, out, total = (counts[key] for key in ("input", "output", "total"))
    if total is not None and any(
        n is not None and n > total for n in (inp, out, counts["visible"], counts["reasoning"])
    ):
        return "inconsistent_usage"
    if None not in (inp, out, total) and total != inp + out:
        return "inconsistent_usage"
    reasoning = counts["reasoning"]
    if out is not None and reasoning is not None and reasoning > out:
        return "inconsistent_usage"
    aliases = (
        (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"))
        if provider == "openai"
        else (
            ("prompt_token_count", "promptTokenCount"),
            ("candidates_token_count", "candidatesTokenCount"),
            ("thoughts_token_count", "thoughtsTokenCount"),
            ("total_token_count", "totalTokenCount"),
        )
    )
    for first, second in aliases:
        left, right = get(raw, first), get(raw, second)
        if left is not None and right is not None and left != right:
            return "inconsistent_usage"
    if provider == "openai":
        for details in (
            get(raw, "completion_tokens_details"),
            get(raw, "output_tokens_details"),
            raw,
        ):
            value = get(details, "reasoning_tokens")
            if value is not None and (type(value) is not int or value != reasoning):
                return "inconsistent_usage"
    return None


def _attribution(text, spans, counts, pieces):
    """Return an exact provider count or a reason to use the fixed tokenizer."""
    visible = counts["visible"]
    if pieces:
        if not all(isinstance(piece, bytes) and piece for piece in pieces):
            return None, "unmatched_token_bytes"
        if b"".join(pieces) != text.encode("utf-8"):
            return None, "unmatched_token_bytes"
        if (visible is not None and len(pieces) != visible) or (
            counts["output"] is not None and len(pieces) > counts["output"]
        ):
            return None, "inconsistent_token_count"
    whole = sum(b - a for a, b in spans) == len(text)
    if whole and visible is not None and visible > 0:
        return visible, "full_visible_output"
    if not pieces:
        return None, "no_visible_count" if whole else "no_token_boundaries"
    boundaries = {0: 0}
    offset = 0
    for index, piece in enumerate(pieces, 1):
        offset += len(piece)
        boundaries[offset] = index
    n = 0
    for a, b in spans:
        left, right = len(text[:a].encode()), len(text[:b].encode())
        if left not in boundaries or right not in boundaries:
            return None, "boundary_inside_token"
        n += boundaries[right] - boundaries[left]
    return n, "api_token_spans"


def _sent_body(text, payload, spans):
    """Match an explicit body or assemble exactly the forwarded character ranges."""
    if payload is not None:
        start = text.find(payload)
        if start < 0 or text.rfind(payload) != start:
            return payload, None
        return payload, [(start, start + len(payload))]
    last = 0
    parts = []
    for a, b in spans:
        if type(a) is not int or type(b) is not int or not last <= a < b <= len(text):
            raise ValueError("Message spans must be disjoint and in the model output")
        parts.append(text[a:b])
        last = b
    return "".join(parts), spans


class Ledger:
    """Thread-safe per-instance usage journal. Only accepted sends create deliveries."""

    def __init__(self):
        # Resolve the pinned vocabulary before any model call in this run.
        fixed_encoder()
        self.calls = []
        self.messages = []
        self._outputs = {}
        self._sent = {}
        self._lock = RLock()

    def record(
        self,
        stage: str,
        *,
        model: str,
        actor: str,
        turn: int,
        text: str = "",
        response=None,
        usage=None,
        pieces=None,
        provider="openai",
        visible_only=False,
        status="ok",
        attempt=1,
        operation=None,
    ) -> int:
        if (
            type(turn) is not int
            or turn < 0
            or not actor
            or type(attempt) is not int
            or attempt < 1
        ):
            raise ValueError("A call needs an actor, a nonnegative turn and a positive attempt")
        if stage not in STAGES:
            raise ValueError(f"Unknown call stage: {stage}")
        if usage is None:
            usage = get(response, "usage_metadata" if provider == "gemini" else "usage")
        raw = plain(usage)
        counts = api_counts(raw, provider=provider, visible_only=visible_only)
        if pieces is None:
            pieces = token_pieces(response)
        aligned_tokens = None
        if (
            pieces
            and all(isinstance(piece, bytes) and piece for piece in pieces)
            and b"".join(pieces) == text.encode()
        ):
            if counts["output"] is None or len(pieces) <= counts["output"]:
                aligned_tokens = len(pieces)
                if counts["visible"] is None:
                    counts["visible"] = aligned_tokens
        with self._lock:
            call_id = len(self.calls)
            self.calls.append(
                dict(
                    call_id=call_id,
                    stage=stage,
                    actor=actor,
                    turn=turn,
                    model=get(response, "model") or model,
                    provider=provider,
                    response_id=get(response, "id") or get(response, "response_id"),
                    attempt=attempt,
                    status=status,
                    operation=operation,
                    raw_usage=raw,
                    output_chars=len(text),
                    visible_only=bool(visible_only),
                    aligned_tokens=aligned_tokens,
                    counts=counts,
                )
            )
            if stage == "message" and status == "ok":
                problem = _source_problem(response, provider, raw, counts)
                self._outputs[call_id] = (text, pieces, problem)
            return call_id

    def deliver(
        self,
        call_id: int,
        recipients: Iterable[str],
        *,
        payload: str | None = None,
        spans: list[tuple[int, int]] | None = None,
        sent_body: str | None = None,
    ):
        """Bind one logical send to the call that produced it, regardless of fan-out.

        Pass exact character spans for a mixed response, or the actual sent body.
        Use provider tokens first, then cl100k_base for this send only. An
        unsent or empty output costs zero. The raw API totals never change.
        """
        if isinstance(recipients, str):
            raise ValueError("Recipients must be a sequence of agent IDs")
        targets = sorted(set(recipients))
        if not targets:
            return None
        if (payload is None) == (spans is None):
            raise ValueError("Supply exactly one of payload or spans")
        with self._lock:
            if call_id not in self._outputs:
                raise ValueError("Only successful public-message calls can be delivered")
            text, pieces, problem = self._outputs[call_id]
            call = self.calls[call_id]
            if call["actor"] in targets or any(not x for x in targets):
                raise ValueError("Invalid recipient")
            body, spans = _sent_body(text, payload, spans)
            # A task adapter may supply the actual body alongside source offsets.
            # In a mismatch the transmitted text is authoritative, never the wrapper.
            if sent_body is not None and sent_body != body:
                body, spans = sent_body, None
            if not body.strip():
                return None
            if spans is None:
                cost, method = None, "rewritten_or_ambiguous"
            elif problem:
                cost, method = None, problem
            else:
                cost, method = _attribution(text, spans, call["counts"], pieces)
            fixed = fixed_length(body)
            reason = None
            if cost is None:
                reason, method, cost = method, ENCODING, fixed
            item = dict(
                message_id=call_id,
                call_id=call_id,
                actor=call["actor"],
                turn=call["turn"],
                recipients=targets,
                tokens=cost,
                method=method,
                fallback_reason=reason,
                fixed_tokens=fixed,
                spans=[list(p) for p in spans] if spans is not None else None,
            )
            if call_id in self._sent:
                previous, previous_body = self._sent[call_id]
                if item != previous or body != previous_body:
                    raise ValueError("Conflicting deliveries for one model output")
                return previous
            self.messages.append(item)
            self._sent[call_id] = (item, body)
            return item

    def for_turn(self, actor: str, turn: int, stages=None) -> dict:
        """Small diagnostic view. IDs always refer to the original run journal."""
        with self._lock:
            calls = [
                c
                for c in self.calls
                if c["actor"] == actor
                and c["turn"] == turn
                and (stages is None or c["stage"] in stages)
            ]
            ids = [c["call_id"] for c in calls]
            return {
                "call_ids": ids,
                "counts": {
                    k: complete_sum(c["counts"][k] for c in calls)
                    for k in ("input", "output", "visible", "reasoning", "total")
                },
            }

    def report(self) -> dict:
        with self._lock:
            return usage_report(list(self.calls), list(self.messages))


def usage_report(calls, messages, *, version=VERSION):
    """Rebuild totals from atomic events, also used when validating checkpoints."""
    stages = sorted({c["stage"] for c in calls})

    def counts(group):
        return {
            k: complete_sum(c["counts"][k] for c in group)
            for k in ("input", "output", "visible", "reasoning", "total")
        }

    report = dict(
        version=version,
        calls=calls,
        messages=messages,
        by_stage={s: counts([c for c in calls if c["stage"] == s]) for s in stages},
        end_to_end=counts(calls),
        message_phase=counts([c for c in calls if c["stage"] in MESSAGE_STAGES]),
        communication=complete_sum(m["tokens"] for m in messages),
        message_count=len(messages),
        missing_messages=sum(m["tokens"] is None for m in messages),
    )
    if version == VERSION:
        report.update(
            fixed_encoding=ENCODING,
            fixed_communication=sum(m["fixed_tokens"] for m in messages),
            api_messages=sum(m["method"] in API_METHODS for m in messages),
            fallback_messages=sum(m["method"] == ENCODING for m in messages),
        )
    elif version != LEGACY_VERSION:
        raise ValueError("Unknown accounting version")
    return report
