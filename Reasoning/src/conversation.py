"""Alternating dialogue. The same public text drives delivery, scoring and accounting."""

from __future__ import annotations

import re
from typing import Sequence

from .evaluation import Ledger
from .evaluation.client import text_only
from .agents import BaseAgent

ANSWER_TAG_PATTERN = re.compile(r"<A>(.*?)</A>", re.DOTALL)
BOXED_PATTERN = re.compile(r"\\boxed\{(.+?)\}")
_INVALID = {"", "answer", "final answer", "the answer", "answer:", "..."}


def parse_answer(text: str, *, boxed=True) -> str | None:
    candidates = list(reversed(ANSWER_TAG_PATTERN.findall(text or "")))
    if boxed:
        candidates.extend(BOXED_PATTERN.findall(text or "")[:1])
    for value in candidates:
        cleaned = value.strip().removesuffix(".").strip()
        if cleaned.casefold() not in _INVALID and cleaned != "..":
            return cleaned
    return None


_TAG = re.compile(
    r"[ \t\r\n]*(?:[-*][ \t]*)?<(Q|R|A)>" r"(?:(?!</?(?:Q|R|A|MESSAGE|INTERNAL)>).)*</\1>", re.S
)
_HEADER = re.compile(r"^[ \t]*(Alice|Bob):[ \t]*MESSAGE\b", re.M | re.I)
_XML = re.compile(r"<MESSAGE>(.*?)</MESSAGE>", re.S | re.I)
_PRIVATE = re.compile(r"<\s*/?\s*INTERNAL\b", re.I)
_PRIVATE_TAG = re.compile(r"<(/?)INTERNAL>", re.I)
_FRAME = re.compile(r"<\s*/?\s*MESSAGE\b", re.I)


def _private_ranges(text: str):
    """Find paired private markers before considering any public message."""
    ranges = []
    start = None
    for marker in _PRIVATE.finditer(text):
        tag = _PRIVATE_TAG.match(text, marker.start())
        if tag is None or bool(tag[1]) != (start is not None):
            return None  # Malformed, nested, or unmatched closing marker.
        if start is None:
            start = marker.start()
        else:
            ranges.append((start, tag.end()))
            start = None
    return ranges if start is None else None


def _public_span(text: str, speaker: str):
    """Only contiguous, tagged fields of one public block are eligible."""
    private = _private_ranges(text)
    if private is None:
        return None
    headers = list(_HEADER.finditer(text))
    xml = list(_XML.finditer(text))
    if len(headers) + len(xml) != 1 or len(_FRAME.findall(text)) != 2 * len(xml):
        return None
    if xml:
        start, limit = xml[0].span(1)
        pos = start
    else:
        head = headers[0]
        if head[1].casefold() != speaker.casefold():
            return None
        start, pos, limit = head.start(), head.end(), len(text)
    end = None
    while field := _TAG.match(text, pos, limit):
        end = pos = field.end()
    if end is None:
        return None
    # A private suffix is never passed on. A broken field invalidates the frame.
    tail = text[end:limit]
    if (xml and tail.strip()) or re.search(r"</?(?:Q|R|A|MESSAGE)>", tail):
        return None
    if not tail.strip():
        end = limit
    # Check the original coordinates. Deleting a private span would join unrelated
    # fields and change the source offsets used by the API token ledger.
    if any(start < right and left < end for left, right in private):
        return None
    return start, end


def extract_message_block(full_text: str, speaker_name: str) -> str:
    span = _public_span(full_text, speaker_name)
    return full_text[slice(*span)] if span else ""


def public_parts(text: str, speaker: str, protocol: bool):
    """Return public evidence, terminal answer and source offsets for attribution."""
    region = _public_span(text, speaker) if protocol else (0, len(text))
    if region is None:
        return "", None, []
    offset, end = region
    visible = text[offset:end]
    answer = parse_answer(visible, boxed=not protocol)
    spans = []
    parts = r"(?:^[ \t]*[-*][ \t]*)?<A>.*?</A>"
    if not protocol:
        parts += r"|\\boxed\{.+?\}"
    last = 0
    for match in re.finditer(parts, visible, re.S | re.M):
        if visible[last : match.start()].strip():
            spans.append((offset + last, offset + match.start()))
        last = match.end()
    if visible[last:].strip():
        spans.append((offset + last, end))
    body = "".join(text[a:b] for a, b in spans)
    if re.fullmatch(rf"\s*(?:{re.escape(speaker)}:\s*)?(?:MESSAGE)?\s*", body, re.I):
        return "", answer, []
    return body, answer, spans


def _run(agents: Sequence[BaseAgent], max_rounds, protocol, ledger):
    if len(agents) != 2 or max_rounds < 1:
        raise ValueError("Reasoning requires two agents and a positive turn limit")
    transcript = []
    for index in range(max_rounds):
        speaker, listener = agents[index % 2], agents[1 - index % 2]
        full = speaker.step()
        transcript.append(full)
        body, answer, spans = public_parts(full, speaker.name, protocol)
        if ledger is not None:
            call = ledger.record(
                "message",
                model=getattr(speaker, "model_name", "unknown"),
                actor=speaker.name,
                turn=index + 1,
                text=full,
                response=getattr(speaker, "last_response", None),
                visible_only=text_only(),
            )
        if body:
            # Sender labels inserted by the system cost no generated tokens.
            listener.add_memory(
                body if body.lstrip().startswith(speaker.name + ":") else f"{speaker.name}: {body}"
            )
            if ledger is not None:
                ledger.deliver(call, [listener.name], spans=spans, sent_body=body)
        if answer:
            return transcript, answer
    return transcript, None


def run_conversation(agents, max_rounds=10, *, ledger: Ledger | None = None):
    return _run(agents, max_rounds, False, ledger)


def run_conversation_protocol(agents, max_rounds=10, *, ledger: Ledger | None = None):
    return _run(agents, max_rounds, True, ledger)
