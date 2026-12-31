"""OpenAI-compatible text requests, with optional per-token attribution."""

import os
from .usage import get, token_pieces


def text_options() -> dict:
    # Only opt in on endpoints supporting token-level data.
    return {"logprobs": True} if os.environ.get("MASBENCH_LOGPROBS") == "1" else {}


def text_only() -> bool:
    """Operator assertion for endpoints that report visible text tokens only."""
    return os.environ.get("MASBENCH_VISIBLE_ONLY") == "1"


def collect_stream(chunks):
    """Combine deltas. Usage chunks are snapshots, including final choices=[] chunks."""
    result = {"usage": None, "choices": [{"message": {"content": ""}}]}
    text, pieces = [], []
    choice_index = None
    for chunk in chunks:
        usage = get(chunk, "usage")
        # Streaming APIs sometimes end with an empty usage object.
        if any(
            get(usage, key) is not None
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "input_tokens",
                "output_tokens",
                "total_tokens",
            )
        ):
            result["usage"] = usage
        for k in ("model", "id"):
            if get(chunk, k) is not None:
                result[k] = get(chunk, k)
        choices = get(chunk, "choices")
        if not choices:
            continue
        if len(choices) != 1:
            raise ValueError("Expected one completion per request")
        index = get(choices[0], "index")
        if index is not None:
            if choice_index is not None and index != choice_index:
                raise ValueError("Expected one completion per request")
            choice_index = index
        change = get(choices[0], "delta")
        text.append(get(change, "content") or "")
        pieces.extend(token_pieces(chunk) or ())
    result["choices"][0]["message"]["content"] = "".join(text)
    if pieces:
        result["choices"][0]["logprobs"] = {"content": [{"bytes": list(b)} for b in pieces]}
    return result


def endpoint(provider="OPENAI"):
    """Standard env names with backward-compatible provider-specific aliases."""
    prefix = provider.upper().replace("-", "_")
    if prefix == "OPENAI":
        return (
            os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_OPENAI_API_KEY"),
            os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_OPENAI_BASE")
            or "https://api.openai.com/v1",
        )
    return os.environ.get(f"{prefix}_OPENAI_API_KEY"), os.environ.get(f"{prefix}_OPENAI_BASE")
