"""One generation policy for every actor and operation in a run.

None in the serialized settings means the request omits that parameter.
The values describe the request. A service may apply additional defaults.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math


def _gpt_completion(model: str) -> bool:
    return model.lower().rsplit("/", 1)[-1].startswith(("gpt-5", "gpt-6"))


def _option(value, cast, *, auto=None):
    if value == "auto":
        return auto
    if value is None or value == "provider":
        return None
    if isinstance(value, bool) or (cast is int and isinstance(value, float)):
        raise ValueError(f"Unexpected generation parameter {value!r}")
    try:
        return cast(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid generation parameter {value!r}") from exc


@dataclass(frozen=True)
class Generation:
    temperature: float | None
    top_p: float | None
    max_tokens: int | None
    model_seed: int | None = None

    def __post_init__(self):
        if self.temperature is not None and not (
            math.isfinite(self.temperature) and self.temperature >= 0
        ):
            raise ValueError("Use a finite nonnegative --temperature or provider")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("Use 0 < --top-p <= 1 or provider")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens <= 0):
            raise ValueError("Use a positive --max-tokens limit or provider")
        if self.model_seed is not None and type(self.model_seed) is not int:
            raise ValueError("--model-seed requires an integer")

    @classmethod
    def resolve(cls, model, *, temperature="auto", top_p="auto", max_tokens=4096, model_seed=None):
        omit = _gpt_completion(model)
        return cls(
            _option(temperature, float, auto=None if omit else 0.0),
            _option(top_p, float, auto=None if omit else 1.0),
            _option(max_tokens, int, auto=4096),
            _option(model_seed, int),
        )

    @classmethod
    def from_args(cls, model, args):
        return cls.resolve(
            model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            model_seed=args.model_seed,
        )

    def describe(self):
        return asdict(self)

    def request(self, model, *, native_gemini=False):
        cap = (
            "max_output_tokens"
            if native_gemini
            else ("max_completion_tokens" if _gpt_completion(model) else "max_tokens")
        )
        params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            cap: self.max_tokens,
            "seed": self.model_seed,
        }
        return {k: v for k, v in params.items() if v is not None}


def add_generation_arguments(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("Generation settings, shared by all calls")
    group.add_argument(
        "--temperature", default="auto", help="auto = 0, or omit for GPT-5/6. Use provider to omit."
    )
    group.add_argument(
        "--top-p", default="auto", help="auto = 1, or omit for GPT-5/6. Use provider to omit."
    )
    group.add_argument(
        "--max-tokens", default="4096", help="Per-call output cap (4096). Use provider to omit."
    )
    group.add_argument(
        "--model-seed", type=int, help="Optional request seed, independent of --seed and --run-id"
    )


def generation_arguments(model, args):
    # Pass raw flags through. Task-specific model aliases are resolved by the task adapter.
    Generation.from_args(model, args)
    flags = [
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--max-tokens",
        str(args.max_tokens),
    ]
    if args.model_seed is not None:
        flags.extend(["--model-seed", str(args.model_seed)])
    return flags
