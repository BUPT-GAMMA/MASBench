"""The original four command names select endpoint defaults only."""

from __future__ import annotations
import argparse
from pathlib import Path

from .evaluation import configurations
from .evaluation.client import endpoint
from .evaluation.generation import Generation, add_generation_arguments
from .backend import Backend
from .framework import run_meeting

DEFAULTS = {
    "qwen": ("qwen", "qwen-plus-2025-09-11"),
    "deepseek": ("qwen", "deepseek-v3.2-exp"),
    "gemini": ("api_yi", "gemini-2.5-flash-lite-thinking"),
    "gpt": ("sunapi", "gpt-5-nano"),
}


def main(family="qwen"):
    provider, model = DEFAULTS[family]
    parser = argparse.ArgumentParser(description="Five-member scheduling with a shared API ledger")
    parser.add_argument("--provider", default=provider)
    parser.add_argument("--model", default=model)
    parser.add_argument("--task-type", choices=["meeting"], default="meeting")
    parser.add_argument("--scenario-dir", default="meeting/minutes_10/5days/4/1")
    parser.add_argument("--t", type=int, choices=[20], default=20)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--conversion", type=int, default=1, help="Previous Base rounds retained")
    parser.add_argument("--config", choices=[c.name for c in configurations("scheduling")])
    parser.add_argument("--memory", choices=["true", "false"])
    parser.add_argument("--protocol", choices=["true", "false"])
    parser.add_argument("--mode", choices=["serial", "parallel"], default="serial")
    parser.add_argument("--thinking", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--stream", choices=["auto", "true", "false"], default="auto")
    add_generation_arguments(parser)
    parser.add_argument("--logs-root")
    parser.add_argument("--run-id", default="0")
    args = parser.parse_args()
    if args.config and (args.memory or args.protocol):
        parser.error("Choose --config or the two original flags")
    if args.config:
        config = args.config
    elif args.memory == "false":
        if args.protocol == "true":
            parser.error("Phased negotiation requires memory")
        config = "base"
    else:
        config = "memory" if args.protocol == "false" else "memory_protocol"
    try:
        generation = Generation.from_args(args.model, args)
    except ValueError as exc:
        parser.error(str(exc))
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    prefix = args.provider.upper().replace("-", "_")
    prefix = {"APIYI": "API_YI", "SUN_API": "SUNAPI", "DASHSCOPE": "QWEN", "ALIYUN": "QWEN"}.get(
        prefix, prefix
    )
    key, base = endpoint(prefix)
    if not key or not base:
        parser.error(f"Missing API key or base URL for {prefix}. See README.md.")
    streaming = args.stream == "true" or (
        args.stream == "auto" and args.model.startswith("qwen") and args.thinking != "false"
    )
    with OpenAI(api_key=key, base_url=base, timeout=600, max_retries=0) as client:
        api = Backend(
            client, args.model, thinking=args.thinking, generation=generation, stream=streaming
        )
        path, result = run_meeting(
            args.scenario_dir,
            api,
            configuration=config,
            mode=args.mode,
            max_rounds=args.max_rounds,
            conversion=args.conversion,
            logs_root=args.logs_root,
            provider=prefix,
            run_id=args.run_id,
        )
    print(path)
    print({k: result[k] for k in ("score", "comm_tokens", "eff")})


if __name__ == "__main__":
    main()
