"""Local CLI integration with synthetic OpenAI responses. No credentials or internet."""

from __future__ import annotations

from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scheduling.evaluation.conditions import CONDITIONS
from scheduling.evaluation.results import summarize_files, result_paths, read_file

SEQ = itertools.count()
SLOT = [3, "20:20", "20:40"]  # One feasible solution of the released 4/1 calendars.


def scripted(request):
    last = request["messages"][-1]["content"]
    for trigger, obj in (
        ("List all free gaps", {"all_gaps": ["20:20-20:40"]}),
        ("Keep gaps", {"valid_slots": ["20:20-20:40"]}),
        (
            "Update only",
            {"candidate_slots": [SLOT], "rejected_slots": [], "broad_time_blocks": [[3, "Evening"]]},
        ),
        ("You are the leader", {"is_complete": True, "conclusion": "Day 3 20:20-20:40"}),
        (
            "Extract one agreed",
            {"found": True, "day": 3, "start_time": "20:20", "end_time": "20:40"},
        ),
        ("Phase DISCUSS.", {"blocks": [[3, "Evening"]]}),
        ("Phase COLLECT.", {"p": [SLOT]}),
        ("Phase VOTE.", {"v": [1]}),
        ("Return a single JSON", {"votes": [[*SLOT, 1]], "proposals": [SLOT]}),
    ):
        if trigger in last:
            return json.dumps(obj)
    return "I agree to Day 3 20:20-20:40."


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(
            {k: payload.get(k) for k in ("temperature", "top_p", "max_tokens", "seed")}
        )
        text = scripted(payload)
        # A controlled fixture declares one API token per byte plus two hidden tokens.
        size = len(text.encode())
        choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        if payload.get("logprobs"):
            choice["logprobs"] = {
                "content": [
                    {"token": chr(b), "bytes": [b], "logprob": 0, "top_logprobs": []}
                    for b in text.encode()
                ]
            }
        response = {
            "id": f"fixture-{next(SEQ)}",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [choice],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": size + 2,
                "total_tokens": size + 13,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        }
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run(server, output):
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    env = dict(
        os.environ,
        OPENAI_API_KEY="fixture-only",
        OPENAI_BASE_URL=endpoint,
        NO_PROXY="127.0.0.1",
        no_proxy="127.0.0.1",
        MASBENCH_LOGPROBS="1",
        PYTHONDONTWRITEBYTECODE="1",
        SEND_MESSAGES="1",
    )
    tested = 0
    for spec in CONDITIONS:
        if len(sys.argv) > 1 and spec.name not in sys.argv[1:]:
            continue
        path = output / spec.name
        server.requests = []
        flags = ["--instance", "meeting/minutes_10/5days/4/1", "--parallel"]
        cmd = [
            sys.executable,
            "-B",
            "run.py",
            "--config",
            spec.name,
            "--model",
            "mock",
            "--output",
            str(path),
            "--temperature",
            "0.25",
            "--top-p",
            "0.9",
            "--max-tokens",
            "2048",
            "--model-seed",
            "71",
            *flags,
        ]
        completed = subprocess.run(cmd, cwd=ROOT, env=env, text=True, timeout=480, capture_output=True)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-2500:])
        (row,) = read_file(next(result_paths([path])))
        assert row["condition"] == spec.describe()
        u = row["usage"]
        counts = Counter(c["stage"] for c in u["calls"])
        assert u["end_to_end"]["reasoning"] == 2 * len(u["calls"])
        assert u["end_to_end"]["input"] == 11 * len(u["calls"])
        assert u["missing_messages"] == 0
        assert u["fixed_encoding"] == "cl100k_base"
        assert u["api_messages"] == u["message_count"] and u["fallback_messages"] == 0
        assert u["fixed_communication"] == sum(m["fixed_tokens"] for m in u["messages"])
        print(
            spec.task,
            spec.name,
            dict(counts),
            "Tok",
            u["communication"],
            "sent",
            u["message_count"],
            flush=True,
        )
        assert row["settings"]["generation"] == dict(
            temperature=0.25, top_p=0.9, max_tokens=2048, model_seed=71
        )
        assert len(server.requests) == len(u["calls"])
        assert all(
            req == dict(temperature=0.25, top_p=0.9, max_tokens=2048, seed=71) for req in server.requests
        )
        assert row["score"] == 100 and counts["extract"] == 1
        assert u["message_count"] == (15 if spec.protocol == "phased" else 5)
        assert counts["preprocess"] == (50 if spec.memory == "availability_and_state" else 0)
        assert u["communication"] == u["by_stage"]["message"]["visible"]
        summary, raw = path / "summary.csv", path / "raw.csv"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "summarize_results.py"),
                "--logs-root",
                str(path),
                "--output",
                str(summary),
                "--raw-output",
                str(raw),
                "--expected-runs",
                "1",
            ],
            cwd=ROOT,
            env=env,
            check=True,
            timeout=30,
            stdout=subprocess.DEVNULL,
        )
        import csv

        with raw.open(newline="", encoding="utf-8") as source:
            (record,) = csv.DictReader(source)
        assert float(record["tok"]) == u["communication"] and float(record["score"]) == row["score"]
        assert float(record["tok_fixed"]) == u["fixed_communication"]
        assert int(record["api_messages"]) == u["message_count"]
        assert int(record["fallback_messages"]) == 0
        tested += 1
    assert len(summarize_files([output], expected_runs=1)) == tested > 0
    result = subprocess.run(
        [sys.executable, "run.py", "summarize", str(output), "--expected-runs", "1"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    assert len(json.loads(result.stdout)) == tested
    if len(sys.argv) == 1:
        from scheduling.evaluation.compare import compare_files

        pairs = [
            ("base", "cross_round", "memory"),
            ("base", "memory", "memory"),
            ("cross_round", "memory", "memory"),
            ("memory", "memory_format", "protocol"),
            ("memory_format", "memory_protocol", "protocol"),
            ("memory", "memory_protocol", "protocol"),
        ]
        for baseline, variant, axis in pairs:
            change = compare_files(output / baseline, output / variant, expected_runs=1)
            assert change["mechanism"] == axis and change["paired_instances"] == 1
        first, second, axis = pairs[0]
        check = subprocess.run(
            [
                sys.executable,
                "run.py",
                "compare",
                str(output / first),
                str(output / second),
                "--expected-runs",
                "1",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
        )
        assert json.loads(check.stdout)["mechanism"] == axis
        print(
            "Verified all conditions, resolved request parameters and",
            len(pairs),
            "paired contrasts",
            flush=True,
        )
    print("PASS", tested, "conditions")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                run(server, Path(temp))
        finally:
            server.shutdown()
