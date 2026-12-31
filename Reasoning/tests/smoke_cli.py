"""Local CLI integration with synthetic OpenAI responses. No credentials or internet."""

from __future__ import annotations

from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.conditions import CONDITIONS
from src.evaluation.results import summarize_files, result_paths, read_file

SEQ = itertools.count()


def scripted(request):
    first = request["messages"][0]["content"]
    speaker = re.search(r"You are (Alice|Bob)", first)[1]
    protocol = ": MESSAGE" in first
    header = f"{speaker}: MESSAGE\n" if protocol else f"{speaker}: "
    return header + ("<Q>Which year?</Q>" if speaker == "Alice" else "<A>test</A>")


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
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }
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
        flags = ["--instance", "1"]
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
            req == dict(temperature=0.25, top_p=0.9, max_tokens=2048, seed=71)
            for req in server.requests
        )
        assert counts == {"message": 2} and u["message_count"] == 1
        assert row["instance_id"] == "test-0001-62fab9b4c452"
        assert row["level"] == "complex" and row["metadata"]["evaluation_group"] == "Complex"
        assert row["metadata"]["source_level"] == "hard"
        assert row["settings"]["split"] == "test"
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
        result_path = next(result_paths([path]))
        for name in ["analyze_answer_tokens"] + (
            ["analyze_first_answer_protocol"] if spec.name == "protocol" else []
        ):
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "script" / (name + ".py")),
                    "--input",
                    str(result_path),
                    "--output",
                    str(path / (name + ".json")),
                ],
                cwd=ROOT,
                env=env,
                check=True,
                timeout=30,
                stdout=subprocess.DEVNULL,
            )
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
        from src.evaluation.compare import compare_files

        pairs = [("base", "protocol", "protocol")]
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
    if len(sys.argv) == 1 or "protocol" in sys.argv:
        split = "test"
        directory = output / "splits" / split
        cmd = [
            sys.executable,
            "-B",
            "run.py",
            "--config",
            "protocol",
            "--split",
            split,
            "--model",
            "mock",
            "--instance",
            "0",
            "--output",
            str(directory),
        ]
        server.requests = []
        subprocess.run(cmd, cwd=ROOT, env=env, check=True, timeout=90, stdout=subprocess.DEVNULL)
        target = next(result_paths([directory]))
        before = target.read_bytes()
        calls = next(SEQ)
        subprocess.run(
            cmd + ["--resume"], cwd=ROOT, env=env, check=True, timeout=90, stdout=subprocess.DEVNULL
        )
        assert calls + 1 == next(SEQ) and target.read_bytes() == before
        (record,) = read_file(target)
        assert record["metadata"]["item_id"] == "test-0000-374e6af7bd9a"
        assert record["level"] == "simple" and record["metadata"]["evaluation_group"] == "Simple"
        assert record["metadata"]["source_level"] == "hard"
        assert record["metadata"]["source_item_id"] == "train-0289-374e6af7bd9a"
        assert json.loads(before)["metrics_by_level"]["Simple"]["num_samples_completed"] == 1
        assert record["metadata"]["question_group"]
        assert server.requests and all(
            req == dict(temperature=0.0, top_p=1.0, max_tokens=4096, seed=None)
            for req in server.requests
        )
        assert record["settings"]["split"] == split
        print("PASS", split, "load + resume without a second call", flush=True)
        assert len(summarize_files([output / "splits"])) == 1
    print("PASS", tested, "conditions")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                run(server, Path(temp))
        finally:
            server.shutdown()
