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
from framework.evaluation.conditions import CONDITIONS
from framework.evaluation.results import summarize_files, result_paths, read_file

SEQ = itertools.count()
# Both bodies have equal byte counts. Only one mentions a resource.
BODY = "word 请确认  " + "a  b " * 60 + "末尾 ✓"


RESOURCE_BODY = BODY.replace("word", "wood")


def scripted(request):
    last = request["messages"][-1]["content"]
    if last.endswith("SEND: yes|no"):
        return "SEND: yes"
    if last.endswith("TO: <one of the candidates>"):
        who = re.search(r"You are (Agent_\d+)", last)
        return "TO: Agent_1" if who and who[1] == "Agent_0" else "TO: Agent_0"
    body = RESOURCE_BODY if "You are Agent_0." in last else BODY
    if "LANE: <RESOURCE" in last:
        return "LANE: STATUS\nMSG: " + body
    if "Only the message text" in last or "MSG: <your message text>" in last:
        return body
    if "JSON" in last and "ACTION:" not in last:
        return '{"entries":[]}'
    return "ACTION: STAY"


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(
            {k: payload.get(k) for k in ("temperature", "top_p", "max_tokens", "seed")}
        )
        text = scripted(payload)
        if text == "ACTION: STAY":
            prompt = payload["messages"][-1]["content"]
            if "Message you received:\n" in prompt:
                incoming = prompt.split("Message you received:\n", 1)[1].split("\n\n", 1)[0]
                self.server.deliveries.extend(re.findall(r'From Agent_\d+: "(.*?)"\n?(?=From Agent_|\Z)', incoming, re.S))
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
        server.deliveries = []
        flags = ["--instance", "custom_map/15x15_v1.json", "--rounds", "7"]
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
        assert row["settings"]["explicit_interaction"] and not row["settings"]["auto_clamp"]
        assert row["metadata"]["contribution_entropy"] is None
        assert list(row["metadata"]["delivered_units"].values()) == [0] * 4
        assert counts["action"] == 28
        assert row["metadata"]["rounds_played"] == 7
        transport = row["metadata"]["transport"]
        byte_count = len(BODY.encode("utf-8"))
        assert transport["body_bytes"] == byte_count * u["message_count"]
        assert transport["received_bytes"] == sum(len(x.encode("utf-8")) for x in server.deliveries)
        if spec.routing == "off":
            assert not u["message_count"] and not u["communication"]
        else:
            assert (
                u["message_count"] > 0
                and u["communication"] == byte_count * u["message_count"]
            )
            assert bool(counts["route_send"]) == bool(counts["route_to"]) == (spec.routing == "gate")
            sends = {m["call_id"]: m["turn"] for m in u["messages"]}
            receipts = row["metadata"]["receipts"]
            assert len(receipts) == len(sends)
            assert len(server.deliveries) == sum(t < 7 for t in sends.values()) > 0
            assert all(r["body_bytes"] == byte_count for r in receipts)
            if spec.protocol == "state_obs_msg":
                assert all(w.startswith("STATE:") and "\nOBS_" in w and w.split("\nMSG: ")[-1] in (BODY, RESOURCE_BODY)
                           for w in server.deliveries)
                assert transport["sent_bytes"] > transport["body_bytes"]
            else:
                assert all(w in (BODY, RESOURCE_BODY) for w in server.deliveries)
                assert transport["sent_bytes"] == transport["body_bytes"]
            print(spec.name, "next-round prompts verified", len(server.deliveries), transport, flush=True)
            assert counts["memory"] == sum(RESOURCE_BODY in w for w in server.deliveries) == 6
            for receipt in receipts:
                turn = sends[receipt["call_id"]]
                assert receipt["received_round"] == (turn + 1 if turn < 7 else None), (turn, receipt)
            assert u["message_phase"]["visible"] == sum(
                c["counts"]["visible"]
                for c in u["calls"]
                if c["stage"] in {"message", "route_send", "route_to"}
            )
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
        with summary.open(newline="", encoding="utf-8") as source:
            overall = next(csv.DictReader(source))
        for key, amount in transport.items():
            assert int(record[key]) == float(overall[key]) == amount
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
        from framework.evaluation.compare import compare_files

        pairs = [
            ("base", "memory", "memory"),
            ("memory", "memory_random", "routing"),
            ("memory", "memory_gate", "routing"),
            ("memory_random", "memory_gate", "routing"),
            ("memory_random_protocol", "memory_gate_protocol", "routing"),
            ("memory_random", "memory_random_protocol", "protocol"),
            ("memory_gate", "memory_gate_protocol", "protocol"),
        ]
        for baseline, variant, axis in pairs:
            change = compare_files(output / baseline, output / variant, expected_runs=1)
            assert change["mechanism"] == axis and change["paired_instances"] == 1
            if axis == "protocol":
                assert change["delta"]["sent_bytes"] > 0 and change["delta"]["body_bytes"] == 0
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
