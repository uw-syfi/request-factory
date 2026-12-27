"""End-to-end replay of `text-generation-session-tokens-v1`.

The format's promise is about what reaches the server: every prompt is the one the
file records, whatever the server answered before, and under `--output-length
limit` the model may end its answer. So the server here writes down what it was
asked and answers something the file does not contain.
"""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE = REPO_ROOT / "examples" / "session_tokens_v1_example.jsonl"
ANSWER = [901, 902, 903, 904]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        asked = self.server.asked  # type: ignore[attr-defined]
        asked.append(body)
        repeated = any(earlier["prompt"] == body["prompt"] for earlier in asked[:-1])
        ends = not body["ignore_eos"] and body["max_tokens"] > len(ANSWER)
        ids = ANSWER if ends else [7] * body["max_tokens"]
        events = [
            {"choices": [{"index": 0, "text": "", "token_ids": ids}]},
            {
                "choices": [
                    {"index": 0, "text": "", "finish_reason": "stop" if ends else "length"}
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": len(body["prompt"]),
                    "completion_tokens": len(ids),
                    "total_tokens": len(body["prompt"]) + len(ids),
                    "prompt_tokens_details": {
                        "cached_tokens": len(body["prompt"]) if repeated else 0
                    },
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": 1,
                        "rejected_prediction_tokens": 3,
                    },
                },
            },
        ]
        payload = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        payload += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture(scope="module", autouse=True)
def _built() -> None:
    subprocess.run(
        ["cargo", "build", "--bin", "session_runner"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )


def replay(tmp_path: Path, output_length: str) -> tuple[list[dict], list[dict], dict]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log, summary = tmp_path / "requests.jsonl", tmp_path / "summary.json"
    try:
        completed = subprocess.run(
            [
                str(REPO_ROOT / "target" / "debug" / "session_runner"),
                "--trace", str(TRACE),
                "--input-file-format", "text-generation-session-tokens-v1",
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "m",
                "--output-length", output_length,
                "--arrival-mode", "saturated",
                "--timeline", "false",
                "--log-path", str(log),
                "--summary-path", str(summary),
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert completed.returncode == 0, completed.stderr
    asked = [
        body for body in server.asked  # type: ignore[attr-defined]
        if body["rid"] != "req-frontend-preflight"
    ]
    records = [json.loads(line) for line in log.read_text().splitlines()]
    return asked, records, json.loads(summary.read_text())["replay"]


def recorded_prompts() -> dict[str, list[int]]:
    prompts: dict[str, list[int]] = {}
    previous: list[int] = []
    for line in TRACE.read_text().splitlines():
        row = json.loads(line)
        previous = previous[: row["prefix_len"]] + row["input_ids"]
        prompts[row["request_id"]] = previous
    return prompts


def test_the_server_is_asked_exactly_what_the_file_records(tmp_path: Path) -> None:
    asked, records, summary = replay(tmp_path, "limit")

    assert {body["rid"]: body["prompt"] for body in asked} == recorded_prompts()
    assert not any(body["ignore_eos"] for body in asked)
    assert all(record["outcome"]["finish_reason"] == "stop" for record in records)
    assert all(record["source"]["data"]["prefix_shortfall_tokens"] == 0 for record in records)
    common = summary["common"]
    assert common["success_steps"] == len(asked) == 6
    assert common["actual_output_tokens"] == 6 * len(ANSWER)
    assert common["draft_measured_steps"] == 6
    assert common["draft_acceptance_rate"] == 0.25


def test_an_exact_length_still_ignores_the_end_of_the_answer(tmp_path: Path) -> None:
    asked, _, summary = replay(tmp_path, "exact")

    assert all(body["ignore_eos"] for body in asked)
    assert summary["common"]["actual_output_tokens"] == summary["common"]["target_output_tokens"]
    assert summary["common"]["output_mismatch_steps"] == 0
