"""End-to-end replay of session files that carry the `shared_prefix` tag.

The tag's promise is about what reaches the server: sessions of one name begin
with the same tokens for the shorter of their two lengths and part right after,
every other session begins on its own, and a second process given the same file
asks the same.
"""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from test_session_tokens import REPO_ROOT, Handler, _built  # noqa: F401

HEADER = (
    "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,"
    "output_len,tool_wait_after_ms"
)
# (session, prefix_len, input_len, name) of each first round.
FIRST_ROUNDS = [
    ("a", 300, 50, "x"),
    ("b", 200, 60, "x"),
    ("c", 0, 250, ""),
    ("d", 300, 40, "y"),
    ("e", 400, 30, "x"),
]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    words = [str(i) for i in range(60_000)]
    (tmp_path / "corpus.txt").write_text(
        "\n".join(" ".join(words[i : i + 500]) for i in range(0, len(words), 500))
    )
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [],
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "model": {
                    "type": "WordLevel",
                    "vocab": {word: i for i, word in enumerate(words)},
                    "unk_token": "0",
                },
            }
        )
    )
    return tmp_path


def replay(directory: Path, *extra: str) -> tuple[dict[str, list[int]], dict]:
    rows = [HEADER + ",shared_prefix"]
    for session, prefix_len, input_len, name in FIRST_ROUNDS:
        rows.append(
            f"session_{session}_round_000000,{session},0,0,{prefix_len},{input_len},4,0,{name}"
        )
        carried = prefix_len + input_len + 4
        rows.append(f"session_{session}_round_000001,{session},1,0,{carried},20,4,0,")
    (directory / "trace.csv").write_text("\n".join(rows) + "\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    summary = directory / "summary.json"
    try:
        completed = subprocess.run(
            [
                str(REPO_ROOT / "target" / "debug" / "session_runner"),
                "--trace", str(directory / "trace.csv"),
                "--input-file-format", "text-generation-session-execution-v2",
                "--trace-tags", "shared_prefix",
                "--text-file", str(directory / "corpus.txt"),
                "--tokenizer", str(directory / "tokenizer.json"),
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                "--model", "m",
                "--arrival-mode", "saturated",
                "--timeline", "false",
                "--log-path", str(directory / "requests.jsonl"),
                "--summary-path", str(summary),
                *extra,
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert completed.returncode == 0, completed.stderr
    asked = {
        body["rid"]: body["prompt"]
        for body in server.asked  # type: ignore[attr-defined]
        if body["rid"] != "req-frontend-preflight"
    }
    return asked, json.loads(summary.read_text())["replay"]


def common_beginning(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def test_sessions_of_one_name_begin_alike_and_no_others_do(corpus: Path) -> None:
    asked, summary = replay(corpus)

    assert len(asked) == 2 * len(FIRST_ROUNDS)
    for index, (session, prefix_len, input_len, name) in enumerate(FIRST_ROUNDS):
        first = asked[f"session_{session}_round_000000"]
        second = asked[f"session_{session}_round_000001"]
        assert len(first) == prefix_len + input_len
        assert second[: len(first)] == first
        for other, other_len, _, other_name in FIRST_ROUNDS[:index]:
            shared = min(prefix_len, other_len) if name and name == other_name else 0
            assert common_beginning(first, asked[f"session_{other}_round_000000"]) == shared
    planned = sum(prefix + (prefix + fresh + 4) for _, prefix, fresh, _ in FIRST_ROUNDS)
    assert summary["prefix_cache"]["planned_prefix_tokens"] == planned


def test_a_shard_gives_a_name_the_tokens_the_whole_run_gives_it(corpus: Path) -> None:
    whole, _ = replay(corpus)
    # This shard holds session "d" alone, so it never sees that "y" is the second name.
    shard, _ = replay(corpus, "--shard-count", "4", "--shard-index", "3")

    assert set(shard) == {"session_d_round_000000", "session_d_round_000001"}
    assert all(whole[rid] == prompt for rid, prompt in shard.items())
