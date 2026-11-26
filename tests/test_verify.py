"""Tests for Gate 1 (same-precision TVD branch-isolation) and Gate 2 (calibration)."""
from __future__ import annotations

import hashlib
from aiohttp import web
import pytest

from decisionx.adapters import SystemOneAdapter
from decisionx.verify import run_calibration_eval, run_exactness_gate, total_variation_distance


def _deterministic_score(state: str, instructions: str) -> float:
    h = hashlib.sha256(f"{state[:256]}||{instructions}".encode()).digest()
    return 0.1 + 0.8 * (int.from_bytes(h[:4], "big") / 0xFFFFFFFF)


async def _start_mock_server(leak_bias: float = 0.0):
    """Mock /v1/systemone server; leak_bias > 0 simulates cross-question attention leakage in bundles."""

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        state = str(body.get("state", ""))
        questions = body.get("questions", {})
        is_bundled = len(questions) > 1
        answers = {}
        for qid, q in questions.items():
            qtype = q["type"]
            instr = q.get("instructions", "")
            base_p = _deterministic_score(state, instr)
            # Simulate exact state forking when leak_bias == 0.0, or leaky delimiter packing when > 0
            if is_bundled and leak_bias > 0.0:
                base_p = min(0.99, max(0.01, base_p + leak_bias))

            if qtype == "noul":
                # Deterministic smart behavior for built-in triage calibration cases
                if "exfiltration" in instr.lower() or "dlp" in instr.lower() or "outage" in instr.lower() or "phishing" in instr.lower() or "privilege escalation" in instr.lower():
                    if any(w in state.lower() for w in ("stolen", "confidential", "http 500", "wire $85,000", "organization owner")):
                        base_p = 0.96
                    elif any(w in state.lower() for w in ("nightly backup", "typo in readme", "99.99%", "sprint planning", "read-only")):
                        base_p = 0.04
                answers[qid] = {"type": "noul", "noul": base_p}
            elif qtype == "choice":
                keys = list(q["criteria"].keys())
                rem = (1.0 - base_p) / max(len(keys) - 1, 1)
                probs = {k: (base_p if i == 0 else rem) for i, k in enumerate(keys)}
                answers[qid] = {"type": "choice", "choice": keys[0], "probabilities": probs, "confidence": max(probs.values())}
            else:
                n = len(q["criteria"])
                rem = (1.0 - base_p) / max(n - 1, 1)
                probs = {str(i): (base_p if i == 0 else rem) for i in range(n)}
                answers[qid] = {"type": "score", "score": 1.0, "legend": {}, "probabilities": probs, "confidence": max(probs.values())}

        return web.json_response({"model": body.get("model", "mock"), "answers": answers, "usage": {"input_tokens": 128, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_tvd_math():
    assert total_variation_distance({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0.0
    assert total_variation_distance({"a": 0.8, "b": 0.2}, {"a": 0.7, "b": 0.3}) == pytest.approx(0.1)


async def test_exactness_gate_passes_exact_server_and_catches_leaky_server():
    adapter = SystemOneAdapter()

    # 1. Exact state-forking server -> TVD == 0.0 -> PASS
    runner_ok, url_ok = await _start_mock_server(leak_bias=0.0)
    try:
        res_ok = await run_exactness_gate(
            url_ok, adapter, model="mock-27b", workloads=("W1",), bundles_per_workload=2, stress_bundles=1
        )
        assert res_ok.passed is True
        assert res_ok.max_tvd == 0.0
        assert res_ok.correlated_key_nonfinite_count == 0
    finally:
        await runner_ok.cleanup()

    # 2. Leaky delimiter-packing server (+0.08 bias on bundles) -> MUST FAIL
    runner_bad, url_bad = await _start_mock_server(leak_bias=0.08)
    try:
        res_bad = await run_exactness_gate(
            url_bad, adapter, model="mock-27b", workloads=("W1",), bundles_per_workload=2, stress_bundles=1
        )
        assert res_bad.passed is False
        assert res_bad.max_tvd >= 0.05
    finally:
        await runner_bad.cleanup()


async def test_calibration_eval_perfect_mock():
    adapter = SystemOneAdapter()
    runner, url = await _start_mock_server(leak_bias=0.0)
    try:
        cal = await run_calibration_eval(url, adapter, model="mock-27b", suite="builtin-triage-10")
        assert cal.num_cases == 10
        assert cal.accuracy == 1.0
        assert cal.brier_score < 0.005
        assert cal.confident_error_rate_at_0_9 == 0.0
    finally:
        await runner.cleanup()


def test_parse_s1mb_row_noul_and_choice():
    from decisionx.verify import parse_s1mb_row

    row = {
        "case_id": "contextual-noul-001",
        "input": {
            "state_json": '{"event":"Free communal singing","plan":"sing every line"}',
            "decisions": [
                {
                    "id": "judgment",
                    "type": "noul",
                    "instructions_json": '"Classify attendance."',
                    "criteria": [
                        {"id": "false", "description_json": '"Not voiced."'},
                        {"id": "true", "description_json": '"Voiced."'},
                    ],
                },
                {
                    "id": "meal",
                    "type": "choice",
                    "instructions_json": '"Pick meal."',
                    "criteria": [
                        {"id": "opt1", "description_json": '"Chicken"'},
                        {"id": "opt2", "description_json": '"None until sunset"'},
                    ],
                },
            ],
        },
        "targets": [
            {"decision_id": "judgment", "ids": ["false", "true"], "probabilities": [0.0, 1.0]},
            {"decision_id": "meal", "ids": ["opt1", "opt2"], "probabilities": [0.0, 1.0]},
        ],
    }
    cases = parse_s1mb_row(row)
    assert len(cases) == 2
    assert cases[0].question.qtype == "noul"
    assert cases[0].expected_label == "true"
    assert cases[1].question.qtype == "choice"
    assert cases[1].expected_label == "opt2"
