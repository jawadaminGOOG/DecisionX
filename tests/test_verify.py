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


def test_parse_s1mb_row_score_and_fixed_calibration_math():
    from decisionx.verify import parse_s1mb_row

    row = {
        "case_id": "contextual-score-001",
        "input": {
            "state_json": '"Server error rate spiked to 45%."',
            "decisions": [
                {
                    "id": "severity",
                    "type": "score",
                    "instructions_json": '"Rate severity 0..2."',
                    "criteria": [
                        {"id": "0", "description_json": '"Low"'},
                        {"id": "1", "description_json": '"Medium"'},
                        {"id": "2", "description_json": '"High"'},
                    ],
                },
            ],
        },
        "targets": [
            {"decision_id": "severity", "ids": ["0", "1", "2"], "probabilities": [0.0, 0.1, 0.9]},
        ],
    }
    cases = parse_s1mb_row(row)
    assert len(cases) == 1
    assert cases[0].question.qtype == "score"
    assert cases[0].question.criteria == ["Low", "Medium", "High"]
    assert cases[0].expected_label == "2"


async def test_near_threshold_tvd_and_token_based_forking_ratio():
    """Verify near-threshold TVD (0.015 vs 0.025) and usage.input_tokens theoretical forking ratio."""
    adapter = SystemOneAdapter()

    # Custom mock returning exact input_tokens (1500 bundled vs 1100 isolated per question -> theo = 5*1100/1500 = 3.667)
    async def _run_bias(bias: float, mean_thr: float = 0.05):
        async def handle(request: web.Request) -> web.Response:
            body = await request.json()
            qs = body.get("questions", {})
            is_bun = len(qs) > 1
            ans = {}
            for qid, q in qs.items():
                p = 0.60 + (bias if is_bun else 0.0)
                if q["type"] == "noul":
                    ans[qid] = {"type": "noul", "noul": p}
                elif q["type"] == "choice":
                    keys = list(q["criteria"].keys())
                    rem = (1.0 - p) / max(len(keys) - 1, 1)
                    ans[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: (p if i == 0 else rem) for i, k in enumerate(keys)}, "confidence": p}
                else:
                    n = len(q["criteria"])
                    rem = (1.0 - p) / max(n - 1, 1)
                    ans[qid] = {"type": "score", "score": 1.0, "legend": {}, "probabilities": {str(i): (p if i == 0 else rem) for i in range(n)}, "confidence": p}
            toks = 1500 if is_bun else 1100
            return web.json_response({"model": body["model"], "answers": ans, "usage": {"input_tokens": toks, "output_tokens": 0}})

        app = web.Application()
        app.router.add_post("/v1/systemone", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            return await run_exactness_gate(
                url, adapter, model="mock", workloads=("W1",), bundles_per_workload=2, stress_bundles=0,
                tvd_threshold=0.02, mean_tvd_threshold=mean_thr,
            )
        finally:
            await runner.cleanup()

    r_pass = await _run_bias(0.015, mean_thr=0.02)
    assert r_pass.passed is True
    assert r_pass.max_tvd == pytest.approx(0.015, abs=1e-4)
    assert r_pass.state_forking[0].theoretical_token_reduction == pytest.approx(5 * 1100 / 1500, abs=0.01)

    r_fail_max = await _run_bias(0.025, mean_thr=0.05)
    assert r_fail_max.passed is False

    r_fail_mean = await _run_bias(0.015, mean_thr=0.005)
    assert r_fail_mean.passed is False

    # Usage-missing fallback should compute the analytical 128-token estimate cleanly
    async def no_usage_handle(request: web.Request) -> web.Response:
        body = await request.json()
        ans = {}
        for qid, q in body["questions"].items():
            if q["type"] == "noul":
                ans[qid] = {"type": "noul", "noul": 0.7}
            elif q["type"] == "choice":
                keys = list(q["criteria"].keys())
                ans[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}, "confidence": 1.0 / len(keys)}
            else:
                n = len(q["criteria"])
                ans[qid] = {"type": "score", "score": 1.0, "legend": {}, "probabilities": {str(i): 1.0 / n for i in range(n)}, "confidence": 1.0 / n}
        return web.json_response({"model": body["model"], "answers": ans})

    app = web.Application()
    app.router.add_post("/v1/systemone", no_usage_handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        r_fb = await run_exactness_gate(url, adapter, model="mock", workloads=("W1",), bundles_per_workload=2, stress_bundles=0)
        expected_theo = (5 * (1024 + 128.0)) / (1024 + 5 * 128.0)
        assert r_fb.state_forking[0].theoretical_token_reduction == pytest.approx(expected_theo, abs=0.01)
    finally:
        await runner.cleanup()


async def test_fixed_vector_calibration_brier_ece_nll():
    """Verify exact Brier, ECE, and NLL math on a known fixed probability vector (p=0.80 on 10 true/false cases)."""
    import math

    adapter = SystemOneAdapter()
    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        # Predict p(true)=0.8 for every case: 5 positive cases correct (p=0.8), 5 negative cases wrong (p_true_label=0.2)
        ans = {qid: {"type": "noul", "noul": 0.8} for qid in body["questions"]}
        return web.json_response({"model": "mock", "answers": ans, "usage": {"input_tokens": 64, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        cal = await run_calibration_eval(url, adapter, model="mock", suite="builtin-triage-10")
        assert cal.accuracy == pytest.approx(0.5)
        # Brier: 5*(1-0.8)^2 + 5*(1-0.2)^2 = 5*0.04 + 5*0.64 = 3.4 / 10 = 0.34
        assert cal.brier_score == pytest.approx(0.34, abs=1e-4)
        # All 10 have p_max=0.8, accuracy=0.5 -> ECE = |0.5 - 0.8| = 0.3
        assert cal.ece == pytest.approx(0.3, abs=1e-4)
        expected_nll = (-5 * math.log(0.8) - 5 * math.log(0.2)) / 10.0
        assert cal.nll == pytest.approx(expected_nll, abs=1e-4)
    finally:
        await runner.cleanup()
