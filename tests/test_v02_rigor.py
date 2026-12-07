"""Unit and negative-control tests for DecisionX v0.2 multi-hardware and rigor upgrades."""
from __future__ import annotations

import csv
import json
import sys
import types
import warnings
from pathlib import Path

import pytest
from aiohttp import web
from pydantic import ValidationError

from decisionx.adapters import SystemOneAdapter
from decisionx.bench import run_benchmark_sweep
from decisionx.cli import main as cli_main
from decisionx.plot import (
    ACCEL_REGISTRY,
    TP_MARKERS,
    _aggregate_trials,
    _assign_stack_colors,
    _select_pareto_points,
    _select_peak_throughput,
    load_results,
    plot_pareto_charts,
    write_calibration_markdown,
    write_summary_csv,
)
from decisionx.schema import (
    CalibrationResult,
    DecisionXResult,
    EngineSpec,
    ExactnessGateResult,
    HardwareSpec,
    ModelSpec,
    ParallelismSpec,
    PerformanceMetrics,
    StateForkingEfficiency,
    VerificationGates,
    WorkloadSpec,
)
from decisionx.verify import (
    LabeledCalibrationCase,
    _salt_context_in_place,
    evaluate_reference_quality,
    load_calibration_cases,
    run_calibration_eval,
    run_cross_endpoint_parity,
    run_exactness_gate,
)
from decisionx.workloads import PublicCorpusProvider


def _make_result(
    *,
    accel: str = "tpu-v6e",
    chips: float = 4.0,
    engine: str = "flide-torchtpu",
    ver: str = "0.2.0",
    tp: int = 4,
    dp: int = 1,
    wid: str = "W1-inline-triage",
    conc: int = 4,
    trial_id: int = 1,
    tput: float = 100.0,
    p50: float = 40.0,
    p95: float = 55.0,
    max_tvd: float = 0.002,
    mean_tvd: float = 0.0005,
    cal_suite: str = "hotchpotch/S1MB-english-v1",
    cal_cases: int = 100,
    schema_version: str = "decisionx/v0.2",
    tier: str = "certified",
    exact_tok: bool = True,
) -> DecisionXResult:
    return DecisionXResult(
        schema_version=schema_version,
        certification_tier=tier,
        hardware=HardwareSpec(accelerator=accel, physical_chips=chips),
        engine=EngineSpec(name=engine, version=ver, adapter="systemone"),
        model=ModelSpec(id="jaredpalmer/kev-27b", precision="bf16"),
        parallelism=ParallelismSpec(tp=tp, dp=dp),
        workload=WorkloadSpec(
            id=wid,
            context_tokens=1024 if wid.startswith("W1") else (4096 if wid.startswith("W2") else 16384),
            questions_per_bundle=5 if wid.startswith("W1") else (15 if wid.startswith("W2") else 20),
            concurrency=conc,
            trial_id=trial_id,
            exact_tokenization=exact_tok,
        ),
        metrics=PerformanceMetrics(
            completed_requests=32,
            failed_requests=0,
            wall_time_sec=10.0,
            decisions_per_sec_total=tput * chips,
            decisions_per_sec_per_chip=tput,
            records_per_sec_per_chip=tput / 5.0,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            latency_p99_ms=p95 * 1.1,
            latency_mean_ms=(p50 + p95) / 2.0,
        ),
        gates=VerificationGates(
            reliability_pass=True,
            exactness=ExactnessGateResult(
                num_bundles_checked=4,
                num_questions_checked=20,
                max_tvd=max_tvd,
                mean_tvd=mean_tvd,
                max_abs_diff=max_tvd,
                passed=max_tvd < 0.02 and mean_tvd < 0.005,
                state_forking=[
                    StateForkingEfficiency(
                        workload_id=wid,
                        questions_per_bundle=5,
                        bundled_mean_ms=50.0,
                        isolated_sum_mean_ms=150.0,
                        measured_speedup=3.0,
                        theoretical_token_reduction=4.0,
                        efficiency_ratio=0.75,
                        cold_isolated_sum_ms=200.0,
                        cold_state_forking_speedup=4.0,
                    )
                ],
            ),
            calibration=CalibrationResult(
                suite=cal_suite,
                num_cases=cal_cases,
                accuracy=0.88,
                brier_score=0.09,
                brier_formula="symmetric_0_1",
                ece=0.03,
            ),
        ),
    )


def test_aggregate_trials_median_rejects_spiky_outlier(tmp_path: Path):
    """Negative control: inject a +50% spiky outlier trial and assert median aggregation rejects it."""
    t1 = _make_result(trial_id=1, tput=100.0, p50=40.0, p95=52.0)
    t2 = _make_result(trial_id=2, tput=150.0, p50=25.0, p95=30.0)  # +50% outlier spike
    t3 = _make_result(trial_id=3, tput=102.0, p50=41.0, p95=54.0)

    agg = _aggregate_trials([t1, t2, t3])
    assert len(agg) == 1
    assert agg[0].metrics.decisions_per_sec_per_chip == pytest.approx(102.0)
    assert agg[0].metrics.latency_p50_ms == pytest.approx(40.0)
    assert agg[0].metrics.latency_p95_ms == pytest.approx(52.0)
    stats = agg[0].metadata["trial_stats"]
    assert stats["num_trials"] == 3
    assert stats["tput_min"] == pytest.approx(100.0)
    assert stats["tput_max"] == pytest.approx(150.0)
    assert stats["tput_iqr"] == pytest.approx(25.0)

    peak = _select_peak_throughput([t1, t2, t3])
    assert peak.metrics.decisions_per_sec_per_chip == pytest.approx(102.0)

    pareto = _select_pareto_points([t1, t2, t3])
    assert len(pareto) == 1
    assert pareto[0][0] == pytest.approx(52.0)
    assert pareto[0][1] == pytest.approx(102.0)

    csv_path = tmp_path / "summary.csv"
    write_summary_csv([t1, t2, t3], csv_path)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert all(int(r["num_trials"]) == 3 for r in rows)
    assert all(float(r["tput_median"]) == pytest.approx(102.0) for r in rows)
    assert all(float(r["tput_max"]) == pytest.approx(150.0) for r in rows)


def test_physical_chips_validation_single_core_vs_dual_core():
    """Negative control: physical_chips=2 fails on single-core v6e TP=4, passes on dual-core v7x TP=4."""
    # Single-core TPU v6e TP=4 with physical_chips=2 -> MUST fail
    with pytest.raises(ValidationError, match="single-core accelerator 'tpu-v6e'"):
        _make_result(accel="tpu-v6e", tp=4, dp=1, chips=2.0)

    # Single-core NVIDIA H100 TP=4 with physical_chips=2 -> MUST fail
    with pytest.raises(ValidationError, match="single-core accelerator 'nvidia-h100'"):
        _make_result(accel="nvidia-h100", tp=4, dp=1, chips=2.0)

    # Single-core TPU v6e TP=4 with physical_chips=4 -> PASS
    ok_v6e = _make_result(accel="tpu-v6e", tp=4, dp=1, chips=4.0)
    assert ok_v6e.hardware.physical_chips == 4.0

    # Dual-core TPU v7x TP=4 with physical_chips=2 -> PASS (no warning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ok_v7x = _make_result(accel="tpu-v7x", tp=4, dp=1, chips=2.0)
    assert ok_v7x.hardware.physical_chips == 2.0
    assert not caught

    # Dual-core TPU v7x TP=1 DP=1 with physical_chips=1 -> PASS with idle-core warning
    with pytest.warns(UserWarning, match="Idle accelerator cores"):
        _make_result(accel="tpu-v7x", tp=1, dp=1, chips=1.0)

    # Dual-core TPU v7x TP=4 with physical_chips=1 -> physically impossible oversubscription -> MUST fail
    with pytest.raises(ValidationError, match="oversubscription"):
        _make_result(accel="tpu-v7x", tp=4, dp=1, chips=1.0)

    # Expert parallelism (ep > tp * dp) must be accounted for in physical_chips validation
    from decisionx.schema import validate_physical_chips

    with pytest.raises(ValueError, match="EP=4"):
        validate_physical_chips("nvidia-h100", physical_chips=1.0, tp=1, dp=1, ep=4)
    validate_physical_chips("nvidia-h100", physical_chips=4.0, tp=1, dp=1, ep=4)
    # EP sharing DP ranks (TP=1, DP=4, EP=4 on 4 GPUs) stays valid
    validate_physical_chips("nvidia-h100", physical_chips=4.0, tp=1, dp=4, ep=4)


async def test_gate1_unsalted_tvd_and_salted_cold_timing_probe():
    """Negative control: in-place token-preserving cold probes bust APC without changing length or polluting TVD."""
    import re

    adapter = SystemOneAdapter()
    seen_bundled_ctx: list[str] = []
    seen_unsalted_iso_ctx: list[str] = []
    seen_salted_cold_ctx: list[str] = []

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        state = str(body["state"])
        qs = body["questions"]
        if len(qs) > 1:
            seen_bundled_ctx.append(state)
            is_salted = False
        elif state in seen_bundled_ctx:
            seen_unsalted_iso_ctx.append(state)
            is_salted = False
        else:
            seen_salted_cold_ctx.append(state)
            is_salted = True

        # Return drastically different probabilities on salted calls to prove they are discarded from TVD!
        ans = {}
        for qid, q in qs.items():
            p = 0.05 if is_salted else 0.85
            if q["type"] == "noul":
                ans[qid] = {"type": "noul", "noul": p}
            elif q["type"] == "choice":
                keys = list(q["criteria"].keys())
                rem = (1.0 - p) / max(len(keys) - 1, 1)
                ans[qid] = {
                    "type": "choice",
                    "choice": keys[0],
                    "probabilities": {k: (p if i == 0 else rem) for i, k in enumerate(keys)},
                    "confidence": p,
                }
            else:
                n = len(q["criteria"])
                rem = (1.0 - p) / max(n - 1, 1)
                ans[qid] = {
                    "type": "score",
                    "score": 1.0,
                    "legend": {},
                    "probabilities": {str(i): (p if i == 0 else rem) for i in range(n)},
                    "confidence": p,
                }
        return web.json_response({"model": body["model"], "answers": ans, "usage": {"input_tokens": 512, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        res = await run_exactness_gate(
            url, adapter, model="mock", workloads=("W1",), bundles_per_workload=2, stress_bundles=0
        )
        assert res.passed is True
        assert res.max_tvd == 0.0
        # Unsalted isolated calls MUST match bundled contexts verbatim
        assert len(seen_bundled_ctx) == 2
        assert len(seen_unsalted_iso_ctx) == 10
        assert set(seen_unsalted_iso_ctx) == set(seen_bundled_ctx)
        # Salted cold timing calls MUST mutate the 12-hex header in-place (exact same length & suffix)
        assert len(seen_salted_cold_ctx) == 10
        assert len(set(seen_salted_cold_ctx)) == 10
        hdr_re = re.compile(r"^\[Record \d{5} \| Hash [0-9a-f]{12}\]")
        for idx, salted in enumerate(seen_salted_cold_ctx):
            orig = seen_bundled_ctx[idx // 5]
            assert hdr_re.match(salted) is not None
            assert len(salted) == len(orig)
            assert salted != orig
            assert salted[37:] == orig[37:]
        # Fallback for custom context without standard record header still salts cleanly
        custom_salted = _salt_context_in_place("plain custom text", "1:noul_00")
        assert custom_salted.startswith("[ColdProbe ") and custom_salted.endswith("plain custom text")
        # Cold timing fields populated on StateForkingEfficiency
        assert len(res.state_forking) == 1
        assert res.state_forking[0].cold_isolated_sum_ms is not None
        assert res.state_forking[0].cold_isolated_sum_ms > 0
        assert res.state_forking[0].cold_state_forking_speedup is not None
        assert res.state_forking[0].cold_state_forking_speedup > 0
    finally:
        await runner.cleanup()


def test_calibration_markdown_picks_worst_case_max_tvd_across_tps(tmp_path: Path):
    """CALIBRATION.md reports a single coherent worst-case record, brier_formula footnote, and per-(TP,DP) forking rows."""
    # tp1 has higher mean_tvd (0.0049) while tp4 has higher max_tvd (0.0175, mean 0.0021):
    # worst-case selection MUST pick tp4 as a single coherent record (NOT 0.01750 / 0.00490!).
    tp1 = _make_result(accel="nvidia-h100", tp=1, dp=1, chips=1.0, engine="flide", ver="0.2.3", max_tvd=0.0092, mean_tvd=0.0049)
    tp4 = _make_result(accel="nvidia-h100", tp=4, dp=1, chips=4.0, engine="flide", ver="0.2.3", max_tvd=0.0175, mean_tvd=0.0021)

    md_path = tmp_path / "CALIBRATION.md"
    write_calibration_markdown([tp1, tp4], md_path)
    text = md_path.read_text()
    assert "0.01750 / 0.00210 (PASS)" in text
    assert "0.01750 / 0.00490" not in text
    assert "symmetric_0_1" in text
    assert "Cold Speedup" in text
    assert "`TP=1×DP=1`" in text
    assert "`TP=4×DP=1`" in text
    assert "| Model | Precision | Accelerator | Engine | TP×DP |" in text


def test_ten_stack_chart_unique_colors_and_v01_schema_compat(tmp_path: Path):
    """Verify >=10 unique stack colors, multi-engine-per-chip color separation, 10-stack render, and v0.1 reload."""
    specs = [
        ("tpu-v7x", 2.0, "flide-torchtpu", "0.2.0", 4, 1),
        ("tpu-v7x", 4.0, "vllm-torchtpu", "0.33.0", 2, 4),
        ("tpu-v6e", 4.0, "flide-torchtpu", "0.2.0", 4, 1),
        ("tpu-v5e", 8.0, "flide-torchtpu", "0.3.0", 8, 1),
        ("nvidia-b200", 1.0, "flide", "0.2.3", 1, 1),
        ("nvidia-h200", 1.0, "flide", "0.2.3", 1, 1),
        ("nvidia-h100", 2.0, "flide", "0.2.3", 2, 1),
        ("nvidia-rtx-pro-6000", 2.0, "flide", "0.2.3", 2, 1),
        ("nvidia-l4", 4.0, "flide", "0.2.3", 4, 1),
        ("nvidia-a100-40gb", 16.0, "flide", "0.2.3", 16, 1),
    ]
    assert len(ACCEL_REGISTRY) >= 11
    assert 16 in TP_MARKERS

    stacks = sorted({(a, e, v) for a, _c, e, v, _tp, _dp in specs})
    colors = _assign_stack_colors(stacks)
    assert len(set(colors.values())) == len(stacks) == 10
    # Two engines on the same accelerator (tpu-v7x) MUST receive distinct colors
    assert colors[("tpu-v7x", "flide-torchtpu", "0.2.0")] != colors[("tpu-v7x", "vllm-torchtpu", "0.33.0")]

    rows: list[DecisionXResult] = []
    for i, (accel, chips, eng, ver, tp, dp) in enumerate(specs):
        for conc, tput, p95 in ((dp, 40.0 + i * 6.0, 80.0 + i * 5.0), (dp * 4, 90.0 + i * 8.0, 180.0 + i * 10.0)):
            rows.append(
                _make_result(
                    accel=accel,
                    chips=chips,
                    engine=eng,
                    ver=ver,
                    tp=tp,
                    dp=dp,
                    conc=conc,
                    tput=tput,
                    p50=p95 * 0.7,
                    p95=p95,
                )
            )

    charts = plot_pareto_charts(rows, tmp_path / "charts")
    assert len(charts) == 4
    assert all(p.stat().st_size > 10_000 for p in charts)

    # Verify v0.1 JSON (without v0.2 optional fields and with builtin-triage-10 certified) loads cleanly alongside v0.2
    compat_dir = tmp_path / "compat"
    compat_dir.mkdir()
    v01_raw = {
        "schema_version": "decisionx/v0.1",
        "certification_tier": "certified",
        "hardware": {"accelerator": "nvidia-b200", "physical_chips": 1.0},
        "engine": {"name": "flide", "version": "0.1.21", "adapter": "systemone"},
        "model": {"id": "jaredpalmer/kev-27b", "precision": "bf16"},
        "parallelism": {"tp": 1, "dp": 1, "ep": 1},
        "workload": {
            "id": "W1-inline-triage",
            "context_tokens": 1024,
            "questions_per_bundle": 5,
            "concurrency": 1,
            "exact_tokenization": True,
        },
        "metrics": {
            "completed_requests": 32,
            "failed_requests": 0,
            "wall_time_sec": 5.0,
            "decisions_per_sec_total": 32.0,
            "decisions_per_sec_per_chip": 32.0,
            "records_per_sec_per_chip": 6.4,
            "latency_p50_ms": 100.0,
            "latency_p95_ms": 120.0,
            "latency_p99_ms": 130.0,
            "latency_mean_ms": 105.0,
        },
        "gates": {
            "reliability_pass": True,
            "exactness": {
                "num_bundles_checked": 4,
                "num_questions_checked": 20,
                "max_tvd": 0.001,
                "mean_tvd": 0.0005,
                "max_abs_diff": 0.001,
                "passed": True,
            },
            "calibration": {
                "suite": "builtin-triage-10",
                "num_cases": 10,
                "accuracy": 1.0,
                "brier_score": 0.01,
                "ece": 0.01,
            },
        },
    }
    (compat_dir / "v01.json").write_text(json.dumps(v01_raw))
    (compat_dir / "v02.json").write_text(rows[0].model_dump_json())

    loaded = load_results(compat_dir)
    assert len(loaded) == 2
    by_ver = {r.schema_version: r for r in loaded}
    assert by_ver["decisionx/v0.1"].gates.calibration.brier_formula is None
    assert by_ver["decisionx/v0.1"].is_certified is True
    assert by_ver["decisionx/v0.2"].gates.calibration.brier_formula == "symmetric_0_1"

    # Also ensure v0.1 reference summary CSV in repo remains intact and readable
    ref_csv = Path(__file__).resolve().parents[1] / "results" / "v0.1-reference" / "summary.csv"
    if ref_csv.exists():
        with ref_csv.open() as f:
            ref_rows = list(csv.DictReader(f))
        assert len(ref_rows) > 0


async def test_cross_endpoint_reference_parity_catches_drift():
    """--reference-url cross-endpoint parity passes on matching endpoints and catches injected probability drift."""
    adapter = SystemOneAdapter()

    async def _start(bias: float):
        async def handle(request: web.Request) -> web.Response:
            body = await request.json()
            ans = {}
            for qid, q in body["questions"].items():
                p = min(0.99, max(0.01, 0.70 + bias))
                if q["type"] == "noul":
                    ans[qid] = {"type": "noul", "noul": p}
                elif q["type"] == "choice":
                    keys = list(q["criteria"].keys())
                    rem = (1.0 - p) / max(len(keys) - 1, 1)
                    ans[qid] = {
                        "type": "choice",
                        "choice": keys[0],
                        "probabilities": {k: (p if i == 0 else rem) for i, k in enumerate(keys)},
                        "confidence": p,
                    }
                else:
                    n = len(q["criteria"])
                    rem = (1.0 - p) / max(n - 1, 1)
                    ans[qid] = {
                        "type": "score",
                        "score": 1.0,
                        "legend": {},
                        "probabilities": {str(i): (p if i == 0 else rem) for i in range(n)},
                        "confidence": p,
                    }
            return web.json_response({"model": body["model"], "answers": ans, "usage": {"input_tokens": 128, "output_tokens": 0}})

        app = web.Application()
        app.router.add_post("/v1/systemone", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    r_ref, url_ref = await _start(0.0)
    r_same, url_same = await _start(0.0)
    r_drift, url_drift = await _start(-0.35)  # Flips top-1 and causes large TVD
    try:
        ok = await run_cross_endpoint_parity(
            base_url=url_same,
            reference_url=url_ref,
            adapter=adapter,
            model="Qwen/Qwen3.5-27B",
            workloads=("W1",),
            bundles_per_workload=2,
        )
        assert ok.passed is True
        assert ok.max_tvd == 0.0
        assert ok.top1_moved == 0
        assert ok.nonfinite == 0

        bad = await run_cross_endpoint_parity(
            base_url=url_drift,
            reference_url=url_ref,
            adapter=adapter,
            model="Qwen/Qwen3.5-27B",
            workloads=("W1",),
            bundles_per_workload=2,
        )
        assert bad.passed is False
        assert bad.max_tvd >= 0.30
        assert bad.top1_moved > 0
    finally:
        await r_ref.cleanup()
        await r_same.cleanup()
        await r_drift.cleanup()


async def test_symmetric_brier_multiclass_bounded_and_formula_logged(monkeypatch):
    """Multi-class Brier uses canonical 0.5 * sum_k (p_k - y_k)^2 bounded in [0, 1] and records brier_formula."""
    from decisionx.adapters.base import CanonicalQuestion
    import decisionx.verify as verify_mod

    cases = [
        LabeledCalibrationCase(
            "mc_1",
            "ctx",
            CanonicalQuestion("q", "choice", "pick", criteria={"a": "A", "b": "B", "c": "C"}),
            "a",
        )
    ]
    monkeypatch.setattr(verify_mod, "load_calibration_cases", lambda suite, limit, revision=None: cases)

    async def handle(request: web.Request) -> web.Response:
        # Worst-case wrong prediction (0, 0, 1) when truth is 'a': symmetric Brier = 0.5 * (1^2 + 0^2 + 1^2) = 1.0
        return web.json_response(
            {
                "model": "mock",
                "answers": {"q": {"type": "choice", "choice": "c", "probabilities": {"a": 0.0, "b": 0.0, "c": 1.0}}},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        cal = await run_calibration_eval(url, SystemOneAdapter(), model="mock", suite="hotchpotch/S1MB-english-v1")
        assert cal.brier_score == pytest.approx(1.0)
        assert cal.brier_formula == "symmetric_0_1"
    finally:
        await runner.cleanup()


def test_v02_certification_requires_s1mb_100_and_verify_json_skips_gate1(tmp_path: Path):
    """v0.2 certified tier enforces full S1MB n>=100; --verify-json skips HTTP Gate 1 and enforces provenance."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    # Negative control: v0.2 certified tier with builtin-triage-10 MUST raise ValidationError
    with pytest.raises(ValidationError, match="S1MB"):
        _make_result(cal_suite="builtin-triage-10", cal_cases=10, tier="certified", schema_version="decisionx/v0.2")

    # Negative control: v0.2 certified tier with S1MB n=50 (<100) MUST raise ValidationError
    with pytest.raises(ValidationError, match="S1MB"):
        _make_result(cal_suite="hotchpotch/S1MB-english-v1", cal_cases=50, tier="certified", schema_version="decisionx/v0.2")

    # Negative control: single-split S1MB subset MUST NOT pass as full S1MB certified
    with pytest.raises(ValidationError, match="S1MB"):
        _make_result(
            cal_suite="hotchpotch/S1MB-english-v1:s1mb-generalization-contextual-noul",
            cal_cases=100,
            tier="certified",
            schema_version="decisionx/v0.2",
        )

    # CLI fast-fail on invalid physical_chips for single-core tpu-v6e
    rc_bad = cli_main([
        "bench",
        "--base-urls", "http://127.0.0.1:9",
        "--accelerator", "tpu-v6e",
        "--physical-chips", "2",
        "--engine", "flide-torchtpu",
        "--model", "jaredpalmer/kev-27b",
        "--tp", "4",
        "--dp", "1",
        "--out-dir", str(tmp_path / "bad_chips"),
    ])
    assert rc_bad == 2

    # Fast-fail --require-certified before sweeps when --skip-verify or non-full-S1MB calibration is set
    assert cli_main([
        "bench",
        "--base-urls", "http://127.0.0.1:9",
        "--accelerator", "nvidia-h100",
        "--physical-chips", "1",
        "--engine", "flide",
        "--model", "mock-model",
        "--skip-verify",
        "--require-certified",
        "--out-dir", str(tmp_path / "req_cert_skip"),
    ]) == 2
    assert cli_main([
        "bench",
        "--base-urls", "http://127.0.0.1:9",
        "--accelerator", "nvidia-h100",
        "--physical-chips", "1",
        "--engine", "flide",
        "--model", "mock-model",
        "--calibration-suite", "builtin-triage-10",
        "--require-certified",
        "--out-dir", str(tmp_path / "req_cert_suite"),
    ]) == 2
    assert cli_main([
        "bench",
        "--base-urls", "http://127.0.0.1:9",
        "--accelerator", "nvidia-h100",
        "--physical-chips", "1",
        "--engine", "flide",
        "--model", "mock-model",
        "--calibration-suite", "hotchpotch/S1MB-english-v1:s1mb-generalization-contextual-noul",
        "--calibration-limit", "100",
        "--require-certified",
        "--out-dir", str(tmp_path / "req_cert_subset"),
    ]) == 2

    # Live mock server counting single-question (Gate 1 / Gate 2) vs bundled (bench) HTTP calls
    counts = {"single_q": 0, "multi_q": 0}

    class CountingHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            qs = body["questions"]
            if len(qs) == 1:
                counts["single_q"] += 1
            else:
                counts["multi_q"] += 1
            ans = {}
            for qid, q in qs.items():
                if q["type"] == "noul":
                    ans[qid] = {"type": "noul", "noul": 0.8}
                elif q["type"] == "choice":
                    keys = list(q["criteria"].keys())
                    ans[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}}
                else:
                    n = len(q["criteria"])
                    ans[qid] = {"type": "score", "score": 1.0, "probabilities": {str(i): 1.0 / n for i in range(n)}}
            payload = json.dumps({"model": body["model"], "answers": ans, "usage": {"input_tokens": 512, "output_tokens": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), CountingHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        v_path = tmp_path / "verify_tp1.json"
        rc_v = cli_main([
            "verify",
            "--base-url", url,
            "--model", "mock-27b",
            "--precision", "bf16",
            "--tp", "1",
            "--dp", "1",
            "--workloads", "W1",
            "--bundles-per-workload", "1",
            "--stress-bundles", "0",
            "--calibration-suite", "builtin-triage-10",
            "--out", str(v_path),
        ])
        assert rc_v == 0
        assert counts["single_q"] > 0

        # Reset counters: bench --verify-json MUST make 0 single-question HTTP calls!
        counts["single_q"] = 0
        counts["multi_q"] = 0
        base_bench = [
            "bench",
            "--base-urls", url,
            "--accelerator", "nvidia-h100",
            "--physical-chips", "1",
            "--tp", "1",
            "--dp", "1",
            "--precision", "bf16",
            "--engine", "flide",
            "--model", "mock-27b",
            "--workloads", "W1",
            "--conc-list", "1",
            "--min-requests", "4",
            "--warmup-requests", "0",
            "--verify-json", str(v_path),
            "--out-dir", str(tmp_path / "bench_ok"),
        ]
        assert cli_main(base_bench) == 0
        assert counts["single_q"] == 0
        assert counts["multi_q"] == 4

        # Mutual exclusion: --verify-json + --skip-verify -> exit 2
        assert cli_main(base_bench + ["--skip-verify"]) == 2

        # Provenance mismatches -> exit 2 before touching server
        prev_multi = counts["multi_q"]
        # Mismatched model
        m_bad = [x if x != "mock-27b" else "other-model" for x in base_bench]
        assert cli_main(m_bad) == 2
        # Mismatched adapter
        assert cli_main(base_bench + ["--adapter", "sglang-decisions"]) == 2
        # Uncovered workload (W2 not in verify W1)
        w_bad = [x if x != "W1" else "W1,W2" for x in base_bench]
        assert cli_main(w_bad) == 2
        # Mismatched TP (verify had tp=1, bench requests tp=2)
        tp_bad = list(base_bench)
        tp_bad[tp_bad.index("--physical-chips") + 1] = "2"
        tp_bad[tp_bad.index("--tp") + 1] = "2"
        assert cli_main(tp_bad) == 2
        # Mismatched precision (verify had bf16, bench requests fp8)
        prec_bad = [x if x != "bf16" else "fp8" for x in base_bench]
        assert cli_main(prec_bad) == 2
        # Insufficient replicas_checked (verify had 1, bench passes 2 URLs with dp=2)
        rep_bad = list(base_bench)
        rep_bad[rep_bad.index("--base-urls") + 1] = f"{url},{url}"
        rep_bad[rep_bad.index("--physical-chips") + 1] = "2"
        rep_bad[rep_bad.index("--dp") + 1] = "2"
        assert cli_main(rep_bad) == 2
        assert counts["multi_q"] == prev_multi
    finally:
        srv.shutdown()
        srv.server_close()


async def test_bench_warmup_respects_explicit_count_and_hf_revision_auto_pinning(tmp_path: Path, monkeypatch):
    """Explicit --warmup-requests > 4 is not silently truncated, and HF revision auto-resolves via HfApi."""
    adapter = SystemOneAdapter()
    req_count = 0

    async def handle(request: web.Request) -> web.Response:
        nonlocal req_count
        req_count += 1
        body = await request.json()
        ans = {}
        for qid, q in body["questions"].items():
            if q["type"] == "noul":
                ans[qid] = {"type": "noul", "noul": 0.7}
            elif q["type"] == "choice":
                keys = list(q["criteria"].keys())
                ans[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}}
            else:
                n = len(q["criteria"])
                ans[qid] = {"type": "score", "score": 1.0, "probabilities": {str(i): 1.0 / n for i in range(n)}}
        return web.json_response({"model": body["model"], "answers": ans, "usage": {"input_tokens": 128, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        # conc=8, min_requests=4 -> target_min_req=32 per trial; warmup_requests=6 MUST NOT truncate to 4!
        res = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="nvidia-h100", physical_chips=1.0),
            engine=EngineSpec(name="flide", version="0.2.3", adapter="systemone"),
            model=ModelSpec(id="mock", precision="bf16"),
            parallelism=ParallelismSpec(tp=1, dp=1),
            workloads=["W1"],
            conc_list=[8],
            min_requests=4,
            warmup_requests=6,
            trials=2,
            out_dir=tmp_path,
        )
        assert len(res) == 2
        # 6 warmup calls (trial 1 only) + 32 measured calls (trial 1) + 32 measured calls (trial 2) = 70
        assert req_count == 70
    finally:
        await runner.cleanup()

    # Verify explicit revision= AND auto-resolution via HfApi().dataset_info(repo_id).sha
    recorded_calls: list[tuple[tuple, dict]] = []

    def fake_load_dataset(*args, **kwargs):
        recorded_calls.append((args, kwargs))
        if args[0] == "hotchpotch/S1MB-english-v1":
            return [
                {
                    "case_id": "c1",
                    "input": {
                        "state_json": '"A server alert triggered."',
                        "decisions": [{"id": "d1", "type": "noul", "instructions_json": '"Is alert?"'}],
                    },
                    "targets": [{"decision_id": "d1", "ids": ["false", "true"], "probabilities": [0.1, 0.9]}],
                }
            ]
        return [{"text": "A " * 150 + "valid public prose document for revision pinning test."}]

    class FakeHfApi:
        def dataset_info(self, repo_id: str):
            return types.SimpleNamespace(sha=f"auto-sha-{repo_id.split('/')[-1]}")

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)

    # Explicit revision forwarding
    docs = PublicCorpusProvider._load_hf_corpus("HuggingFaceFW/fineweb-edu:sample-10BT", max_docs=1, revision="rev-corpus-1")
    assert len(docs) == 1
    assert recorded_calls[-1][1].get("revision") == "rev-corpus-1"

    cal_cases = load_calibration_cases("hotchpotch/S1MB-english-v1:s1mb-generalization-contextual-noul", limit=1, revision="rev-s1mb-2")
    assert len(cal_cases) == 1
    assert recorded_calls[-1][1].get("revision") == "rev-s1mb-2"

    # Auto-resolution when revision is None
    prov = PublicCorpusProvider("HuggingFaceFW/fineweb-edu:sample-10BT", max_docs=1)
    assert prov.corpus_revision == "auto-sha-fineweb-edu"
    assert recorded_calls[-1][1].get("revision") == "auto-sha-fineweb-edu"

    # Auto-resolution inside run_calibration_eval records suite_revision and forwards revision=
    app2 = web.Application()
    app2.router.add_post("/v1/systemone", handle)
    runner2 = web.AppRunner(app2)
    await runner2.setup()
    site2 = web.TCPSite(runner2, "127.0.0.1", 0)
    await site2.start()
    url2 = f"http://127.0.0.1:{site2._server.sockets[0].getsockname()[1]}"
    try:
        cal_auto = await run_calibration_eval(
            url2, adapter, model="mock", suite="hotchpotch/S1MB-english-v1:s1mb-generalization-contextual-noul", limit=1
        )
        assert cal_auto.suite_revision == "auto-sha-S1MB-english-v1"
        assert recorded_calls[-1][1].get("revision") == "auto-sha-S1MB-english-v1"
    finally:
        await runner2.cleanup()


def test_evaluate_reference_quality_rejects_mismatched_suite_cases_and_brier_formula():
    """evaluate_reference_quality passes/fails on matching configs and raises ValueError on cross-formula/suite/n mismatches."""
    ref = CalibrationResult(
        suite="hotchpotch/S1MB-english-v1",
        num_cases=100,
        accuracy=0.95,
        brier_score=0.05,
        brier_formula="symmetric_0_1",
        ece=0.02,
    )
    cand_ok = ref.model_copy(update={"accuracy": 0.94, "brier_score": 0.06})
    rq_ok = evaluate_reference_quality(cand_ok, ref, reference_label="h100-bf16")
    assert rq_ok.passed is True
    assert rq_ok.accuracy_delta == pytest.approx(-0.01)
    assert rq_ok.brier_delta == pytest.approx(0.01)

    cand_worse = ref.model_copy(update={"accuracy": 0.90, "brier_score": 0.09})
    rq_fail = evaluate_reference_quality(cand_worse, ref, reference_label="h100-bf16")
    assert rq_fail.passed is False

    # Cross-formula (v0.2 symmetric_0_1 vs v0.1 None/legacy_v01) MUST raise ValueError
    ref_v01 = ref.model_copy(update={"brier_formula": None, "brier_score": 0.118})
    with pytest.raises(ValueError, match="brier_formula"):
        evaluate_reference_quality(cand_ok, ref_v01)

    # Mismatched suite MUST raise ValueError
    with pytest.raises(ValueError, match="suite"):
        evaluate_reference_quality(cand_ok.model_copy(update={"suite": "builtin-triage-10"}), ref)

    # Mismatched num_cases MUST raise ValueError
    with pytest.raises(ValueError, match="num_cases"):
        evaluate_reference_quality(cand_ok.model_copy(update={"num_cases": 50}), ref)


async def test_vllm_expanded_token_billing_theoretical_reduction_and_cold_efficiency():
    """When bundled usage.input_tokens == iso_sum (e.g. vLLM), derive forked denominator and use cold_speedup for efficiency."""
    import asyncio

    adapter = SystemOneAdapter()
    seen_bundled: set[str] = set()

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        state = str(body["state"])
        qs = body["questions"]
        is_bun = len(qs) > 1
        if is_bun:
            seen_bundled.add(state)
            await asyncio.sleep(0.010)
            toks = 5 * 1104  # Expanded prompt token sum across all 5 questions
        elif state in seen_bundled:
            # Simulate APC hit on unsalted isolated call (unrealistically fast!)
            await asyncio.sleep(0.002)
            toks = 1104
        else:
            # ColdProbe busts APC -> true full prefill per isolated call (~8ms each -> ~40ms sum)
            await asyncio.sleep(0.008)
            toks = 1104
        ans = {}
        for qid, q in qs.items():
            if q["type"] == "noul":
                ans[qid] = {"type": "noul", "noul": 0.8}
            elif q["type"] == "choice":
                keys = list(q["criteria"].keys())
                ans[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}}
            else:
                n = len(q["criteria"])
                ans[qid] = {"type": "score", "score": 1.0, "probabilities": {str(i): 1.0 / n for i in range(n)}}
        return web.json_response({"model": body["model"], "answers": ans, "usage": {"input_tokens": toks, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        res = await run_exactness_gate(url, adapter, model="mock", workloads=("W1",), bundles_per_workload=2, stress_bundles=0)
        sf = res.state_forking[0]
        # Must NOT collapse to 1.0x: expected = 5520 / (5520 - 4 * 1024) = 5520 / 1424 ~= 3.876
        assert sf.theoretical_token_reduction == pytest.approx(5520.0 / (5520.0 - 4 * 1024.0), abs=0.01)
        assert sf.cold_state_forking_speedup is not None
        # efficiency_ratio must use cold_state_forking_speedup / theoretical_token_reduction
        assert sf.efficiency_ratio == pytest.approx(
            sf.cold_state_forking_speedup / sf.theoretical_token_reduction, abs=0.02
        )
        assert sf.measured_speedup < sf.cold_state_forking_speedup
    finally:
        await runner.cleanup()


def test_trial_grouping_tier_downgrade_and_csv_provenance_columns(tmp_path: Path):
    """_trial_group_key separates provenance dimensions, _aggregate_trials downgrades tier on failure, CSV logs provenance."""
    ok_t1 = _make_result(trial_id=1, tput=100.0).model_copy(
        update={
            "model": ModelSpec(id="jaredpalmer/kev-27b", precision="bf16", checkpoint_sha="sha-abc"),
            "engine": EngineSpec(name="flide-torchtpu", version="0.2.0", embedded_engine_version="0.2.3", adapter="systemone"),
            "workload": WorkloadSpec(
                id="W1-inline-triage",
                context_tokens=1024,
                questions_per_bundle=5,
                concurrency=4,
                trial_id=1,
                exact_tokenization=True,
                corpus_source="HuggingFaceFW/fineweb-edu:sample-10BT",
                corpus_revision="rev-corp",
            ),
        }
    )
    ok_t2 = ok_t1.model_copy(
        update={
            "workload": ok_t1.workload.model_copy(update={"trial_id": 2}),
            "gates": ok_t1.gates.model_copy(
                update={
                    "reliability_pass": True,
                    "exactness": ok_t1.gates.exactness.model_copy(update={"passed": False}),
                }
            ),
            "certification_tier": "experimental",
        }
    )
    # Different embedded_engine_version must NOT merge into the same trial group
    diff_emb = ok_t1.model_copy(
        update={"engine": ok_t1.engine.model_copy(update={"embedded_engine_version": "0.2.4"})}
    )

    agg = _aggregate_trials([ok_t1, ok_t2, diff_emb])
    assert len(agg) == 2
    merged = next(r for r in agg if r.engine.embedded_engine_version == "0.2.3")
    assert merged.gates.all_hard_gates_pass is False
    assert merged.gates.exactness is not None and merged.gates.exactness.passed is False
    assert merged.certification_tier == "experimental"

    csv_path = tmp_path / "prov.csv"
    write_summary_csv([ok_t1, diff_emb], csv_path)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["checkpoint_sha"] == "sha-abc"
    assert rows[0]["embedded_engine_version"] == "0.2.3"
    assert rows[0]["corpus_source"] == "HuggingFaceFW/fineweb-edu:sample-10BT"
    assert rows[0]["corpus_revision"] == "rev-corp"
    assert rows[0]["brier_formula"] == "symmetric_0_1"
    assert "suite_revision" in rows[0]


def test_cli_verify_reference_url_and_bench_verify_json(tmp_path: Path):
    """End-to-end CLI test for `verify --reference-url` (pass + negative control) and `bench --verify-json`."""
    import hashlib
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    def _make_handler(flip: bool):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                state = str(body.get("state", ""))
                ans = {}
                for qid, q in body["questions"].items():
                    h = hashlib.sha256(f"{state[:128]}||{q.get('instructions', '')}".encode()).digest()
                    p = 0.85 if (h[0] % 2 == 0) else 0.15
                    if flip:
                        p = 1.0 - p
                    if q["type"] == "noul":
                        ans[qid] = {"type": "noul", "noul": p}
                    elif q["type"] == "choice":
                        keys = list(q["criteria"].keys())
                        rem = (1.0 - p) / max(len(keys) - 1, 1)
                        ans[qid] = {
                            "type": "choice",
                            "choice": keys[0],
                            "probabilities": {k: (p if i == 0 else rem) for i, k in enumerate(keys)},
                            "confidence": p,
                        }
                    else:
                        n = len(q["criteria"])
                        rem = (1.0 - p) / max(n - 1, 1)
                        ans[qid] = {
                            "type": "score",
                            "score": 1.0,
                            "legend": {},
                            "probabilities": {str(i): (p if i == 0 else rem) for i in range(n)},
                            "confidence": p,
                        }
                payload = json.dumps({"model": body["model"], "answers": ans, "usage": {"input_tokens": 512, "output_tokens": 0}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        return Handler

    srv_cand = HTTPServer(("127.0.0.1", 0), _make_handler(flip=False))
    srv_ref_ok = HTTPServer(("127.0.0.1", 0), _make_handler(flip=False))
    srv_ref_bad = HTTPServer(("127.0.0.1", 0), _make_handler(flip=True))
    for s in (srv_cand, srv_ref_ok, srv_ref_bad):
        threading.Thread(target=s.serve_forever, daemon=True).start()

    url_cand = f"http://127.0.0.1:{srv_cand.server_address[1]}"
    url_ref_ok = f"http://127.0.0.1:{srv_ref_ok.server_address[1]}"
    url_ref_bad = f"http://127.0.0.1:{srv_ref_bad.server_address[1]}"
    try:
        out_ok = tmp_path / "verify_ok.json"
        rc_ok = cli_main([
            "verify",
            "--base-url", url_cand,
            "--reference-url", url_ref_ok,
            "--model", "mock-27b",
            "--precision", "bf16",
            "--tp", "4",
            "--dp", "1",
            "--workloads", "W1",
            "--bundles-per-workload", "1",
            "--stress-bundles", "0",
            "--calibration-suite", "builtin-triage-10",
            "--out", str(out_ok),
        ])
        assert rc_ok == 0
        rep_ok = json.loads(out_ok.read_text())
        assert rep_ok["reference_parity"]["passed"] is True
        assert rep_ok["reference_parity"]["max_tvd"] == 0.0
        assert rep_ok["calibration"]["brier_formula"] == "symmetric_0_1"

        # Negative controls: missing tp/dp/precision (no wildcard bypass), relaxed tvd_threshold,
        # and --require-certified fail-fast with non-S1MB verify report.
        out_missing_meta = tmp_path / "verify_missing_meta.json"
        rep_missing = json.loads(out_ok.read_text())
        rep_missing["metadata"]["tp"] = None
        out_missing_meta.write_text(json.dumps(rep_missing))
        assert cli_main([
            "bench", "--base-urls", url_cand, "--accelerator", "tpu-v6e",
            "--physical-chips", "4", "--tp", "4", "--dp", "1", "--precision", "bf16",
            "--engine", "flide-torchtpu", "--engine-version", "0.2.0",
            "--model", "mock-27b", "--workloads", "W1", "--conc-list", "1",
            "--verify-json", str(out_missing_meta), "--out-dir", str(tmp_path / "b_nometa"),
        ]) == 2

        out_loose_tvd = tmp_path / "verify_loose_tvd.json"
        rep_loose = json.loads(out_ok.read_text())
        rep_loose["exactness"]["tvd_threshold"] = 0.5
        out_loose_tvd.write_text(json.dumps(rep_loose))
        assert cli_main([
            "bench", "--base-urls", url_cand, "--accelerator", "tpu-v6e",
            "--physical-chips", "4", "--tp", "4", "--dp", "1", "--precision", "bf16",
            "--engine", "flide-torchtpu", "--engine-version", "0.2.0",
            "--model", "mock-27b", "--workloads", "W1", "--conc-list", "1",
            "--verify-json", str(out_loose_tvd), "--out-dir", str(tmp_path / "b_loose"),
        ]) == 2

        assert cli_main([
            "bench", "--base-urls", url_cand, "--accelerator", "tpu-v6e",
            "--physical-chips", "4", "--tp", "4", "--dp", "1", "--precision", "bf16",
            "--engine", "flide-torchtpu", "--engine-version", "0.2.0",
            "--model", "mock-27b", "--workloads", "W1", "--conc-list", "1",
            "--verify-json", str(out_ok), "--require-certified",
            "--out-dir", str(tmp_path / "b_reqcert"),
        ]) == 2

        out_bad = tmp_path / "verify_bad.json"
        rc_bad = cli_main([
            "verify",
            "--base-url", url_cand,
            "--reference-url", url_ref_bad,
            "--model", "mock-27b",
            "--workloads", "W1",
            "--bundles-per-workload", "1",
            "--stress-bundles", "0",
            "--calibration-suite", "builtin-triage-10",
            "--out", str(out_bad),
        ])
        assert rc_bad == 3
        rep_bad = json.loads(out_bad.read_text())
        assert rep_bad["reference_parity"]["passed"] is False
        assert rep_bad["reference_parity"]["top1_moved"] > 0

        # Embed verify_ok.json via --verify-json into bench without re-running Gate 1
        bench_dir = tmp_path / "bench_out"
        rc_bench = cli_main([
            "bench",
            "--base-urls", url_cand,
            "--accelerator", "tpu-v6e",
            "--physical-chips", "4",
            "--tp", "4",
            "--dp", "1",
            "--engine", "flide-torchtpu",
            "--engine-version", "0.2.0",
            "--embedded-engine-version", "0.2.3",
            "--model", "mock-27b",
            "--workloads", "W1",
            "--conc-list", "1",
            "--min-requests", "4",
            "--warmup-requests", "1",
            "--verify-json", str(out_ok),
            "--out-dir", str(bench_dir),
        ])
        assert rc_bench == 0
        loaded = load_results(bench_dir)
        assert len(loaded) == 1
        assert loaded[0].schema_version == "decisionx/v0.2"
        assert loaded[0].engine.embedded_engine_version == "0.2.3"
        assert loaded[0].gates.exactness is not None and loaded[0].gates.exactness.passed is True
    finally:
        for s in (srv_cand, srv_ref_ok, srv_ref_bad):
            s.shutdown()
            s.server_close()
