"""End-to-end offline tests for bench sweep, JSON validation, summary CSV, and precision-separated Pareto plots."""
from __future__ import annotations

import asyncio
from pathlib import Path
from aiohttp import web

from decisionx.adapters import SystemOneAdapter
from decisionx.bench import run_benchmark_sweep
from decisionx.plot import load_results, plot_pareto_charts, write_calibration_markdown, write_summary_csv
from decisionx.schema import EngineSpec, HardwareSpec, ModelSpec, ParallelismSpec
from decisionx.verify import run_calibration_eval, run_exactness_gate


async def _start_timed_mock(delay_sec: float):
    async def handle(request: web.Request) -> web.Response:
        await asyncio.sleep(delay_sec)
        body = await request.json()
        answers = {}
        for qid, q in body["questions"].items():
            if q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.75}
            elif q["type"] == "choice":
                keys = list(q["criteria"].keys())
                answers[qid] = {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}, "confidence": 1.0 / len(keys)}
            else:
                n = len(q["criteria"])
                answers[qid] = {"type": "score", "score": 1.0, "legend": {}, "probabilities": {str(i): 1.0 / n for i in range(n)}, "confidence": 1.0 / n}
        return web.json_response({"model": body["model"], "answers": answers, "usage": {"input_tokens": 512, "output_tokens": 0}})

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


async def test_end_to_end_bench_and_plot(tmp_path: Path):
    adapter = SystemOneAdapter()
    runner, url = await _start_timed_mock(delay_sec=0.005)
    try:
        ex = await run_exactness_gate(url, adapter, model="jaredpalmer/kev-27b", workloads=("W1",), bundles_per_workload=1, stress_bundles=1)
        cal = await run_calibration_eval(url, adapter, model="jaredpalmer/kev-27b", suite="builtin-triage-10")

        results_dir = tmp_path / "results"
        for tp, dp, chips in ((4, 1, 2.0), (1, 4, 2.0)):
            await run_benchmark_sweep(
                base_urls=[url],
                adapter=adapter,
                hardware=HardwareSpec(accelerator="tpu-v7x", physical_chips=chips, topology="2x2x1"),
                engine=EngineSpec(name="torchtpu-systemone", version="0.1.0", adapter="systemone"),
                model=ModelSpec(id="jaredpalmer/kev-27b", precision="bf16"),
                parallelism=ParallelismSpec(tp=tp, dp=dp),
                workloads=["W1", "W2"],
                conc_list=[1, dp],
                min_requests=8,
                warmup_requests=1,
                exactness_gate=ex,
                calibration=cal,
                out_dir=results_dir,
            )
    finally:
        await runner.cleanup()

    loaded = load_results(results_dir)
    assert len(loaded) >= 6
    assert all(r.gates.all_hard_gates_pass for r in loaded)
    assert ex.state_forking and ex.state_forking[0].measured_speedup > 0

    # Verify disjoint seeds across all (workload, conc) points within each (tp, dp) sweep
    tp1_seeds = [r.workload.seed for r in loaded if r.parallelism.tp == 1]
    assert len(tp1_seeds) == 4 and len(set(tp1_seeds)) == 4
    json_files = list(results_dir.glob("*.json"))
    assert all("kev-27b" in f.name for f in json_files)

    out_dir = tmp_path / "plots"
    write_summary_csv(loaded, out_dir / "summary.csv")
    write_calibration_markdown(loaded, out_dir / "CALIBRATION.md")
    charts = plot_pareto_charts(loaded, out_dir / "charts")

    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "CALIBRATION.md").exists()
    assert "State-Forking Efficiency" in (out_dir / "CALIBRATION.md").read_text()
    assert len(charts) == 4  # bar summary + pareto (light + dark) for (kev-27b, bf16)
    assert all(p.stat().st_size > 10_000 for p in charts)


async def test_skip_verify_cannot_bypass_hard_gates_and_open_loop_runs(tmp_path: Path):
    adapter = SystemOneAdapter()
    runner, url = await _start_timed_mock(delay_sec=0.002)
    try:
        # 1. Missing exactness gate (--skip-verify) MUST fail all_hard_gates_pass
        unverified_dir = tmp_path / "unverified"
        unv_res = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="nvidia-b200", physical_chips=1.0),
            engine=EngineSpec(name="flide", version="0.1.21", adapter="systemone"),
            model=ModelSpec(id="jaredpalmer/kev-27b", precision="bf16"),
            parallelism=ParallelismSpec(tp=1, dp=1),
            workloads=["W1"],
            arrival_rates_rps=[80.0],
            min_requests=8,
            warmup_requests=1,
            exactness_gate=None,
            out_dir=unverified_dir,
            export_raw_latencies=True,
        )
        assert len(unv_res) == 1
        assert unv_res[0].workload.mode == "open_loop"
        assert unv_res[0].workload.arrival_rate_rps == 80.0
        assert unv_res[0].metrics.raw_latencies_ms is not None
        assert len(unv_res[0].metrics.raw_latencies_ms) == 8
        assert unv_res[0].gates.all_hard_gates_pass is False
        assert unv_res[0].certification_tier == "experimental"
        # Default load_results MUST exclude unverified artifacts
        assert load_results(unverified_dir) == []
        assert len(load_results(unverified_dir, include_failed_gates=True)) == 1
    finally:
        await runner.cleanup()


def test_pareto_envelope_tail_clip_and_empty_inputs():
    from decisionx.plot import _clip_saturated_tail, _pareto_envelope

    assert _pareto_envelope([]) == []
    pts = [
        (100.0, 10.0, "p1"),
        (150.0, 25.0, "p2"),
        (160.0, 20.0, "dominated"),
        (200.0, 40.0, "peak"),
        (500.0, 40.2, "tail_queue"),  # > 1.25x latency of peak with <1.5% gain
    ]
    env = _pareto_envelope(pts)  # type: ignore[arg-type]
    assert [p[2] for p in env] == ["p1", "p2", "peak", "tail_queue"]
    clipped = _clip_saturated_tail(env, peak_ratio=0.985, max_latency_mult=1.20)
    assert [p[2] for p in clipped] == ["p1", "p2", "peak"]


def test_select_peak_throughput_prefers_closed_loop_over_open_loop():
    from types import SimpleNamespace
    from decisionx.plot import _select_peak_throughput

    closed_lo = SimpleNamespace(workload=SimpleNamespace(mode="closed_loop"), metrics=SimpleNamespace(decisions_per_sec_per_chip=120.0))
    closed_hi = SimpleNamespace(workload=SimpleNamespace(mode="closed_loop"), metrics=SimpleNamespace(decisions_per_sec_per_chip=173.4))
    open_overload = SimpleNamespace(workload=SimpleNamespace(mode="open_loop"), metrics=SimpleNamespace(decisions_per_sec_per_chip=221.6))

    assert _select_peak_throughput([closed_lo, closed_hi, open_overload]) is closed_hi
    assert _select_peak_throughput([open_overload]) is open_overload


async def test_http_500_fails_reliability_gate_and_seed_sequence_disjoint(tmp_path: Path):
    adapter = SystemOneAdapter()

    async def fail_handle(request: web.Request) -> web.Response:
        return web.Response(status=500, text="boom")

    app = web.Application()
    app.router.add_post("/v1/systemone", fail_handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        res = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="tpu-v7x", physical_chips=1.0),
            engine=EngineSpec(name="mock", version="0.1", adapter="systemone"),
            model=ModelSpec(id="mock-model", precision="bf16"),
            parallelism=ParallelismSpec(tp=2, dp=1),
            workloads=["W1"],
            conc_list=[1, 2],
            min_requests=4,
            warmup_requests=0,
            trials=2,
            out_dir=tmp_path,
        )
        assert len(res) == 4
        assert all(r.gates.reliability_pass is False for r in res)
        assert all(r.gates.all_hard_gates_pass is False for r in res)
        # All 4 (trial x conc) point seeds must be strictly distinct
        assert len({r.workload.seed for r in res}) == 4
    finally:
        await runner.cleanup()
