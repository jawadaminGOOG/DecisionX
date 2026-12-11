"""Tests for DecisionX v0.4 prefix-tree workloads (W4/W5/W6/W7), media payload support, and paired A/B verification."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path

from aiohttp import web
from PIL import Image
import pytest

from decisionx.adapters import SGLangDecisionsAdapter, SystemOneAdapter
from decisionx.adapters.base import CanonicalQuestion, DecisionBundle
from decisionx.bench import _round_to_group_unit, _run_closed_loop_point, run_benchmark_sweep
from decisionx.cli import _validate_verify_provenance, main as cli_main
from decisionx.schema import (
    CalibrationResult,
    EngineSpec,
    ExactnessGateResult,
    HardwareSpec,
    ModelSpec,
    PairedABVerifyResult,
    ParallelismSpec,
    WorkloadSpec,
)
from decisionx.verify import run_cross_endpoint_parity, run_exactness_gate, run_paired_ab_verify
from decisionx.workloads import (
    WORKLOAD_SUITES,
    WORKLOADS,
    PublicCorpusProvider,
    expand_workloads,
    generate_agent_loop_bundles,
    generate_multi_rubric_soak_bundles,
    generate_multimodal_gui_bundles,
    generate_shared_rubric_burst_bundles,
    generate_workload_bundles,
    resolve_workload,
)


def _mock_prob(state: str, instructions: str, media: list | None = None) -> float:
    media_sig = ""
    if media:
        media_sig = "|".join(hashlib.sha256(str(m.get("data", "")).encode()).hexdigest()[:16] for m in media)
    h = hashlib.sha256(f"{state[:512]}||{media_sig}||{instructions}".encode()).digest()
    return 0.15 + 0.70 * (int.from_bytes(h[:4], "big") / 0xFFFFFFFF)


async def _start_ab_mock_server(
    *,
    prob_bias: float = 0.0,
    flip_top1: bool = False,
    delay_sec: float = 0.0,
    first_delay_sec: float = 0.0,
    ignore_media: bool = False,
    received_payloads: list[dict] | None = None,
):
    """Local aiohttp mock /v1/systemone server for paired A/B and benchmark tests."""
    call_count = 0

    async def handle(request: web.Request) -> web.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1 and first_delay_sec > 0:
            await asyncio.sleep(first_delay_sec)
        elif delay_sec > 0:
            await asyncio.sleep(delay_sec)
        body = await request.json()
        if received_payloads is not None:
            received_payloads.append(body)
        state = str(body.get("state", ""))
        media = None if ignore_media else body.get("media")
        questions = body.get("questions", {})
        answers = {}
        for qid, q in questions.items():
            qtype = q["type"]
            instr = q.get("instructions", "")
            p = _mock_prob(state, instr, media=media)
            if flip_top1:
                p = 1.0 - p
            p = min(0.999, max(0.001, p + prob_bias))

            if qtype == "noul":
                answers[qid] = {"type": "noul", "noul": p}
            elif qtype == "choice":
                keys = list(q["criteria"].keys())
                rem = (1.0 - p) / max(len(keys) - 1, 1)
                probs = {k: (p if i == 0 else rem) for i, k in enumerate(keys)}
                if flip_top1 and len(keys) >= 2:
                    probs = {k: (p if i == 1 else rem) for i, k in enumerate(keys)}
                top_k = max(probs.items(), key=lambda kv: kv[1])[0]
                answers[qid] = {
                    "type": "choice",
                    "choice": top_k,
                    "probabilities": probs,
                    "confidence": probs[top_k],
                }
            else:
                n = len(q["criteria"])
                rem = (1.0 - p) / max(n - 1, 1)
                probs = {str(i): (p if i == 0 else rem) for i in range(n)}
                answers[qid] = {
                    "type": "score",
                    "score": 1.0,
                    "legend": {},
                    "probabilities": probs,
                    "confidence": max(probs.values()),
                }

        return web.json_response(
            {
                "model": body.get("model", "mock"),
                "answers": answers,
                "usage": {"input_tokens": 256, "output_tokens": 0},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/systemone", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_w4_w5_w6_definitions_and_aliases():
    for alias in ("w4", "W4", "shared-rubric-burst", "W4-shared-rubric-burst"):
        w4 = resolve_workload(alias)
        assert w4.workload_id == "W4-shared-rubric-burst"
        assert w4.short_name == "W4"
        assert w4.context_tokens == 5120
        assert w4.shared_prefix_tokens == 4096
        assert (w4.num_questions, w4.noul_count, w4.choice_count, w4.score_count) == (5, 3, 2, 0)

    for alias in ("w5", "W5", "agent-loop-edits", "W5-agent-loop-edits"):
        w5 = resolve_workload(alias)
        assert w5.workload_id == "W5-agent-loop-edits"
        assert w5.short_name == "W5"
        assert w5.context_tokens == 4096
        assert (w5.num_questions, w5.noul_count, w5.choice_count, w5.score_count) == (5, 3, 2, 0)

    for alias in ("w6", "W6", "multimodal-gui-agent", "W6-multimodal-gui-agent"):
        w6 = resolve_workload(alias)
        assert w6.workload_id == "W6-multimodal-gui-agent"
        assert w6.short_name == "W6"
        assert (w6.num_questions, w6.noul_count, w6.choice_count, w6.score_count) == (5, 3, 2, 0)

    # Full backward compatibility with W1-W3
    assert set(WORKLOADS.keys()) >= {
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W6-multimodal-gui-agent",
    }


def test_w4_shared_rubric_burst_deterministic_and_byte_identical_prefix():
    g1 = generate_shared_rubric_burst_bundles(num_groups=2, group_size=8, seed=123)
    g2 = generate_shared_rubric_burst_bundles(num_groups=2, group_size=8, seed=123)
    assert len(g1) == 16
    assert [b.context for b in g1] == [b.context for b in g2]
    assert [b.bundle_id for b in g1] == [b.bundle_id for b in g2]

    group0 = g1[:8]
    group1 = g1[8:]
    prefix_len_0 = group0[0].metadata["rubric_prefix_chars"]
    prefix_0 = group0[0].context[:prefix_len_0]
    assert prefix_len_0 > 10_000  # ~4096 tokens of prose

    # All 8 siblings in group0 share byte-for-byte identical rubric prefix and distinct tails
    for b in group0:
        assert b.metadata["group_id"] == "w4_g0000"
        assert b.metadata["shared_prefix_tokens"] == 4096
        assert b.context[:prefix_len_0] == prefix_0
        assert len(b.questions) == 5
        assert b.media is None
    tails_0 = {b.context[prefix_len_0:] for b in group0}
    assert len(tails_0) == 8

    # Distinct rubric prefix between group0 and group1
    prefix_len_1 = group1[0].metadata["rubric_prefix_chars"]
    prefix_1 = group1[0].context[:prefix_len_1]
    assert prefix_0 != prefix_1
    assert all(b.context[:prefix_len_1] == prefix_1 for b in group1)

    # generate_workload_bundles("W4", ...) delegates to burst generator
    via_gen = generate_workload_bundles("W4", num_requests=8, seed=123)
    assert [b.context for b in via_gen] == [b.context for b in group0]


def test_w5_agent_loop_growth_non_aligned_edits_and_sibling_probes():
    t1 = generate_agent_loop_bundles(num_trajectories=1, steps=8, seed=99)
    t2 = generate_agent_loop_bundles(num_trajectories=1, steps=8, seed=99)
    assert [b.context for b in t1] == [b.context for b in t2]
    assert len(t1) == 12  # 8 growing steps + 2 non-aligned edits + 2 sibling probes

    # Ordered turn indices & consistent trajectory_id
    assert [b.metadata["turn_idx"] for b in t1] == list(range(len(t1)))
    assert {b.metadata["trajectory_id"] for b in t1} == {"w5_traj_0000"}

    grow_turns = [b for b in t1 if b.metadata["turn_kind"] == "grow"]
    edit_turns = [b for b in t1 if b.metadata["turn_kind"] == "mid_doc_edit"]
    probe_turns = [b for b in t1 if b.metadata["turn_kind"] == "sibling_probe"]

    assert len(grow_turns) == 8
    assert len(edit_turns) == 2
    assert len(probe_turns) == 2

    # Growing token counts 4096 -> 7680 (+512/step), with final sibling probe reaching 8192
    assert [b.metadata["context_tokens"] for b in grow_turns] == [4096 + 512 * i for i in range(8)]
    assert probe_turns[-1].metadata["context_tokens"] == 8192
    for prev, nxt in zip(grow_turns, grow_turns[1:]):
        assert nxt.context.startswith(prev.context)

    # Non-64-aligned mid-document edits preserve byte prefix up to edit site and diverge there
    by_turn = {b.metadata["turn_idx"]: b for b in t1}
    for eb in edit_turns:
        off = eb.metadata["edit_offset"]
        c_off = eb.metadata["edit_char_offset"]
        base_b = by_turn[eb.metadata["base_turn_idx"]]
        assert isinstance(off, int)
        assert off > 0
        assert off % 64 != 0
        assert c_off > 0
        assert eb.context[:c_off] == base_b.context[:c_off]
        assert eb.context[c_off:] != base_b.context[c_off:]

    # Sibling probes share their parent's exact prefix and diverge from the next grow step
    probe_a = probe_turns[0]
    parent_a = by_turn[probe_a.metadata["parent_turn_idx"]]
    assert probe_a.context.startswith(parent_a.context)
    next_grow_after_parent = next(
        b for b in grow_turns if b.metadata["turn_idx"] > parent_a.metadata["turn_idx"]
    )
    assert next_grow_after_parent.context.startswith(parent_a.context)
    assert probe_a.context != next_grow_after_parent.context

    # generate_workload_bundles("W5", num_requests=8) already covers grow + edits + probe
    sub = generate_workload_bundles("W5", num_requests=8, seed=99)
    assert any(b.metadata["edit_offset"] is not None for b in sub)
    assert any(b.metadata["turn_kind"] == "sibling_probe" for b in sub)


def test_w6_multimodal_gui_offline_png_and_adapter_serialization():
    m1 = generate_multimodal_gui_bundles(num_groups=1, seed=77)
    m2 = generate_multimodal_gui_bundles(num_groups=1, seed=77)
    assert len(m1) == 8
    assert [b.context for b in m1] == [b.context for b in m2]
    assert [b.media for b in m1] == [b.media for b in m2]

    # Every bundle has <image:1>, non-empty media, and canonical data:image/png;base64,... URIs
    for b in m1:
        assert "<image:1>" in b.context
        assert b.media is not None and len(b.media) >= 1
        for item in b.media:
            assert set(item.keys()) == {"type", "data"}
            assert item["type"] == "image"
            assert "mime_type" not in item
            assert isinstance(item["data"], str)
            assert item["data"].startswith("data:image/png;base64,")
            b64_payload = item["data"].split(",", 1)[1]
            raw = base64.b64decode(b64_payload)
            assert raw.startswith(b"\x89PNG\r\n\x1a\n")
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == "PNG"
                assert im.size == (64, 64)

    # 1. Shared screenshot audits share identical PNG bytes
    shared = [b for b in m1 if b.metadata["scenario"] == "shared_screenshot_audit"]
    assert len(shared) == 2
    assert shared[0].media == shared[1].media
    assert shared[0].context != shared[1].context

    # 2. Distinct screenshots with byte-identical prompt text
    distinct = [b for b in m1 if b.metadata["scenario"] == "distinct_screenshot_same_text"]
    assert len(distinct) == 2
    assert distinct[0].context == distinct[1].context
    assert distinct[0].media[0]["data"] != distinct[1].media[0]["data"]

    # 3. Multi-turn GUI agent sequence shares earlier screenshots and text verbatim
    seq = [b for b in m1 if b.metadata["scenario"] == "multi_turn_gui_sequence"]
    assert len(seq) == 4
    for idx in range(1, len(seq)):
        assert seq[idx].context.startswith(seq[idx - 1].context)
        assert seq[idx].media[:idx] == seq[idx - 1].media
        assert f"<image:{idx + 1}>" in seq[idx].context

    # SystemOneAdapter includes "media" when present and omits it when None
    adapter = SystemOneAdapter()
    payload_mm = adapter.build_payload("mock-vlm", m1[0])
    assert "media" in payload_mm
    assert payload_mm["media"] == m1[0].media

    text_only_bundle = DecisionBundle(
        bundle_id="text_only",
        context="plain text",
        questions=[CanonicalQuestion("q1", "noul", "Is this text only?")],
    )
    payload_txt = adapter.build_payload("mock-llm", text_only_bundle)
    assert "media" not in payload_txt
    assert set(payload_txt.keys()) == {"model", "state", "questions"}


def test_schema_v04_workload_spec_and_paired_ab_model():
    for wid in ("W4-shared-rubric-burst", "W5-agent-loop-edits", "W6-multimodal-gui-agent"):
        ws = WorkloadSpec(id=wid, context_tokens=4096, questions_per_bundle=5, concurrency=8)
        assert ws.id == wid

    res = PairedABVerifyResult(
        mode="fp32_exact",
        workloads=["W4-shared-rubric-burst", "W5-agent-loop-edits", "W6-multimodal-gui-agent"],
        num_bundles_checked=24,
        num_questions_checked=120,
        max_tvd=0.0,
        mean_tvd=0.0,
        top1_moved_count=0,
        baseline_mean_ms=42.5,
        candidate_mean_ms=21.25,
        speedup=2.0,
        latency_regression_pct=-50.0,
        passed=True,
    )
    assert res.failure_reasons == []
    dumped = res.model_dump()
    assert PairedABVerifyResult.model_validate(dumped) == res


async def test_paired_ab_fp32_exact_pass_and_fail():
    adapter = SystemOneAdapter()
    r_base, url_base = await _start_ab_mock_server(prob_bias=0.0)
    r_exact, url_exact = await _start_ab_mock_server(prob_bias=0.0)
    r_drift, url_drift = await _start_ab_mock_server(prob_bias=5e-4)
    r_nomedia, url_nomedia = await _start_ab_mock_server(prob_bias=0.0, ignore_media=True)
    try:
        # Exact match across W4, W5, W6 -> PASS
        ok = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_exact,
            adapter=adapter,
            model="mock-27b",
            mode="fp32_exact",
            workloads=("W4", "W5", "W6"),
            bundles_per_workload=4,
        )
        assert ok.passed is True
        assert ok.max_tvd == 0.0
        assert ok.top1_moved_count == 0
        assert ok.num_bundles_checked == 12
        assert ok.num_questions_checked == 60
        assert ok.failure_reasons == []

        # Tiny drift > 1e-5 -> FAIL in fp32_exact
        bad = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_drift,
            adapter=adapter,
            model="mock-27b",
            mode="fp32_exact",
            workloads=("W4",),
            bundles_per_workload=2,
        )
        assert bad.passed is False
        assert bad.max_tvd > 1e-5
        assert any("fp32_exact" in msg for msg in bad.failure_reasons)

        # Candidate ignoring media fails on W6 distinct-screenshot same-text bundles
        bad_mm = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_nomedia,
            adapter=adapter,
            model="mock-27b",
            mode="fp32_exact",
            workloads=("W6",),
            bundles_per_workload=4,
        )
        assert bad_mm.passed is False
        assert bad_mm.max_tvd > 0.01
    finally:
        await r_base.cleanup()
        await r_exact.cleanup()
        await r_drift.cleanup()
        await r_nomedia.cleanup()


async def test_paired_ab_bf16_opt_in_pass_and_fail():
    adapter = SystemOneAdapter()
    r_base, url_base = await _start_ab_mock_server(prob_bias=0.0)
    r_small, url_small = await _start_ab_mock_server(prob_bias=0.002)
    r_mean_bad, url_mean_bad = await _start_ab_mock_server(prob_bias=0.008)
    r_max_bad, url_max_bad = await _start_ab_mock_server(prob_bias=0.025)
    r_flip, url_flip = await _start_ab_mock_server(flip_top1=True)
    try:
        # Small BF16 noise within Gate 1 bounds (max_tvd < 0.02, mean_tvd < 0.005) -> PASS
        res_pass = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_small,
            adapter=adapter,
            model="mock-27b",
            mode="bf16_opt_in",
            workloads=("W1", "W4"),
            bundles_per_workload=2,
        )
        assert res_pass.passed is True
        assert 0.0 < res_pass.max_tvd < 0.02
        assert 0.0 < res_pass.mean_tvd < 0.005

        # Mean TVD >= 0.005 -> FAIL
        res_mean_fail = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_mean_bad,
            adapter=adapter,
            model="mock-27b",
            mode="bf16_opt_in",
            workloads=("W1",),
            bundles_per_workload=2,
        )
        assert res_mean_fail.passed is False
        assert any("mean_tvd" in msg for msg in res_mean_fail.failure_reasons)

        # Max TVD >= 0.02 -> FAIL
        res_max_fail = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_max_bad,
            adapter=adapter,
            model="mock-27b",
            mode="bf16_opt_in",
            workloads=("W1",),
            bundles_per_workload=2,
        )
        assert res_max_fail.passed is False
        assert any("max_tvd" in msg for msg in res_max_fail.failure_reasons)

        # Top-1 flip -> FAIL
        res_flip_fail = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_flip,
            adapter=adapter,
            model="mock-27b",
            mode="bf16_opt_in",
            workloads=("W1",),
            bundles_per_workload=2,
        )
        assert res_flip_fail.passed is False
        assert res_flip_fail.top1_moved_count > 0
    finally:
        await r_base.cleanup()
        await r_small.cleanup()
        await r_mean_bad.cleanup()
        await r_max_bad.cleanup()
        await r_flip.cleanup()


async def test_paired_ab_default_parity_latency_gate_pass_and_fail():
    adapter = SystemOneAdapter()
    r_base, url_base = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.015)
    r_fast, url_fast = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.010)
    r_slow, url_slow = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.030)
    try:
        # Exact + faster candidate -> PASS
        res_pass = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_fast,
            adapter=adapter,
            model="mock-27b",
            mode="default_parity",
            workloads=("W1",),
            bundles_per_workload=4,
            max_latency_regression_pct=2.0,
        )
        assert res_pass.passed is True
        assert res_pass.max_tvd == 0.0
        assert res_pass.latency_regression_pct <= 2.0
        assert res_pass.speedup > 1.0

        # Exact + clearly slower candidate (~100% slower > 2.0%) -> FAIL
        res_fail = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_slow,
            adapter=adapter,
            model="mock-27b",
            mode="default_parity",
            workloads=("W1",),
            bundles_per_workload=4,
            max_latency_regression_pct=2.0,
        )
        assert res_fail.passed is False
        assert res_fail.max_tvd == 0.0
        assert res_fail.latency_regression_pct > 2.0
        assert any("latency_regression_pct" in msg for msg in res_fail.failure_reasons)
    finally:
        await r_base.cleanup()
        await r_fast.cleanup()
        await r_slow.cleanup()


async def test_exactness_gate_and_bench_sweep_on_w4_w5_w6(tmp_path: Path):
    adapter = SystemOneAdapter()
    payloads: list[dict] = []
    runner, url = await _start_ab_mock_server(prob_bias=0.0, received_payloads=payloads)
    try:
        # Gate 1 exactness preserves media on W6 isolated Q=1 calls -> TVD == 0.0
        ex = await run_exactness_gate(
            url,
            adapter,
            model="mock-vlm",
            workloads=("W4", "W5", "W6"),
            bundles_per_workload=2,
            stress_bundles=0,
            measure_cold_forking=False,
        )
        assert ex.passed is True
        assert ex.max_tvd == 0.0
        assert any("media" in p for p in payloads)

        # Bench sweep cleanly executes W4, W5, W6 and writes valid DecisionXResult artifacts
        results = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="nvidia-b200", physical_chips=1.0),
            engine=EngineSpec(name="flide", version="0.4.0", adapter="systemone"),
            model=ModelSpec(id="mock-vlm", precision="bf16"),
            parallelism=ParallelismSpec(tp=1, dp=1),
            workloads=["W4", "W5", "W6"],
            conc_list=[2],
            min_requests=4,
            warmup_requests=1,
            exactness_gate=ex,
            out_dir=tmp_path / "bench_out",
        )
        assert len(results) == 3
        assert {r.workload.id for r in results} == {
            "W4-shared-rubric-burst",
            "W5-agent-loop-edits",
            "W6-multimodal-gui-agent",
        }
        assert all(r.gates.all_hard_gates_pass for r in results)
    finally:
        await runner.cleanup()


def test_cli_verify_compare_url_modes(tmp_path: Path):
    """Test `decisionx verify --compare-url --compare-mode` pass/fail exit codes and JSON report."""

    async def _run_in_thread_loop():
        r_base, url_base = await _start_ab_mock_server(prob_bias=0.0)
        r_ok, url_ok = await _start_ab_mock_server(prob_bias=0.0)
        r_bad, url_bad = await _start_ab_mock_server(prob_bias=0.001)
        return r_base, url_base, r_ok, url_ok, r_bad, url_bad

    # Run mock servers in a background thread so cli_main's asyncio.run() has its own clean event loop
    import threading

    loop = asyncio.new_event_loop()
    ready = threading.Event()
    state: dict = {}

    def _bg():
        asyncio.set_event_loop(loop)
        state["servers"] = loop.run_until_complete(_run_in_thread_loop())
        ready.set()
        loop.run_forever()

    th = threading.Thread(target=_bg, daemon=True)
    th.start()
    ready.wait(timeout=10)
    r_base, url_base, r_ok, url_ok, r_bad, url_bad = state["servers"]

    try:
        out_ok = tmp_path / "verify_ok.json"
        rc_ok = cli_main(
            [
                "verify",
                "--base-url",
                url_base,
                "--compare-url",
                url_ok,
                "--compare-mode",
                "fp32_exact",
                "--model",
                "mock-27b",
                "--workloads",
                "W4,W6",
                "--bundles-per-workload",
                "2",
                "--stress-bundles",
                "0",
                "--out",
                str(out_ok),
            ]
        )
        assert rc_ok == 0
        rep_ok = json.loads(out_ok.read_text())
        assert rep_ok["paired_ab"]["passed"] is True
        assert rep_ok["paired_ab"]["mode"] == "fp32_exact"
        assert rep_ok["metadata"]["compare_url"] == url_ok
        assert rep_ok["metadata"]["compare_mode"] == "fp32_exact"

        out_bad = tmp_path / "verify_bad.json"
        rc_bad = cli_main(
            [
                "verify",
                "--base-url",
                url_base,
                "--compare-url",
                url_bad,
                "--compare-mode",
                "fp32_exact",
                "--model",
                "mock-27b",
                "--workloads",
                "W4",
                "--bundles-per-workload",
                "2",
                "--stress-bundles",
                "0",
                "--out",
                str(out_bad),
            ]
        )
        assert rc_bad == 3
        rep_bad = json.loads(out_bad.read_text())
        assert rep_bad["paired_ab"]["passed"] is False
    finally:
        async def _shutdown():
            await r_base.cleanup()
            await r_ok.cleanup()
            await r_bad.cleanup()

        fut = asyncio.run_coroutine_threadsafe(_shutdown(), loop)
        fut.result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        th.join(timeout=10)
        loop.close()


# ---------------------------------------------------------------------------
# Review Gate A regression tests
# ---------------------------------------------------------------------------


async def test_paired_ab_warmup_excludes_cold_compile_spike():
    """Untimed warmup_per_workload=1 absorbs cold-compile spikes without affecting TVD coverage."""
    adapter = SystemOneAdapter()
    r_base, url_base = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.020)
    r_cold_warmed, url_cold_warmed = await _start_ab_mock_server(
        prob_bias=0.0, delay_sec=0.018, first_delay_sec=0.160
    )
    r_cold_unwarmed, url_cold_unwarmed = await _start_ab_mock_server(
        prob_bias=0.0, delay_sec=0.018, first_delay_sec=0.160
    )
    try:
        # Default warmup_per_workload=1 absorbs the 160ms cold-compile spike -> default_parity PASS
        res_warmed = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_cold_warmed,
            adapter=adapter,
            model="mock-27b",
            mode="default_parity",
            workloads=("W1",),
            bundles_per_workload=4,
            max_latency_regression_pct=2.0,
        )
        assert res_warmed.passed is True
        assert res_warmed.max_tvd == 0.0
        assert res_warmed.num_bundles_checked == 4
        assert res_warmed.num_questions_checked == 20
        assert res_warmed.latency_regression_pct <= 2.0

        # With warmup_per_workload=0, the 160ms spike lands in timed samples -> default_parity FAIL
        res_unwarmed = await run_paired_ab_verify(
            baseline_url=url_base,
            candidate_url=url_cold_unwarmed,
            adapter=adapter,
            model="mock-27b",
            mode="default_parity",
            workloads=("W1",),
            bundles_per_workload=4,
            max_latency_regression_pct=2.0,
            warmup_per_workload=0,
        )
        assert res_unwarmed.passed is False
        assert res_unwarmed.latency_regression_pct > 2.0
        assert any("latency_regression_pct" in msg for msg in res_unwarmed.failure_reasons)
    finally:
        await r_base.cleanup()
        await r_cold_warmed.cleanup()
        await r_cold_unwarmed.cleanup()


async def test_paired_ab_rejects_zero_bundles_per_workload():
    adapter = SystemOneAdapter()
    with pytest.raises(ValueError, match="bundles_per_workload must be >= 1"):
        await run_paired_ab_verify(
            baseline_url="http://127.0.0.1:1",
            candidate_url="http://127.0.0.1:2",
            adapter=adapter,
            model="mock-27b",
            workloads=("W1",),
            bundles_per_workload=0,
        )
    with pytest.raises(ValueError, match="warmup_per_workload must be >= 0"):
        await run_paired_ab_verify(
            baseline_url="http://127.0.0.1:1",
            candidate_url="http://127.0.0.1:2",
            adapter=adapter,
            model="mock-27b",
            workloads=("W1",),
            bundles_per_workload=1,
            warmup_per_workload=-1,
        )


def test_w5_probe_b_parent_turn_idx_across_step_counts():
    """probe_b must always point to the final unedited grow turn for steps in (1, 2, 3, 5, 8)."""
    for steps in (1, 2, 3, 5, 8):
        bundles = generate_agent_loop_bundles(num_trajectories=1, steps=steps, seed=42)
        by_turn = {b.metadata["turn_idx"]: b for b in bundles}
        probe_b = next(b for b in bundles if b.bundle_id.endswith("_probe_b"))
        parent = by_turn[probe_b.metadata["parent_turn_idx"]]
        assert parent.metadata["turn_kind"] == "grow", f"steps={steps}: expected grow parent, got {parent.metadata}"
        assert parent.metadata["step_idx"] == steps - 1
        assert probe_b.context.startswith(parent.context)


def test_w5_non_64_aligned_offsets_and_metadata_fidelity():
    """W5 edits must avoid 64-aligned byte/char/token offsets across seeds and record actual_tok_off."""
    for seed in (7, 21, 33, 42, 99):
        bundles = generate_agent_loop_bundles(num_trajectories=2, steps=8, seed=seed)
        by_turn = {(b.metadata["trajectory_id"], b.metadata["turn_idx"]): b for b in bundles}
        edit_turns = [b for b in bundles if b.metadata["turn_kind"] == "mid_doc_edit"]
        assert len(edit_turns) == 4
        for eb in edit_turns:
            c_off = eb.metadata["edit_char_offset"]
            tok_off = eb.metadata["edit_offset"]
            base_b = by_turn[(eb.metadata["trajectory_id"], eb.metadata["base_turn_idx"])]
            byte_off = len(base_b.context[:c_off].encode("utf-8"))
            assert c_off > 0 and c_off % 64 != 0, f"seed={seed}: c_off={c_off} is 64-aligned"
            assert byte_off > 0 and byte_off % 64 != 0, f"seed={seed}: byte_off={byte_off} is 64-aligned"
            assert tok_off > 0 and tok_off % 64 != 0, f"seed={seed}: tok_off={tok_off} is 64-aligned"
            assert eb.context[:c_off] == base_b.context[:c_off]
            assert eb.context[c_off:] != base_b.context[c_off:]

    # Also verify exact-tokenizer path preserves actual token offset in metadata["edit_offset"]
    provider = PublicCorpusProvider()
    provider._encode = lambda s: [ord(ch) for ch in s]
    provider._decode = lambda ids: "".join(chr(i) for i in ids)
    tok_bundles = generate_agent_loop_bundles(
        num_trajectories=1, steps=4, seed=7, corpus=provider, base_tokens=600, step_tokens=128
    )
    tok_by_turn = {b.metadata["turn_idx"]: b for b in tok_bundles}
    for eb in (b for b in tok_bundles if b.metadata["turn_kind"] == "mid_doc_edit"):
        c_off = eb.metadata["edit_char_offset"]
        tok_off = eb.metadata["edit_offset"]
        base_b = tok_by_turn[eb.metadata["base_turn_idx"]]
        assert tok_off == len(provider._encode(base_b.context[:c_off]))
        assert tok_off % 64 != 0
        assert c_off % 64 != 0


def test_sglang_decisions_adapter_rejects_multimodal_media():
    adapter = SGLangDecisionsAdapter()
    w6_bundle = generate_multimodal_gui_bundles(num_groups=1, seed=42)[0]
    assert w6_bundle.media is not None
    with pytest.raises(
        ValueError,
        match=r"SGLangDecisionsAdapter does not support multimodal bundles \(bundle\.media is set\)",
    ):
        adapter.build_payload("mock-vlm", w6_bundle)

    # Text-only bundle still succeeds
    text_bundle = DecisionBundle(
        bundle_id="text_only",
        context="plain text",
        questions=[CanonicalQuestion("q1", "noul", "Is this text only?")],
    )
    payload = adapter.build_payload("mock-llm", text_bundle)
    assert payload["model"] == "mock-llm"
    assert payload["input"] == "plain text"


def test_bench_group_rounding_and_small_min_requests():
    assert _round_to_group_unit(10, "W4-shared-rubric-burst", min_requests=10) == 16
    assert _round_to_group_unit(32, "W5-agent-loop-edits", min_requests=32) == 36
    assert _round_to_group_unit(10, "W6-multimodal-gui-agent", min_requests=10) == 16
    # Preserves small min_requests when below one natural group
    assert _round_to_group_unit(4, "W4-shared-rubric-burst", min_requests=2) == 4
    assert _round_to_group_unit(8, "W5-agent-loop-edits", min_requests=4) == 8
    assert _round_to_group_unit(4, "W6-multimodal-gui-agent", min_requests=2) == 4
    # Unstructured workloads unchanged
    assert _round_to_group_unit(10, "W1-inline-triage", min_requests=10) == 10


def test_bench_verify_json_preserves_failed_paired_ab(tmp_path: Path):
    """`decisionx bench --verify-json` must preserve paired_ab and fail certification when paired_ab failed."""
    import threading

    ex = ExactnessGateResult(
        num_bundles_checked=4,
        num_questions_checked=20,
        max_tvd=0.0,
        mean_tvd=0.0,
        max_abs_diff=0.0,
        replicas_checked=1,
        passed=True,
    )
    cal = CalibrationResult(
        suite="hotchpotch/S1MB-english-v1",
        num_cases=100,
        accuracy=0.92,
        brier_score=0.06,
        ece=0.02,
    )
    failed_pab = PairedABVerifyResult(
        mode="fp32_exact",
        workloads=["W4-shared-rubric-burst"],
        num_bundles_checked=4,
        num_questions_checked=20,
        max_tvd=0.005,
        mean_tvd=0.002,
        top1_moved_count=0,
        baseline_mean_ms=10.0,
        candidate_mean_ms=10.0,
        speedup=1.0,
        latency_regression_pct=0.0,
        passed=False,
        failure_reasons=["max_tvd=0.00500000 exceeds fp32_exact threshold 1e-05."],
    )
    verify_path = tmp_path / "verify_failed_pab.json"
    verify_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "model": "mock-27b",
                    "adapter": "systemone",
                    "workloads": ["W4-shared-rubric-burst"],
                    "tp": 1,
                    "dp": 1,
                    "precision": "bf16",
                },
                "exactness": ex.model_dump(),
                "calibration": cal.model_dump(),
                "paired_ab": failed_pab.model_dump(),
            },
            indent=2,
        )
    )

    # 1. --require-certified must reject immediately (exit code 2) due to failed paired_ab
    rc_cert = cli_main(
        [
            "bench",
            "--base-urls",
            "http://127.0.0.1:1",
            "--accelerator",
            "nvidia-b200",
            "--physical-chips",
            "1",
            "--engine",
            "flide",
            "--model",
            "mock-27b",
            "--precision",
            "bf16",
            "--tp",
            "1",
            "--dp",
            "1",
            "--workloads",
            "W4",
            "--conc-list",
            "1",
            "--min-requests",
            "2",
            "--warmup-requests",
            "0",
            "--verify-json",
            str(verify_path),
            "--require-certified",
            "--out-dir",
            str(tmp_path / "out_cert"),
        ]
    )
    assert rc_cert == 2

    # 2. Without --require-certified, bench embeds failed paired_ab, marks experimental, and exits 3
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    state: dict = {}

    def _bg():
        asyncio.set_event_loop(loop)
        state["server"] = loop.run_until_complete(_start_ab_mock_server(prob_bias=0.0))
        ready.set()
        loop.run_forever()

    th = threading.Thread(target=_bg, daemon=True)
    th.start()
    ready.wait(timeout=10)
    runner, url = state["server"]
    try:
        out_dir = tmp_path / "out_bench"
        rc_bench = cli_main(
            [
                "bench",
                "--base-urls",
                url,
                "--accelerator",
                "nvidia-b200",
                "--physical-chips",
                "1",
                "--engine",
                "flide",
                "--model",
                "mock-27b",
                "--precision",
                "bf16",
                "--tp",
                "1",
                "--dp",
                "1",
                "--workloads",
                "W4",
                "--conc-list",
                "1",
                "--min-requests",
                "2",
                "--warmup-requests",
                "0",
                "--verify-json",
                str(verify_path),
                "--out-dir",
                str(out_dir),
            ]
        )
        assert rc_bench == 3
        files = list(out_dir.glob("*.json"))
        assert len(files) == 1
        artifact = json.loads(files[0].read_text())
        assert artifact["certification_tier"] == "experimental"
        assert artifact["gates"]["paired_ab"] is not None
        assert artifact["gates"]["paired_ab"]["passed"] is False
    finally:
        fut = asyncio.run_coroutine_threadsafe(runner.cleanup(), loop)
        fut.result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        th.join(timeout=10)
        loop.close()


# ---------------------------------------------------------------------------
# W7 multi-rubric cache-pressure soak tests
# ---------------------------------------------------------------------------


def test_w7_definition_aliases_schema_and_rounding():
    for alias in ("w7", "W7", "multi-rubric-soak", "W7-multi-rubric-soak"):
        w7 = resolve_workload(alias)
        assert w7.workload_id == "W7-multi-rubric-soak"
        assert w7.short_name == "W7"
        assert len(w7.display_name) <= 54
        assert w7.context_tokens == 7296
        assert w7.shared_prefix_tokens == 6912
        assert (w7.num_questions, w7.noul_count, w7.choice_count, w7.score_count) == (5, 3, 2, 0)

    with pytest.raises(ValueError, match=r"W1\.\.W7"):
        resolve_workload("W99-nonexistent")

    ws = WorkloadSpec(id="W7-multi-rubric-soak", context_tokens=7296, questions_per_bundle=5, concurrency=8)
    assert WorkloadSpec.model_validate(ws.model_dump()) == ws

    assert _round_to_group_unit(10, "W7-multi-rubric-soak", min_requests=10) == 16
    assert _round_to_group_unit(4, "W7-multi-rubric-soak", min_requests=2) == 4


def test_w7_round_robin_reuses_rubrics_with_unique_tails_and_start_burst_continuity():
    assert generate_multi_rubric_soak_bundles(num_rubrics=4, num_bursts=0, burst_size=2) == []

    b1 = generate_multi_rubric_soak_bundles(
        num_rubrics=4, num_bursts=12, burst_size=4, rubric_tokens=256, doc_tokens=64, seed=77
    )
    b2 = generate_multi_rubric_soak_bundles(
        num_rubrics=4, num_bursts=12, burst_size=4, rubric_tokens=256, doc_tokens=64, seed=77
    )
    assert len(b1) == 48
    assert [(b.bundle_id, b.context, b.metadata) for b in b1] == [
        (b.bundle_id, b.context, b.metadata) for b in b2
    ]

    # Exact rubric reuse across all 3 passes, distinct rubrics diverging near position 0, unique tails everywhere.
    rubric_texts: dict[int, str] = {}
    all_tails: set[str] = set()
    for b in b1:
        r_idx = b.metadata["rubric_idx"]
        burst_idx = b.metadata["burst_idx"]
        plen = b.metadata["rubric_prefix_chars"]
        prefix = b.context[:plen]
        tail = b.context[plen:]
        assert r_idx == burst_idx % 4
        assert b.metadata["rubric_id"] == f"w7_r{r_idx:02d}"
        assert b.metadata["pass_idx"] == burst_idx // 4
        assert b.metadata["schedule"] == "round_robin"
        assert b.metadata["is_first_rubric_seen"] is (burst_idx < 4)
        assert b.media is None
        assert len(b.questions) == 5
        if r_idx in rubric_texts:
            assert prefix == rubric_texts[r_idx]
        else:
            rubric_texts[r_idx] = prefix
        all_tails.add(tail)

    assert len(rubric_texts) == 4
    assert len(set(rubric_texts.values())) == 4
    # Distinct rubrics diverge within the first 64 characters (zero cross-rubric page sharing)
    assert len({txt[:64] for txt in rubric_texts.values()}) == 4
    assert len(all_tails) == 48

    # start_burst=2 covers BOTH True (bursts 2..3) and False (bursts 4..11) is_first_rubric_seen values
    sliced = generate_multi_rubric_soak_bundles(
        num_rubrics=4, num_bursts=10, burst_size=4, start_burst=2, rubric_tokens=256, doc_tokens=64, seed=77
    )
    expected = b1[2 * 4 :]
    assert [(b.bundle_id, b.context, b.metadata) for b in sliced] == [
        (b.bundle_id, b.context, b.metadata) for b in expected
    ]
    assert {b.metadata["is_first_rubric_seen"] for b in sliced} == {True, False}

    # Lazy rubric construction, multi-pass cache reuse, and generate_workload_bundles("W7", ...) delegation
    rubric_calls: list[int] = []
    provider = PublicCorpusProvider()
    orig_build = provider.build_context

    def _counting_build(target_tokens: int, seed: int, request_idx: int) -> str:
        if target_tokens in (6912, 256):
            rubric_calls.append(request_idx)
        return orig_build(target_tokens, seed=seed, request_idx=request_idx)

    provider.build_context = _counting_build  # type: ignore[method-assign]
    via_gen = generate_workload_bundles("W7", num_requests=4, seed=123, corpus=provider)
    assert len(via_gen) == 4
    assert rubric_calls == [0]  # only the 1 rubric actually visited was built
    direct = generate_multi_rubric_soak_bundles(num_rubrics=16, num_bursts=1, burst_size=8, seed=123)[:4]
    assert [(b.bundle_id, b.context, b.metadata) for b in via_gen] == [
        (b.bundle_id, b.context, b.metadata) for b in direct
    ]

    rubric_calls.clear()
    generate_multi_rubric_soak_bundles(
        num_rubrics=2, num_bursts=4, burst_size=2, rubric_tokens=256, doc_tokens=64, seed=123, corpus=provider
    )
    assert rubric_calls == [0, 1]  # pass 1 reuses cached rubrics instead of rebuilding


def test_w7_zipf_schedule_skew_and_start_burst_continuity():
    full = generate_multi_rubric_soak_bundles(
        num_rubrics=12,
        num_bursts=40,
        burst_size=2,
        schedule="zipf",
        zipf_alpha=1.0,
        rubric_tokens=128,
        doc_tokens=64,
        seed=42,
    )
    assert len(full) == 80
    burst_rubrics = [full[i * 2].metadata["rubric_idx"] for i in range(40)]
    top3 = sum(1 for r in burst_rubrics if r < 3)
    bottom3 = sum(1 for r in burst_rubrics if r >= 9)
    assert top3 > bottom3

    seen: set[int] = set()
    for i in range(40):
        b0, b1 = full[i * 2], full[i * 2 + 1]
        r = b0.metadata["rubric_idx"]
        assert b1.metadata["rubric_idx"] == r
        assert b0.metadata["schedule"] == "zipf"
        assert b0.metadata["is_first_rubric_seen"] is (r not in seen)
        assert b1.metadata["is_first_rubric_seen"] is (r not in seen)
        seen.add(r)

    # start_burst preserves exact Zipf draw order and is_first_rubric_seen history
    tail = generate_multi_rubric_soak_bundles(
        num_rubrics=12,
        num_bursts=25,
        burst_size=2,
        schedule="zipf",
        zipf_alpha=1.0,
        start_burst=15,
        rubric_tokens=128,
        doc_tokens=64,
        seed=42,
    )
    assert [(b.bundle_id, b.context, b.metadata) for b in tail] == [
        (b.bundle_id, b.context, b.metadata) for b in full[15 * 2 :]
    ]

    # Large finite zipf_alpha underflows tail weights cleanly to 0.0 instead of raising OverflowError
    extreme = generate_multi_rubric_soak_bundles(
        num_rubrics=16,
        num_bursts=4,
        burst_size=1,
        schedule="zipf",
        zipf_alpha=300.0,
        rubric_tokens=64,
        doc_tokens=32,
        seed=42,
    )
    assert [b.metadata["rubric_idx"] for b in extreme] == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"num_rubrics": 0}, "num_rubrics must be >= 1"),
        ({"num_bursts": -1}, "num_bursts must be >= 0"),
        ({"burst_size": 0}, "burst_size must be >= 1"),
        ({"start_burst": -1}, "start_burst must be >= 0"),
        ({"schedule": "uniform"}, "Unsupported schedule"),
        ({"zipf_alpha": 0.0}, "zipf_alpha must be finite and > 0"),
        ({"zipf_alpha": -0.5}, "zipf_alpha must be finite and > 0"),
        ({"zipf_alpha": float("nan")}, "zipf_alpha must be finite and > 0"),
        ({"zipf_alpha": float("inf")}, "zipf_alpha must be finite and > 0"),
        ({"rubric_tokens": 0}, "rubric_tokens must be >= 1"),
        ({"doc_tokens": 0}, "doc_tokens must be >= 1"),
    ],
)
def test_w7_validation_rejects_invalid_arguments(kwargs, pattern):
    with pytest.raises(ValueError, match=pattern):
        generate_multi_rubric_soak_bundles(
            **{"num_rubrics": 2, "num_bursts": 1, "burst_size": 1, "rubric_tokens": 64, "doc_tokens": 32, **kwargs}
        )


async def test_w7_exactness_paired_ab_bench_sweep_and_duration_refill_continuity(tmp_path: Path, monkeypatch):
    import inspect

    from decisionx import bench as bench_mod

    # Default run_paired_ab_verify workloads tuple remains W1-W6 (zero-touch default)
    default_wls = inspect.signature(run_paired_ab_verify).parameters["workloads"].default
    assert "W7-multi-rubric-soak" not in default_wls

    adapter = SystemOneAdapter()
    payloads: list[dict] = []
    runner, url = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.0, received_payloads=payloads)

    def _install_fake_clock(target_count: int) -> None:
        ticks = 0

        def _clock() -> float:
            nonlocal ticks
            ticks += 1
            base = 10.0 if len(payloads) >= target_count else 0.0
            return base + ticks * 1e-4

        monkeypatch.setattr(bench_mod.time, "perf_counter", _clock)

    try:
        ex = await run_exactness_gate(
            url,
            adapter,
            model="mock-llm",
            workloads=("W7",),
            bundles_per_workload=2,
            stress_bundles=0,
            measure_cold_forking=False,
        )
        assert ex.passed is True
        assert ex.max_tvd == 0.0

        pab = await run_paired_ab_verify(
            baseline_url=url,
            candidate_url=url,
            adapter=adapter,
            model="mock-llm",
            mode="fp32_exact",
            workloads=("W7",),
            bundles_per_workload=2,
        )
        assert pab.passed is True
        assert pab.max_tvd == 0.0

        results = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="nvidia-b200", physical_chips=1.0),
            engine=EngineSpec(name="flide", version="0.4.0", adapter="systemone"),
            model=ModelSpec(id="mock-llm", precision="bf16"),
            parallelism=ParallelismSpec(tp=1, dp=1),
            workloads=["W7"],
            conc_list=[2],
            min_requests=4,
            warmup_requests=1,
            exactness_gate=ex,
            out_dir=tmp_path / "w7_bench",
        )
        assert len(results) == 1
        assert results[0].workload.id == "W7-multi-rubric-soak"
        assert results[0].gates.all_hard_gates_pass is True

        # Deterministic closed-loop refill across full 16-rubric wrap-around (129 requests = 17 bursts, 8 refills):
        # verifies next_w7_burst increment, bundle replacement, exact point_seed stream, and rubric_cache reuse.
        payloads.clear()
        defn = resolve_workload("W7")
        provider = PublicCorpusProvider()
        orig_build = provider.build_context
        rubric_builds: list[int] = []

        def _spy_build(target_tokens: int, seed: int, request_idx: int) -> str:
            if target_tokens == 6912:
                rubric_builds.append(request_idx)
            return orig_build(target_tokens, seed=seed, request_idx=request_idx)

        provider.build_context = _spy_build  # type: ignore[method-assign]
        point_seed = 31415
        _install_fake_clock(129)
        metrics, _ = await _run_closed_loop_point(
            endpoints=[adapter.resolve_url(url)],
            adapter=adapter,
            model="mock-llm",
            defn=defn,
            provider=provider,
            point_seed=point_seed,
            warmup_bundles=[],
            concurrency=1,
            min_requests=8,
            min_duration_sec=1.0,
            chips=1.0,
        )
        assert metrics.failed_requests == 0
        assert len(payloads) == 129
        assert rubric_builds == list(range(16))  # burst 16 reuses cached rubric 0 without rebuilding
        expected = generate_multi_rubric_soak_bundles(
            num_rubrics=16, num_bursts=17, burst_size=8, seed=point_seed, corpus=PublicCorpusProvider()
        )
        assert [p["state"] for p in payloads] == [b.context for b in expected[:129]]

        # Partial initial burst + odd concurrency (min_requests=2, concurrency=5 -> target_min_req=20, extra_count=20):
        # refills advance cleanly to burst 3 and keep full 8-sibling bursts (bursts 3, 4, 5 = 24 bundles, no half-bursts).
        payloads.clear()
        _install_fake_clock(44)
        metrics_odd, _ = await _run_closed_loop_point(
            endpoints=[adapter.resolve_url(url)],
            adapter=adapter,
            model="mock-llm",
            defn=defn,
            provider=PublicCorpusProvider(),
            point_seed=point_seed,
            warmup_bundles=[],
            concurrency=5,
            min_requests=2,
            min_duration_sec=1.0,
            chips=1.0,
        )
        assert metrics_odd.failed_requests == 0
        sent_states = [p["state"] for p in payloads]
        assert len(set(sent_states)) == len(sent_states)
        expected_refill_bursts = {b.context for b in expected[3 * 8 : 6 * 8]}
        assert expected_refill_bursts.issubset(set(sent_states))
    finally:
        await runner.cleanup()


def test_workload_suites_expand_dedup_and_validation():
    assert set(WORKLOAD_SUITES.keys()) == {"core", "focused", "full-text", "full"}
    assert expand_workloads([]) == []
    assert expand_workloads(["core"]) == ["W1-inline-triage", "W2-policy-audit", "W3-long-doc-eval"]
    assert expand_workloads(["focused"]) == ["W1-inline-triage", "W2-policy-audit", "W7-multi-rubric-soak"]
    assert expand_workloads(["FULL-TEXT"]) == [
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W7-multi-rubric-soak",
    ]
    assert expand_workloads(["Full"]) == list(WORKLOADS.keys())
    # Composable with aliases and order-preserving deduplication
    assert expand_workloads(["focused", "w2", "W6", "W7"]) == [
        "W1-inline-triage",
        "W2-policy-audit",
        "W7-multi-rubric-soak",
        "W6-multimodal-gui-agent",
    ]

    with pytest.raises(TypeError, match="not a bare str"):
        expand_workloads("focused")
    with pytest.raises(ValueError, match="non-empty"):
        expand_workloads(["   "])
    with pytest.raises(ValueError, match="Unknown workload"):
        expand_workloads(["focused", "nonexistent-suite"])


async def test_workload_suites_wired_in_verify_bench_and_cli(tmp_path: Path):
    adapter = SystemOneAdapter()
    runner, url = await _start_ab_mock_server(prob_bias=0.0, delay_sec=0.0)
    try:
        ex = await run_exactness_gate(
            url,
            adapter,
            model="mock-llm",
            workloads=("focused",),
            bundles_per_workload=1,
            stress_bundles=0,
            measure_cold_forking=False,
        )
        assert ex.passed is True
        assert ex.num_bundles_checked == 3

        parity = await run_cross_endpoint_parity(
            base_url=url,
            reference_url=url,
            adapter=adapter,
            model="mock-llm",
            workloads=("focused",),
            bundles_per_workload=1,
        )
        assert parity.passed is True
        assert parity.num_bundles_checked == 3

        pab = await run_paired_ab_verify(
            baseline_url=url,
            candidate_url=url,
            adapter=adapter,
            model="mock-llm",
            mode="fp32_exact",
            workloads=("focused",),
            bundles_per_workload=1,
        )
        assert pab.passed is True
        assert pab.workloads == ["W1-inline-triage", "W2-policy-audit", "W7-multi-rubric-soak"]

        results = await run_benchmark_sweep(
            base_urls=[url],
            adapter=adapter,
            hardware=HardwareSpec(accelerator="nvidia-b200", physical_chips=1.0),
            engine=EngineSpec(name="flide", version="0.4.0", adapter="systemone"),
            model=ModelSpec(id="mock-llm", precision="bf16"),
            parallelism=ParallelismSpec(tp=1, dp=1),
            workloads=["focused", "W2"],
            conc_list=[1],
            min_requests=1,
            warmup_requests=0,
            exactness_gate=ex,
            out_dir=tmp_path / "focused_bench",
        )
        assert [r.workload.id for r in results] == [
            "W1-inline-triage",
            "W2-policy-audit",
            "W7-multi-rubric-soak",
        ]

        # Provenance check: focused is a subset of full (passes), full against focused fails
        base_meta = {"model": "mock-llm", "adapter": "systemone", "tp": 1, "dp": 1, "precision": "bf16"}
        _validate_verify_provenance(
            tmp_path / "verify.json",
            {**base_meta, "workloads": ["full"]},
            ex,
            model="mock-llm",
            adapter="systemone",
            workloads=["focused"],
            num_urls=1,
            tp=1,
            dp=1,
            precision="bf16",
        )
        with pytest.raises(ValueError, match="workloads missing"):
            _validate_verify_provenance(
                tmp_path / "verify.json",
                {**base_meta, "workloads": ["focused"]},
                ex,
                model="mock-llm",
                adapter="systemone",
                workloads=["full"],
                num_urls=1,
                tp=1,
                dp=1,
                precision="bf16",
            )
    finally:
        await runner.cleanup()

    # CLI fail-fast on invalid or empty --workloads in both verify and bench
    for bad in ("", "bad-suite"):
        assert cli_main(["verify", "--base-url", "http://127.0.0.1:1", "--model", "m", "--workloads", bad]) == 2
        assert (
            cli_main(
                [
                    "bench",
                    "--base-urls",
                    "http://127.0.0.1:1",
                    "--accelerator",
                    "nvidia-b200",
                    "--physical-chips",
                    "1",
                    "--engine",
                    "flide",
                    "--model",
                    "m",
                    "--workloads",
                    bad,
                    "--out-dir",
                    str(tmp_path / "bad_out"),
                ]
            )
            == 2
        )


def test_cli_verify_and_bench_expand_suite_presets(tmp_path: Path):
    import threading

    loop = asyncio.new_event_loop()
    ready = threading.Event()
    state: dict = {}

    def _bg():
        asyncio.set_event_loop(loop)
        state["server"] = loop.run_until_complete(_start_ab_mock_server(prob_bias=0.0))
        ready.set()
        loop.run_forever()

    th = threading.Thread(target=_bg, daemon=True)
    th.start()
    ready.wait(timeout=10)
    runner, url = state["server"]
    try:
        verify_path = tmp_path / "focused_verify.json"
        rc_v = cli_main(
            [
                "verify",
                "--base-url",
                url,
                "--model",
                "mock-llm",
                "--precision",
                "bf16",
                "--tp",
                "1",
                "--dp",
                "1",
                "--workloads",
                "focused",
                "--bundles-per-workload",
                "1",
                "--stress-bundles",
                "0",
                "--out",
                str(verify_path),
            ]
        )
        assert rc_v == 0
        rep = json.loads(verify_path.read_text())
        assert rep["metadata"]["workloads"] == ["W1-inline-triage", "W2-policy-audit", "W7-multi-rubric-soak"]

        out_dir = tmp_path / "focused_cli_bench"
        rc_b = cli_main(
            [
                "bench",
                "--base-urls",
                url,
                "--accelerator",
                "nvidia-b200",
                "--physical-chips",
                "1",
                "--engine",
                "flide",
                "--model",
                "mock-llm",
                "--precision",
                "bf16",
                "--tp",
                "1",
                "--dp",
                "1",
                "--workloads",
                "focused",
                "--conc-list",
                "1",
                "--min-requests",
                "1",
                "--warmup-requests",
                "0",
                "--verify-json",
                str(verify_path),
                "--out-dir",
                str(out_dir),
            ]
        )
        assert rc_b == 0
        artifacts = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]
        assert {a["workload"]["id"] for a in artifacts} == {
            "W1-inline-triage",
            "W2-policy-audit",
            "W7-multi-rubric-soak",
        }
    finally:
        fut = asyncio.run_coroutine_threadsafe(runner.cleanup(), loop)
        fut.result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        th.join(timeout=10)
        loop.close()
