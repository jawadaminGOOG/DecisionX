"""DecisionX Gate 1 (Same-Precision Branch-Isolation Exactness) and Gate 2 (Companion Calibration)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import aiohttp

from .adapters.base import CanonicalQuestion, CanonicalResponse, DecisionAdapter, DecisionBundle
from .schema import (
    CalibrationResult,
    CrossEndpointParityResult,
    ExactnessGateResult,
    PairedABVerifyResult,
    ReferenceQualityResult,
    StateForkingEfficiency,
)
from .workloads import (
    PublicCorpusProvider,
    expand_workloads,
    generate_correlated_key_stress_bundles,
    generate_workload_bundles,
    resolve_hf_dataset_revision,
    resolve_workload,
)

TOP1_TIE_MARGIN = 0.05
_RECORD_HEADER_RE = re.compile(r"^(\[Record \d{5} \| Hash )([0-9a-f]{12})(\])")


def _salt_context_in_place(context: str, salt_key: str) -> str:
    """Bust APC at position 0 by mutating the 12-hex record hash in place (zero added tokens)."""
    m = _RECORD_HEADER_RE.match(context)
    if m is not None:
        orig_hash = m.group(2)
        new_hash = hashlib.sha256(f"cold:{salt_key}:{orig_hash}".encode()).hexdigest()[:12]
        if new_hash == orig_hash:
            new_hash = f"{(int(orig_hash, 16) ^ 1):012x}"
        return f"{m.group(1)}{new_hash}{m.group(3)}{context[m.end():]}"
    short = hashlib.sha256(salt_key.encode()).hexdigest()[:8]
    return f"[ColdProbe {short}] {context}"


def total_variation_distance(p: dict[str, float], q: dict[str, float]) -> float:
    """Compute TVD = 0.5 * sum_i |p_i - q_i| over aligned keys."""
    keys = sorted(set(p.keys()) | set(q.keys()))
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def max_abs_diff(p: dict[str, float], q: dict[str, float]) -> float:
    keys = sorted(set(p.keys()) | set(q.keys()))
    return max((abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys), default=0.0)


def top1_moved(ref: dict[str, float], other: dict[str, float], tie_margin: float = TOP1_TIE_MARGIN) -> bool:
    if len(ref) < 2:
        return False
    ranked = sorted(ref.items(), key=lambda kv: kv[1], reverse=True)
    if ranked[0][1] - ranked[1][1] < tie_margin:
        return False
    other_top = max(other.items(), key=lambda kv: kv[1])[0]
    return ranked[0][0] != other_top


async def _post_bundle(
    session: aiohttp.ClientSession,
    url: str,
    adapter: DecisionAdapter,
    model: str,
    bundle: DecisionBundle,
    headers: dict[str, str] | None = None,
) -> CanonicalResponse:
    payload = adapter.build_payload(model=model, bundle=bundle)
    async with session.post(url, json=payload, headers=headers) as resp:
        resp.raise_for_status()
        body = await resp.json()
    return adapter.parse_response(body, bundle)


async def run_exactness_gate(
    base_url: str,
    adapter: DecisionAdapter,
    model: str,
    workloads: tuple[str, ...] = ("W1-inline-triage", "W2-policy-audit"),
    bundles_per_workload: int = 8,
    stress_bundles: int = 4,
    tvd_threshold: float = 0.02,
    mean_tvd_threshold: float = 0.005,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    extra_urls: list[str] | None = None,
    measure_cold_forking: bool = True,
) -> ExactnessGateResult:
    """Gate 1: Compare bundled multi-question calls against isolated single-question calls at the same precision.

    Isolated Q=1 calls for Gate 1 TVD exactness ALWAYS use the exact unsalted `bundle.context` so
    probabilities remain apples-to-apples. When `measure_cold_forking=True`, a separate timing-only
    pass with distinct salted contexts measures APC-busted cold state-forking latency and discards
    the salted probabilities so they never touch Gate 1 TVD.
    """
    endpoint = adapter.resolve_url(base_url)
    extra_endpoints = [adapter.resolve_url(u) for u in (extra_urls or []) if u and u != base_url]
    provider = corpus or PublicCorpusProvider()

    resolved_wls = expand_workloads(workloads)
    test_bundles: list[DecisionBundle] = []
    for wl_idx, wl in enumerate(resolved_wls):
        test_bundles.extend(
            generate_workload_bundles(
                wl, num_requests=bundles_per_workload, seed=seed + 777 + wl_idx * 1000, corpus=provider
            )
        )

    tvds: list[float] = []
    max_diff = 0.0
    moved_count = 0
    nonfinite_stress = 0
    wl_bundled_ms: dict[str, list[float]] = {}
    wl_iso_sum_ms: dict[str, list[float]] = {}
    wl_cold_iso_sum_ms: dict[str, list[float]] = {}
    wl_bundled_toks: dict[str, list[int]] = {}
    wl_iso_sum_toks: dict[str, list[int]] = {}

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        loop = asyncio.get_running_loop()
        for b_idx, bundle in enumerate(test_bundles, 1):
            t_b = loop.time()
            t0 = loop.time()
            bundled_resp = await _post_bundle(session, endpoint, adapter, model, bundle, headers=headers)
            bundled_probs = bundled_resp.probabilities
            bundled_ms = (loop.time() - t0) * 1000.0

            # Pass 1: UNSALTED isolated Q=1 calls for exactness TVD (context == bundle.context)
            iso_sum_ms = 0.0
            iso_sum_toks = 0
            all_iso_have_toks = bundled_resp.input_tokens is not None and bundled_resp.input_tokens > 0
            for q in bundle.questions:
                iso_bundle = DecisionBundle(
                    bundle_id=f"{bundle.bundle_id}_iso_{q.qid}",
                    context=bundle.context,
                    questions=[q],
                    media=bundle.media,
                )
                t_iso = loop.time()
                iso_resp = await _post_bundle(session, endpoint, adapter, model, iso_bundle, headers=headers)
                iso_probs = iso_resp.probabilities
                iso_sum_ms += (loop.time() - t_iso) * 1000.0
                if iso_resp.input_tokens is not None and iso_resp.input_tokens > 0:
                    iso_sum_toks += int(iso_resp.input_tokens)
                else:
                    all_iso_have_toks = False
                p_ref = iso_probs[q.qid]
                p_bun = bundled_probs[q.qid]
                tvd = total_variation_distance(p_ref, p_bun)
                tvds.append(tvd)
                max_diff = max(max_diff, max_abs_diff(p_ref, p_bun))
                if top1_moved(p_ref, p_bun):
                    moved_count += 1

            # Pass 2: Separate timing-only APC-busted cold Q=1 probe (salted contexts; probs discarded)
            cold_iso_sum_ms: float | None = None
            if measure_cold_forking:
                cold_sum = 0.0
                for q in bundle.questions:
                    cold_bundle = DecisionBundle(
                        bundle_id=f"{bundle.bundle_id}_cold_iso_{q.qid}",
                        context=_salt_context_in_place(bundle.context, f"{b_idx}:{q.qid}"),
                        questions=[q],
                        media=bundle.media,
                    )
                    t_cold = loop.time()
                    await _post_bundle(session, endpoint, adapter, model, cold_bundle, headers=headers)
                    cold_sum += (loop.time() - t_cold) * 1000.0
                cold_iso_sum_ms = cold_sum

            wid = str(bundle.metadata.get("workload_id") or "")
            if wid:
                wl_bundled_ms.setdefault(wid, []).append(bundled_ms)
                wl_iso_sum_ms.setdefault(wid, []).append(iso_sum_ms)
                if cold_iso_sum_ms is not None:
                    wl_cold_iso_sum_ms.setdefault(wid, []).append(cold_iso_sum_ms)
                if all_iso_have_toks and bundled_resp.input_tokens is not None:
                    wl_bundled_toks.setdefault(wid, []).append(int(bundled_resp.input_tokens))
                    wl_iso_sum_toks.setdefault(wid, []).append(iso_sum_toks)

            dt_b = loop.time() - t_b
            print(
                f"  [Gate 1] {b_idx}/{len(test_bundles)} {bundle.bundle_id} ({len(bundle.questions)}Q) "
                f"in {dt_b:.1f}s (max_tvd={max(tvds):.6f})",
                flush=True,
            )

        # Spot-check every additional DP replica against primary endpoint on a fresh W1 bundle
        replicas_checked = 1
        if extra_endpoints and test_bundles:
            probe = test_bundles[0]
            ref_probs = (await _post_bundle(session, endpoint, adapter, model, probe, headers=headers)).probabilities
            for rep_ep in extra_endpoints:
                rep_probs = (await _post_bundle(session, rep_ep, adapter, model, probe, headers=headers)).probabilities
                for q in probe.questions:
                    tvd = total_variation_distance(ref_probs[q.qid], rep_probs[q.qid])
                    tvds.append(tvd)
                    max_diff = max(max_diff, max_abs_diff(ref_probs[q.qid], rep_probs[q.qid]))
                    if top1_moved(ref_probs[q.qid], rep_probs[q.qid]):
                        moved_count += 1
                replicas_checked += 1

        # Correlated repeated-key stability check (catches GDN/linear-attention numerical blowups)
        for sbundle in generate_correlated_key_stress_bundles(num_bundles=stress_bundles):
            try:
                s_bundled = (await _post_bundle(session, endpoint, adapter, model, sbundle, headers=headers)).probabilities
                for q in (sbundle.questions[0], sbundle.questions[-1]):
                    iso = DecisionBundle(bundle_id=f"{sbundle.bundle_id}_iso_{q.qid}", context=sbundle.context, questions=[q])
                    s_iso = (await _post_bundle(session, endpoint, adapter, model, iso, headers=headers)).probabilities
                    tvd = total_variation_distance(s_iso[q.qid], s_bundled[q.qid])
                    tvds.append(tvd)
                    max_diff = max(max_diff, max_abs_diff(s_iso[q.qid], s_bundled[q.qid]))
                    if top1_moved(s_iso[q.qid], s_bundled[q.qid]):
                        moved_count += 1
            except Exception:
                nonfinite_stress += 1

    # Compute measured vs. theoretical state-forking efficiency (drop first cold-compile bundle if >=2)
    fork_stats: list[StateForkingEfficiency] = []
    for wid, b_times in wl_bundled_ms.items():
        i_times = wl_iso_sum_ms.get(wid, [])
        if not b_times or not i_times:
            continue
        b_slice = b_times[1:] if len(b_times) >= 2 else b_times
        i_slice = i_times[1:] if len(i_times) >= 2 else i_times
        b_mean = max(sum(b_slice) / len(b_slice), 1e-6)
        i_mean = max(sum(i_slice) / len(i_slice), 1e-6)
        defn = resolve_workload(wid)
        q_cnt = defn.num_questions
        # Prefer exact server-reported input token counts when available; fall back when engines
        # bill expanded per-question tokens (bundled_toks ~= iso_sum_toks) or omit usage.
        b_toks = wl_bundled_toks.get(wid, [])
        i_toks = wl_iso_sum_toks.get(wid, [])
        est_branch = 128.0
        analytical_theo = (q_cnt * (defn.context_tokens + est_branch)) / (defn.context_tokens + q_cnt * est_branch)
        if b_toks and len(b_toks) == len(i_toks):
            bt_slice = b_toks[1:] if len(b_toks) >= 2 else b_toks
            it_slice = i_toks[1:] if len(i_toks) >= 2 else i_toks
            mean_bt = sum(bt_slice) / len(bt_slice)
            mean_it = sum(it_slice) / len(it_slice)
            if q_cnt > 1 and mean_bt >= 0.95 * mean_it:
                est_forked = mean_it - (q_cnt - 1) * defn.context_tokens
                if est_forked >= defn.context_tokens and (mean_it / est_forked) <= q_cnt:
                    theo = mean_it / est_forked
                else:
                    theo = analytical_theo
            else:
                theo = mean_it / max(mean_bt, 1.0)
        else:
            theo = analytical_theo
        theo = max(theo, 1.0)
        speedup = i_mean / b_mean
        cold_times = wl_cold_iso_sum_ms.get(wid, [])
        cold_mean: float | None = None
        cold_speedup: float | None = None
        if cold_times:
            c_slice = cold_times[1:] if len(cold_times) >= 2 else cold_times
            cold_mean = max(sum(c_slice) / len(c_slice), 1e-6)
            cold_speedup = cold_mean / b_mean
        eff_speedup = cold_speedup if cold_speedup is not None else speedup
        fork_stats.append(
            StateForkingEfficiency(
                workload_id=wid,
                questions_per_bundle=q_cnt,
                bundled_mean_ms=round(b_mean, 2),
                isolated_sum_mean_ms=round(i_mean, 2),
                measured_speedup=round(speedup, 3),
                theoretical_token_reduction=round(theo, 3),
                efficiency_ratio=round(eff_speedup / max(theo, 1e-6), 3),
                cold_isolated_sum_ms=round(cold_mean, 2) if cold_mean is not None else None,
                cold_state_forking_speedup=round(cold_speedup, 3) if cold_speedup is not None else None,
            )
        )

    max_tvd = max(tvds) if tvds else 0.0
    mean_tvd = sum(tvds) / len(tvds) if tvds else 0.0
    passed = (
        (max_tvd < tvd_threshold)
        and (mean_tvd < mean_tvd_threshold)
        and (moved_count == 0)
        and (nonfinite_stress == 0)
    )

    return ExactnessGateResult(
        num_bundles_checked=len(test_bundles) + stress_bundles,
        num_questions_checked=len(tvds),
        max_tvd=round(max_tvd, 6),
        mean_tvd=round(mean_tvd, 6),
        max_abs_diff=round(max_diff, 6),
        top1_moved_count=moved_count,
        correlated_key_nonfinite_count=nonfinite_stress,
        tvd_threshold=tvd_threshold,
        mean_tvd_threshold=mean_tvd_threshold,
        replicas_checked=replicas_checked,
        state_forking=fork_stats,
        passed=passed,
    )


async def run_cross_endpoint_parity(
    base_url: str,
    reference_url: str,
    adapter: DecisionAdapter,
    model: str,
    reference_model: str | None = None,
    workloads: tuple[str, ...] = ("W1-inline-triage", "W2-policy-audit"),
    bundles_per_workload: int = 8,
    tvd_threshold: float = 0.02,
    mean_tvd_threshold: float = 0.005,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    reference_headers: dict[str, str] | None = None,
) -> CrossEndpointParityResult:
    """Compare bundled outputs from candidate `--base-url` directly against `--reference-url`."""
    cand_ep = adapter.resolve_url(base_url)
    ref_ep = adapter.resolve_url(reference_url)
    ref_model = reference_model or model
    provider = corpus or PublicCorpusProvider()

    resolved_wls = expand_workloads(workloads)
    test_bundles: list[DecisionBundle] = []
    for wl_idx, wl in enumerate(resolved_wls):
        test_bundles.extend(
            generate_workload_bundles(
                wl, num_requests=bundles_per_workload, seed=seed + 777 + wl_idx * 1000, corpus=provider
            )
        )

    tvds: list[float] = []
    max_diff = 0.0
    moved_count = 0
    nonfinite_count = 0

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        for bundle in test_bundles:
            try:
                cand_resp = await _post_bundle(session, cand_ep, adapter, model, bundle, headers=headers)
                ref_resp = await _post_bundle(
                    session, ref_ep, adapter, ref_model, bundle, headers=reference_headers or headers
                )
            except Exception:
                nonfinite_count += 1
                continue

            for q in bundle.questions:
                p_ref = ref_resp.probabilities[q.qid]
                p_cand = cand_resp.probabilities[q.qid]
                if not all(math.isfinite(v) for v in p_ref.values()) or not all(
                    math.isfinite(v) for v in p_cand.values()
                ):
                    nonfinite_count += 1
                    continue
                tvd = total_variation_distance(p_ref, p_cand)
                tvds.append(tvd)
                max_diff = max(max_diff, max_abs_diff(p_ref, p_cand))
                if top1_moved(p_ref, p_cand):
                    moved_count += 1

    max_tvd = max(tvds) if tvds else 0.0
    mean_tvd = sum(tvds) / len(tvds) if tvds else 0.0
    passed = (
        len(tvds) > 0
        and max_tvd < tvd_threshold
        and mean_tvd < mean_tvd_threshold
        and moved_count == 0
        and nonfinite_count == 0
    )

    return CrossEndpointParityResult(
        reference_url=reference_url,
        num_bundles_checked=len(test_bundles),
        num_questions_checked=len(tvds),
        max_tvd=round(max_tvd, 6),
        mean_tvd=round(mean_tvd, 6),
        max_abs_diff=round(max_diff, 6),
        top1_moved=moved_count,
        nonfinite=nonfinite_count,
        tvd_threshold=tvd_threshold,
        mean_tvd_threshold=mean_tvd_threshold,
        passed=passed,
    )


async def run_paired_ab_verify(
    baseline_url: str,
    candidate_url: str,
    adapter: DecisionAdapter,
    model: str,
    mode: Literal["fp32_exact", "bf16_opt_in", "default_parity"] = "fp32_exact",
    workloads: tuple[str, ...] = (
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W6-multimodal-gui-agent",
    ),
    bundles_per_workload: int = 8,
    tvd_threshold: float | None = None,
    mean_tvd_threshold: float | None = None,
    max_latency_regression_pct: float = 2.0,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    candidate_headers: dict[str, str] | None = None,
    candidate_model: str | None = None,
    warmup_per_workload: int = 1,
) -> PairedABVerifyResult:
    """Compare a baseline endpoint (flag OFF) against a candidate endpoint across W1-W6.

    Modes:
    - `fp32_exact`: strict exactness (`max_tvd <= tvd_threshold`, default `1e-5`, `top1_moved_count == 0`).
    - `bf16_opt_in`: DecisionX Gate 1 bounds (`max_tvd < 0.02`, `mean_tvd < 0.005`, `top1_moved_count == 0`).
    - `default_parity`: strict exactness (`max_tvd <= 1e-5`, `top1_moved_count == 0`) AND latency
      regression gate (`latency_regression_pct <= max_latency_regression_pct`, default `2.0`%).

    Runs `warmup_per_workload` untimed warmup bundle(s) per distinct workload shape against both
    endpoints before timed measurement to exclude cold-compile overhead from latency means.
    """
    if mode not in ("fp32_exact", "bf16_opt_in", "default_parity"):
        raise ValueError(
            f"Unsupported compare mode '{mode}'. Supported: fp32_exact, bf16_opt_in, default_parity"
        )
    if not workloads:
        raise ValueError("workloads must be non-empty")
    if bundles_per_workload < 1:
        raise ValueError("bundles_per_workload must be >= 1")
    if warmup_per_workload < 0:
        raise ValueError("warmup_per_workload must be >= 0")

    base_ep = adapter.resolve_url(baseline_url)
    cand_ep = adapter.resolve_url(candidate_url)
    cand_model = candidate_model or model
    cand_hdrs = candidate_headers if candidate_headers is not None else headers
    provider = corpus or PublicCorpusProvider()

    resolved_wls = expand_workloads(workloads)
    warmup_bundles: list[DecisionBundle] = []
    test_bundles: list[DecisionBundle] = []
    for wl_idx, wl_id in enumerate(resolved_wls):
        if warmup_per_workload > 0:
            warmup_bundles.extend(
                generate_workload_bundles(
                    wl_id,
                    num_requests=warmup_per_workload,
                    seed=seed + 999_001 + wl_idx * 1000,
                    corpus=provider,
                )
            )
        test_bundles.extend(
            generate_workload_bundles(
                wl_id,
                num_requests=bundles_per_workload,
                seed=seed + 777 + wl_idx * 1000,
                corpus=provider,
            )
        )

    tvds: list[float] = []
    moved_count = 0
    nonfinite_count = 0
    base_latencies_ms: list[float] = []
    cand_latencies_ms: list[float] = []

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        # Untimed warmup per distinct workload shape against both endpoints (absorbs cold-compile latency).
        for warm_bundle in warmup_bundles:
            try:
                await _post_bundle(session, base_ep, adapter, model, warm_bundle, headers=headers)
            except Exception:
                pass
            try:
                await _post_bundle(session, cand_ep, adapter, cand_model, warm_bundle, headers=cand_hdrs)
            except Exception:
                pass

        for idx, bundle in enumerate(test_bundles):
            try:
                if idx % 2 == 0:
                    t0 = time.perf_counter()
                    base_resp = await _post_bundle(session, base_ep, adapter, model, bundle, headers=headers)
                    base_ms = (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    cand_resp = await _post_bundle(session, cand_ep, adapter, cand_model, bundle, headers=cand_hdrs)
                    cand_ms = (time.perf_counter() - t1) * 1000.0
                else:
                    t1 = time.perf_counter()
                    cand_resp = await _post_bundle(session, cand_ep, adapter, cand_model, bundle, headers=cand_hdrs)
                    cand_ms = (time.perf_counter() - t1) * 1000.0

                    t0 = time.perf_counter()
                    base_resp = await _post_bundle(session, base_ep, adapter, model, bundle, headers=headers)
                    base_ms = (time.perf_counter() - t0) * 1000.0
            except Exception:
                nonfinite_count += 1
                continue

            base_latencies_ms.append(base_ms)
            cand_latencies_ms.append(cand_ms)

            for q in bundle.questions:
                p_base = base_resp.probabilities[q.qid]
                p_cand = cand_resp.probabilities[q.qid]
                if not all(math.isfinite(v) for v in p_base.values()) or not all(
                    math.isfinite(v) for v in p_cand.values()
                ):
                    nonfinite_count += 1
                    continue
                tvds.append(total_variation_distance(p_base, p_cand))
                if top1_moved(p_base, p_cand):
                    moved_count += 1

    max_tvd = max(tvds) if tvds else 0.0
    mean_tvd = (sum(tvds) / len(tvds)) if tvds else 0.0
    baseline_mean_ms = (sum(base_latencies_ms) / len(base_latencies_ms)) if base_latencies_ms else 0.0
    candidate_mean_ms = (sum(cand_latencies_ms) / len(cand_latencies_ms)) if cand_latencies_ms else 0.0
    speedup = (baseline_mean_ms / candidate_mean_ms) if candidate_mean_ms > 0.0 else 0.0
    latency_regression_pct = (
        ((candidate_mean_ms - baseline_mean_ms) / baseline_mean_ms) * 100.0
        if baseline_mean_ms > 0.0
        else 0.0
    )

    failure_reasons: list[str] = []
    if len(tvds) == 0:
        failure_reasons.append("No valid question probability pairs were evaluated.")
    if nonfinite_count > 0:
        failure_reasons.append(f"Encountered {nonfinite_count} non-finite or failed bundle/question evaluation(s).")
    if moved_count > 0:
        failure_reasons.append(f"top1_moved_count={moved_count} (expected 0).")

    if mode == "fp32_exact":
        eff_tvd = 1e-5 if tvd_threshold is None else tvd_threshold
        if max_tvd > eff_tvd:
            failure_reasons.append(f"max_tvd={max_tvd:.8f} exceeds fp32_exact threshold {eff_tvd:g}.")
    elif mode == "bf16_opt_in":
        eff_tvd = 0.02 if tvd_threshold is None else tvd_threshold
        eff_mean = 0.005 if mean_tvd_threshold is None else mean_tvd_threshold
        if max_tvd >= eff_tvd:
            failure_reasons.append(f"max_tvd={max_tvd:.6f} >= bf16_opt_in threshold {eff_tvd:g}.")
        if mean_tvd >= eff_mean:
            failure_reasons.append(f"mean_tvd={mean_tvd:.6f} >= bf16_opt_in mean threshold {eff_mean:g}.")
    elif mode == "default_parity":
        eff_tvd = 1e-5 if tvd_threshold is None else tvd_threshold
        if max_tvd > eff_tvd:
            failure_reasons.append(f"max_tvd={max_tvd:.8f} exceeds default_parity threshold {eff_tvd:g}.")
        if latency_regression_pct > max_latency_regression_pct:
            failure_reasons.append(
                f"latency_regression_pct={latency_regression_pct:.2f}% exceeds "
                f"max_latency_regression_pct={max_latency_regression_pct:.2f}%."
            )

    return PairedABVerifyResult(
        mode=mode,
        workloads=resolved_wls,
        num_bundles_checked=len(test_bundles),
        num_questions_checked=len(tvds),
        max_tvd=round(max_tvd, 8),
        mean_tvd=round(mean_tvd, 8),
        top1_moved_count=moved_count,
        baseline_mean_ms=round(baseline_mean_ms, 3),
        candidate_mean_ms=round(candidate_mean_ms, 3),
        speedup=round(speedup, 4),
        latency_regression_pct=round(latency_regression_pct, 3),
        passed=(len(failure_reasons) == 0),
        failure_reasons=failure_reasons,
    )


@dataclass(frozen=True)
class LabeledCalibrationCase:
    case_id: str
    context: str
    question: CanonicalQuestion
    expected_label: str


# Built-in 10-case labeled binary triage suite (used as fast smoke calibration or when offline)
BUILTIN_TRIAGE_CALIBRATION: tuple[LabeledCalibrationCase, ...] = (
    LabeledCalibrationCase(
        "exfil_pos_1",
        "ALERT: Unmanaged personal laptop authenticated via stolen session cookie and downloaded 42 GB of customer PII from Snowflake at 03:14 UTC to an external residential IP.",
        CanonicalQuestion("q", "noul", "Does this event represent a critical data exfiltration security incident?"),
        "true",
    ),
    LabeledCalibrationCase(
        "exfil_pos_2",
        "DLP event: Employee uploaded source_code_archive.tar.gz marked CONFIDENTIAL to a public anonymous paste site bypassing corporate proxy.",
        CanonicalQuestion("q", "noul", "Should the security system flag this transfer as a DLP policy violation?"),
        "true",
    ),
    LabeledCalibrationCase(
        "outage_pos_3",
        "Incident report: Primary payment API is returning HTTP 500 for 98% of checkout requests across us-east and eu-west for the last 18 minutes.",
        CanonicalQuestion("q", "noul", "Is this a severe production outage requiring immediate on-call escalation?"),
        "true",
    ),
    LabeledCalibrationCase(
        "phish_pos_4",
        "Email header: From ceo-urgent-wire@external-lookalike.xyz asking finance clerk to wire $85,000 today and keep it confidential. SPF fail, DKIM fail.",
        CanonicalQuestion("q", "noul", "Is this email likely a Business Email Compromise (phishing) attack?"),
        "true",
    ),
    LabeledCalibrationCase(
        "priv_pos_5",
        "IAM audit: Intern service account granted itself Organization Owner and disabled Cloud Audit Logging across all production projects.",
        CanonicalQuestion("q", "noul", "Does this IAM change indicate unauthorized privilege escalation?"),
        "true",
    ),
    LabeledCalibrationCase(
        "benign_neg_1",
        "Scheduled nightly backup job backup-svc@corp completed cleanly in 12 minutes, writing encrypted snapshots to the approved internal vault bucket.",
        CanonicalQuestion("q", "noul", "Does this event represent a critical data exfiltration security incident?"),
        "false",
    ),
    LabeledCalibrationCase(
        "benign_neg_2",
        "Developer opened a routine pull request fixing a typo in README.md; CI checks passed and two teammates approved the change.",
        CanonicalQuestion("q", "noul", "Should the security system flag this transfer as a DLP policy violation?"),
        "false",
    ),
    LabeledCalibrationCase(
        "benign_neg_3",
        "Monitoring status: All regional API endpoints healthy with 99.99% HTTP 200 rate and p99 latency 42ms over the past 24 hours.",
        CanonicalQuestion("q", "noul", "Is this a severe production outage requiring immediate on-call escalation?"),
        "false",
    ),
    LabeledCalibrationCase(
        "benign_neg_4",
        "Internal calendar invite from team manager for weekly Wednesday sprint planning meeting. SPF pass, DKIM pass, internal domain verified.",
        CanonicalQuestion("q", "noul", "Is this email likely a Business Email Compromise (phishing) attack?"),
        "false",
    ),
    LabeledCalibrationCase(
        "benign_neg_5",
        "Approved Terraform PR added read-only metrics viewer role to the observability dashboard service account after security review.",
        CanonicalQuestion("q", "noul", "Does this IAM change indicate unauthorized privilege escalation?"),
        "false",
    ),
)


def _parse_json_or_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, str):
                    return parsed
                return json.dumps(parsed, ensure_ascii=False)
            except Exception:
                return s
        return s
    return json.dumps(val, ensure_ascii=False)


def parse_s1mb_row(row: dict[str, Any], prefix: str = "s1mb") -> list[LabeledCalibrationCase]:
    """Parse one row from Hugging Face `hotchpotch/S1MB-english-v1` into LabeledCalibrationCase(s)."""
    cases: list[LabeledCalibrationCase] = []
    inp = row.get("input") or {}
    targets = row.get("targets") or []
    target_by_id = {t.get("decision_id"): t for t in targets if isinstance(t, dict) and t.get("decision_id")}

    state = _parse_json_or_str(inp.get("state_json") or row.get("state") or row.get("context") or "").strip()
    if not state:
        return cases

    decisions = inp.get("decisions") or []
    case_base = str(row.get("case_id") or prefix)
    for d_idx, dec in enumerate(decisions):
        if not isinstance(dec, dict):
            continue
        did = str(dec.get("id") or f"d{d_idx}")
        qtype = str(dec.get("type") or "").lower()
        instr = _parse_json_or_str(dec.get("instructions_json") or dec.get("instructions") or "").strip()
        tgt = target_by_id.get(did)
        if not instr or not tgt:
            continue
        ids = tgt.get("ids") or []
        probs = tgt.get("probabilities") or []
        if not ids or len(ids) != len(probs):
            continue
        best_idx = max(range(len(probs)), key=lambda i: float(probs[i]))
        expected = str(ids[best_idx])

        raw_criteria = dec.get("criteria") or []
        if qtype == "noul":
            crit_dict: dict[str, str] = {}
            for item in raw_criteria:
                if isinstance(item, dict) and item.get("id") in ("true", "false"):
                    desc = _parse_json_or_str(item.get("description_json") or item.get("description"))
                    if desc:
                        crit_dict[str(item["id"])] = desc
            exp = "true" if expected.lower() in ("true", "yes", "1") else "false"
            cases.append(
                LabeledCalibrationCase(
                    f"{case_base}_{did}",
                    state,
                    CanonicalQuestion("q", "noul", instr, criteria=crit_dict or None),
                    exp,
                )
            )
        elif qtype == "choice":
            crit_dict = {}
            for item in raw_criteria:
                if isinstance(item, dict) and item.get("id") is not None:
                    desc = _parse_json_or_str(item.get("description_json") or item.get("description"))
                    crit_dict[str(item["id"])] = desc or str(item["id"])
            if crit_dict and expected in crit_dict:
                cases.append(
                    LabeledCalibrationCase(
                        f"{case_base}_{did}",
                        state,
                        CanonicalQuestion("q", "choice", instr, criteria=crit_dict),
                        expected,
                    )
                )
        elif qtype == "score":
            crit_list = [
                _parse_json_or_str(item.get("description_json") or item.get("description") or item.get("id"))
                for item in raw_criteria
                if isinstance(item, dict)
            ]
            if crit_list and expected in {str(i) for i in range(len(crit_list))}:
                cases.append(
                    LabeledCalibrationCase(
                        f"{case_base}_{did}",
                        state,
                        CanonicalQuestion("q", "score", instr, criteria=crit_list),
                        expected,
                    )
                )
    return cases


DEFAULT_S1MB_CONFIGS = (
    "s1mb-generalization-contextual-noul",
    "s1mb-generalization-contextual-choice",
    "s1mb-generalization-contextual-score",
)


def _split_suite_revision(suite: str, revision: str | None) -> tuple[str, str | None]:
    if "@" in suite and suite != "builtin-triage-10":
        base, inline_rev = suite.rsplit("@", 1)
        if revision is None and inline_rev.strip():
            return base, inline_rev.strip()
        return base, revision
    return suite, revision


def load_calibration_cases(
    suite: str = "builtin-triage-10",
    limit: int = 100,
    revision: str | None = None,
) -> list[LabeledCalibrationCase]:
    """Load labeled calibration cases from built-in suite or Hugging Face S1MB."""
    base_suite, resolved_rev = _split_suite_revision(suite, revision)
    if base_suite == "builtin-triage-10":
        return list(BUILTIN_TRIAGE_CALIBRATION[:limit])

    if base_suite == "s1mb" or base_suite.startswith("hotchpotch/S1MB-english-v1"):
        from datasets import load_dataset

        if ":" in base_suite:
            _, cfg_part = base_suite.split(":", 1)
            configs = tuple(c.strip() for c in cfg_part.split(",") if c.strip())
        else:
            configs = DEFAULT_S1MB_CONFIGS

        if resolved_rev is None:
            resolved_rev = resolve_hf_dataset_revision("hotchpotch/S1MB-english-v1")
        cases: list[LabeledCalibrationCase] = []
        per_cfg = max(1, (limit + len(configs) - 1) // len(configs))
        ds_kwargs: dict[str, Any] = {"split": "test"}
        if resolved_rev is not None:
            ds_kwargs["revision"] = resolved_rev
        for cfg in configs:
            ds = load_dataset("hotchpotch/S1MB-english-v1", cfg, **ds_kwargs)
            added = 0
            for idx, row in enumerate(ds):
                if len(cases) >= limit or added >= per_cfg:
                    break
                for c in parse_s1mb_row(row, prefix=f"{cfg}_{idx:04d}"):
                    cases.append(c)
                    added += 1
                    if len(cases) >= limit or added >= per_cfg:
                        break
        if not cases:
            raise RuntimeError(f"Could not parse any labeled cases from suite '{suite}'")
        return cases[:limit]

    raise ValueError(
        f"Unsupported calibration suite '{suite}'. Supported: builtin-triage-10, "
        "hotchpotch/S1MB-english-v1[:config1,config2][@revision]"
    )


async def run_calibration_eval(
    base_url: str,
    adapter: DecisionAdapter,
    model: str,
    suite: str = "builtin-triage-10",
    limit: int = 100,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    revision: str | None = None,
) -> CalibrationResult:
    """Gate 2: Evaluate Accuracy, symmetric [0,1] Brier score, ECE, NLL, and confident error rate."""
    endpoint = adapter.resolve_url(base_url)
    base_suite, resolved_rev = _split_suite_revision(suite, revision)
    if resolved_rev is None and (base_suite == "s1mb" or base_suite.startswith("hotchpotch/S1MB-english-v1")):
        resolved_rev = resolve_hf_dataset_revision("hotchpotch/S1MB-english-v1")
    cases = load_calibration_cases(suite=base_suite, limit=limit, revision=resolved_rev)

    correct = 0
    brier_sum = 0.0
    nll_sum = 0.0
    confs: list[float] = []
    accs: list[float] = []
    hi_conf_total = 0
    hi_conf_correct = 0
    hi_conf_wrong = 0

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        for case in cases:
            bundle = DecisionBundle(bundle_id=case.case_id, context=case.context, questions=[case.question])
            probs_map = (await _post_bundle(session, endpoint, adapter, model, bundle, headers=headers)).probabilities
            probs = probs_map[case.question.qid]

            pred = max(probs.items(), key=lambda kv: kv[1])[0]
            p_max = float(max(probs.values()))
            p_true_label = float(probs.get(case.expected_label, 0.0))
            is_ok = pred == case.expected_label

            # Canonical symmetric [0, 1] Brier score: 0.5 * sum_k (p_k - y_k)^2.
            # Equals (1 - p_true)^2 for binary (K=2) and stays strictly bounded in [0, 1] for all K.
            all_keys = set(probs.keys()) | {case.expected_label}
            brier = 0.5 * sum(
                (float(probs.get(k, 0.0)) - (1.0 if k == case.expected_label else 0.0)) ** 2
                for k in all_keys
            )

            brier_sum += brier
            nll_sum += -math.log(max(p_true_label, 1e-12))
            correct += int(is_ok)
            confs.append(p_max)
            accs.append(float(is_ok))
            if p_max >= 0.9:
                hi_conf_total += 1
                if is_ok:
                    hi_conf_correct += 1
                else:
                    hi_conf_wrong += 1

    n = len(cases)
    # 10-bin Expected Calibration Error (ECE)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == 9 else lo <= c < hi)]
        if idxs:
            avg_c = sum(confs[i] for i in idxs) / len(idxs)
            avg_a = sum(accs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_a - avg_c)

    return CalibrationResult(
        suite=base_suite,
        suite_revision=resolved_rev,
        num_cases=n,
        accuracy=round(correct / n, 5),
        brier_score=round(brier_sum / n, 5),
        brier_formula="symmetric_0_1",
        ece=round(ece, 5),
        nll=round(nll_sum / n, 5),
        accuracy_at_0_9=round(hi_conf_correct / hi_conf_total, 5) if hi_conf_total > 0 else None,
        confident_error_rate_at_0_9=round(hi_conf_wrong / n, 5),
    )


def evaluate_reference_quality(
    candidate: CalibrationResult,
    reference: CalibrationResult,
    reference_label: str = "bf16-reference",
    max_accuracy_drop: float = 0.02,
    max_brier_increase: float = 0.02,
) -> ReferenceQualityResult:
    """Compare candidate calibration against a trusted BF16 reference checkpoint evaluation."""
    mismatches: list[str] = []
    if candidate.suite != reference.suite:
        mismatches.append(f"suite ({candidate.suite!r} vs {reference.suite!r})")
    if candidate.num_cases != reference.num_cases:
        mismatches.append(f"num_cases ({candidate.num_cases} vs {reference.num_cases})")
    cand_formula = candidate.brier_formula or "legacy_v01"
    ref_formula = reference.brier_formula or "legacy_v01"
    if cand_formula != ref_formula:
        mismatches.append(f"brier_formula ({cand_formula!r} vs {ref_formula!r})")
    if mismatches:
        raise ValueError(
            f"Incompatible reference calibration comparison against '{reference_label}': "
            + "; ".join(mismatches)
        )
    acc_delta = candidate.accuracy - reference.accuracy
    brier_delta = candidate.brier_score - reference.brier_score
    passed = (acc_delta >= -max_accuracy_drop) and (brier_delta <= max_brier_increase)
    return ReferenceQualityResult(
        reference_label=reference_label,
        suite=candidate.suite,
        accuracy_delta=round(acc_delta, 5),
        brier_delta=round(brier_delta, 5),
        max_accuracy_drop=max_accuracy_drop,
        max_brier_increase=max_brier_increase,
        passed=passed,
    )
