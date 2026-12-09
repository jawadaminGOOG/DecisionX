"""Async closed-loop & open-loop (Poisson) benchmark runner and canonical DecisionX result writer."""
from __future__ import annotations

import asyncio
import random
import re
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

from .adapters.base import DecisionAdapter, DecisionBundle
from .schema import (
    CalibrationResult,
    CrossEndpointParityResult,
    DecisionXResult,
    EngineSpec,
    ExactnessGateResult,
    HardwareSpec,
    ModelSpec,
    ParallelismSpec,
    PerformanceMetrics,
    ReferenceQualityResult,
    VerificationGates,
    WorkloadSpec,
)
from .workloads import (
    PublicCorpusProvider,
    WorkloadDefinition,
    generate_agent_loop_bundles,
    generate_multimodal_gui_bundles,
    generate_shared_rubric_burst_bundles,
    generate_workload_bundles,
    resolve_workload,
)


def _generate_bench_bundles(
    defn: WorkloadDefinition,
    num_requests: int,
    seed: int,
    corpus: PublicCorpusProvider,
) -> list[DecisionBundle]:
    """Generate benchmark bundles using the workload-specific burst/trajectory/multimodal builder."""
    if num_requests <= 0:
        return []
    if defn.workload_id == "W4-shared-rubric-burst":
        num_groups = max(1, (num_requests + 7) // 8)
        return generate_shared_rubric_burst_bundles(
            num_groups=num_groups, group_size=8, seed=seed, corpus=corpus
        )[:num_requests]
    if defn.workload_id == "W5-agent-loop-edits":
        per_traj = 12
        num_traj = max(1, (num_requests + per_traj - 1) // per_traj)
        return generate_agent_loop_bundles(
            num_trajectories=num_traj, steps=8, seed=seed, corpus=corpus
        )[:num_requests]
    if defn.workload_id == "W6-multimodal-gui-agent":
        per_group = 8
        num_groups = max(1, (num_requests + per_group - 1) // per_group)
        return generate_multimodal_gui_bundles(
            num_groups=num_groups, seed=seed, corpus=corpus
        )[:num_requests]
    return generate_workload_bundles(defn, num_requests=num_requests, seed=seed, corpus=corpus)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unknown"


async def _warmup_endpoints(
    session: aiohttp.ClientSession,
    endpoints: list[str],
    adapter: DecisionAdapter,
    model: str,
    warmup_bundles: list[DecisionBundle],
    headers: dict[str, str] | None = None,
) -> None:
    """Warm up every DP replica concurrently using a disjoint warmup dataset."""
    if not warmup_bundles:
        return

    async def _warm_one(idx: int) -> None:
        url = endpoints[idx % len(endpoints)]
        payload = adapter.build_payload(model=model, bundle=warmup_bundles[idx % len(warmup_bundles)])
        async with session.post(url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            await resp.json()

    n_warm = max(len(warmup_bundles), len(endpoints))
    await asyncio.gather(*(_warm_one(i) for i in range(n_warm)))


def _summarize_metrics(
    latencies_ms: list[float],
    failed: int,
    wall_sec: float,
    q_per_bundle: int,
    chips: float,
    export_raw_latencies: bool = False,
) -> PerformanceMetrics:
    completed = len(latencies_ms)
    dec_per_sec = (completed * q_per_bundle) / max(wall_sec, 1e-9)
    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        mean_ms = float(np.mean(arr))
    else:
        p50 = p95 = p99 = mean_ms = 0.0

    return PerformanceMetrics(
        completed_requests=completed,
        failed_requests=failed,
        wall_time_sec=round(wall_sec, 4),
        decisions_per_sec_total=round(dec_per_sec, 3),
        decisions_per_sec_per_chip=round(dec_per_sec / chips, 3),
        records_per_sec_per_chip=round((completed / max(wall_sec, 1e-9)) / chips, 4),
        latency_p50_ms=round(p50, 2),
        latency_p95_ms=round(p95, 2),
        latency_p99_ms=round(p99, 2),
        latency_mean_ms=round(mean_ms, 2),
        raw_latencies_ms=[round(x, 3) for x in latencies_ms] if export_raw_latencies else None,
    )


async def _run_closed_loop_point(
    endpoints: list[str],
    adapter: DecisionAdapter,
    model: str,
    defn: WorkloadDefinition,
    provider: PublicCorpusProvider,
    point_seed: int,
    warmup_bundles: list[DecisionBundle],
    concurrency: int,
    min_requests: int,
    min_duration_sec: float,
    chips: float,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    export_raw_latencies: bool = False,
) -> tuple[PerformanceMetrics, int]:
    """Closed-loop fixed-concurrency run with disjoint warmup and optional minimum steady-state duration."""
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 64))
    latencies_ms: list[float] = []
    failed = 0
    dispatched = 0
    target_min_req = (
        max(min_requests, concurrency * 2)
        if (min_duration_sec > 0 and defn.context_tokens >= 16384)
        else max(min_requests, concurrency * 4)
    )

    # Pre-generate initial unique batch; spawn disjoint child seeds dynamically if min_duration_sec > 0
    extra_seq = np.random.SeedSequence(point_seed)
    bundles = _generate_bench_bundles(defn, num_requests=target_min_req, seed=point_seed, corpus=provider)
    next_idx = 0

    def _next_bundle() -> DecisionBundle:
        nonlocal next_idx, bundles
        if next_idx >= len(bundles):
            extra_seed = int(extra_seq.spawn(1)[0].generate_state(1, dtype=np.uint32)[0])
            extra_count = max(concurrency * 4, 16)
            if defn.workload_id == "W4-shared-rubric-burst":
                extra_count = ((extra_count + 7) // 8) * 8
            extra = _generate_bench_bundles(
                defn,
                num_requests=extra_count,
                seed=extra_seed,
                corpus=provider,
            )
            bundles.extend(extra)
        b = bundles[next_idx]
        next_idx += 1
        return b

    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        await _warmup_endpoints(session, endpoints, adapter, model, warmup_bundles, headers=headers)

        t_start = time.perf_counter()

        async def _worker(worker_id: int) -> None:
            nonlocal failed, dispatched
            while True:
                elapsed = time.perf_counter() - t_start
                if dispatched >= target_min_req and elapsed >= min_duration_sec:
                    return
                req_idx = dispatched
                dispatched += 1
                bundle = _next_bundle()
                url = endpoints[req_idx % len(endpoints)]
                payload = adapter.build_payload(model=model, bundle=bundle)
                t0 = time.perf_counter()
                try:
                    async with session.post(url, json=payload, headers=headers) as resp:
                        if resp.status != 200:
                            failed += 1
                            continue
                        body = await resp.json()
                    adapter.parse_response(body, bundle)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                except Exception:
                    failed += 1

        await asyncio.gather(*(_worker(i) for i in range(concurrency)))
        wall_sec = max(time.perf_counter() - t_start, 1e-9)

    metrics = _summarize_metrics(
        latencies_ms=latencies_ms,
        failed=failed,
        wall_sec=wall_sec,
        q_per_bundle=defn.num_questions,
        chips=chips,
        export_raw_latencies=export_raw_latencies,
    )
    return metrics, dispatched


async def _run_open_loop_point(
    endpoints: list[str],
    adapter: DecisionAdapter,
    model: str,
    defn: WorkloadDefinition,
    provider: PublicCorpusProvider,
    point_seed: int,
    warmup_bundles: list[DecisionBundle],
    arrival_rate_rps: float,
    min_requests: int,
    min_duration_sec: float,
    chips: float,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    export_raw_latencies: bool = False,
) -> tuple[PerformanceMetrics, int]:
    """Open-loop Poisson arrival run (eliminates coordinated omission for online latency evaluation)."""
    duration_target = max(min_duration_sec, min_requests / max(arrival_rate_rps, 1e-6))
    est_requests = max(min_requests, int(arrival_rate_rps * duration_target))
    bundles = _generate_bench_bundles(defn, num_requests=est_requests, seed=point_seed, corpus=provider)

    rng = random.Random(point_seed + 17)
    offsets: list[float] = []
    acc = 0.0
    for _ in range(est_requests):
        acc += rng.expovariate(arrival_rate_rps)
        offsets.append(acc)

    connector = aiohttp.TCPConnector(limit=max(256, int(arrival_rate_rps * 4)))
    latencies_ms: list[float] = []
    failed = 0

    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        await _warmup_endpoints(session, endpoints, adapter, model, warmup_bundles, headers=headers)

        t_start = time.perf_counter()

        async def _send_scheduled(idx: int, delay_s: float, bundle: DecisionBundle) -> None:
            nonlocal failed
            now = time.perf_counter() - t_start
            if delay_s > now:
                await asyncio.sleep(delay_s - now)
            url = endpoints[idx % len(endpoints)]
            payload = adapter.build_payload(model=model, bundle=bundle)
            t0 = time.perf_counter()
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        failed += 1
                        return
                    body = await resp.json()
                adapter.parse_response(body, bundle)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                failed += 1

        await asyncio.gather(*(_send_scheduled(i, offsets[i], bundles[i]) for i in range(est_requests)))
        wall_sec = max(time.perf_counter() - t_start, 1e-9)

    metrics = _summarize_metrics(
        latencies_ms=latencies_ms,
        failed=failed,
        wall_sec=wall_sec,
        q_per_bundle=defn.num_questions,
        chips=chips,
        export_raw_latencies=export_raw_latencies,
    )
    return metrics, est_requests


async def run_benchmark_sweep(
    base_urls: list[str],
    adapter: DecisionAdapter,
    hardware: HardwareSpec,
    engine: EngineSpec,
    model: ModelSpec,
    parallelism: ParallelismSpec,
    workloads: list[str],
    conc_list: list[int] | None = None,
    arrival_rates_rps: list[float] | None = None,
    min_requests: int = 32,
    min_duration_sec: float = 0.0,
    warmup_requests: int = 2,
    trials: int = 1,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    exactness_gate: ExactnessGateResult | None = None,
    calibration: CalibrationResult | None = None,
    reference_quality: ReferenceQualityResult | None = None,
    reference_parity: CrossEndpointParityResult | None = None,
    out_dir: Path | None = None,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
    export_raw_latencies: bool = False,
) -> list[DecisionXResult]:
    """Run verified DecisionX closed-loop or open-loop sweeps with disjoint warmup & per-point seeds."""
    endpoints = [adapter.resolve_url(u) for u in base_urls]
    provider = corpus or PublicCorpusProvider()
    results: list[DecisionXResult] = []
    open_loop = bool(arrival_rates_rps)
    sweep_points: list[tuple[int, float | None]] = (
        [(max(1, int(round(r))), float(r)) for r in arrival_rates_rps]
        if arrival_rates_rps
        else [(int(c), None) for c in (conc_list or [1, 2, 4, 8])]
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    root_seq = np.random.SeedSequence(seed)
    trial_seqs = root_seq.spawn(max(1, trials))

    for trial_id, trial_seq in enumerate(trial_seqs, 1):
        wl_seqs = trial_seq.spawn(len(workloads))
        for wl_name, wl_seq in zip(workloads, wl_seqs):
            defn = resolve_workload(wl_name)
            # Disjoint SeedSequence streams per operating point (separate warmup and measurement seeds)
            pt_seqs = wl_seq.spawn(len(sweep_points))

            for (conc, rate_rps), pt_seq in zip(sweep_points, pt_seqs):
                warm_seq, run_seq = pt_seq.spawn(2)
                warmup_seed = int(warm_seq.generate_state(1, dtype=np.uint32)[0])
                point_seed = int(run_seq.generate_state(1, dtype=np.uint32)[0])
                num_warm = max(warmup_requests, len(endpoints)) if (warmup_requests > 0 and trial_id == 1) else 0
                pt_warm = (
                    _generate_bench_bundles(
                        defn,
                        num_requests=num_warm,
                        seed=warmup_seed,
                        corpus=provider,
                    )
                    if num_warm > 0
                    else []
                )
                if open_loop and rate_rps is not None:
                    metrics, n_dispatched = await _run_open_loop_point(
                        endpoints=endpoints,
                        adapter=adapter,
                        model=model.id,
                        defn=defn,
                        provider=provider,
                        point_seed=point_seed,
                        warmup_bundles=pt_warm,
                        arrival_rate_rps=rate_rps,
                        min_requests=min_requests,
                        min_duration_sec=min_duration_sec,
                        chips=hardware.physical_chips,
                        timeout_sec=timeout_sec,
                        headers=headers,
                        export_raw_latencies=export_raw_latencies,
                    )
                    mode_name = "open_loop"
                    mode_tag = f"rps{str(rate_rps).replace('.', 'p')}"
                else:
                    metrics, n_dispatched = await _run_closed_loop_point(
                        endpoints=endpoints,
                        adapter=adapter,
                        model=model.id,
                        defn=defn,
                        provider=provider,
                        point_seed=point_seed,
                        warmup_bundles=pt_warm,
                        concurrency=conc,
                        min_requests=min_requests,
                        min_duration_sec=min_duration_sec,
                        chips=hardware.physical_chips,
                        timeout_sec=timeout_sec,
                        headers=headers,
                        export_raw_latencies=export_raw_latencies,
                    )
                    mode_name = "closed_loop"
                    mode_tag = f"c{conc}"

                reliability_ok = metrics.failed_requests == 0 and metrics.completed_requests == n_dispatched
                gates = VerificationGates(
                    reliability_pass=reliability_ok,
                    exactness=exactness_gate,
                    calibration=calibration,
                    reference_quality=reference_quality,
                    reference_parity=reference_parity,
                )
                tier = "certified" if (gates.is_certified and provider.exact_tokenization) else "experimental"

                res = DecisionXResult(
                    certification_tier=tier,
                    hardware=hardware,
                    engine=engine,
                    model=model,
                    parallelism=parallelism,
                    workload=WorkloadSpec(
                        id=defn.workload_id,
                        context_tokens=defn.context_tokens,
                        questions_per_bundle=defn.num_questions,
                        concurrency=conc,
                        corpus_source=provider.corpus_source,
                        corpus_revision=provider.corpus_revision,
                        seed=point_seed,
                        exact_tokenization=provider.exact_tokenization,
                        mode=mode_name,
                        arrival_rate_rps=rate_rps,
                        trial_id=trial_id,
                        min_duration_sec=min_duration_sec if min_duration_sec > 0 else None,
                    ),
                    metrics=metrics,
                    gates=gates,
                )
                results.append(res)

                if out_dir is not None:
                    fname = (
                        f"{_slug(model.id)}_{_slug(hardware.accelerator)}_{_slug(engine.name)}_"
                        f"{_slug(engine.version)}_{model.precision}_tp{parallelism.tp}_dp{parallelism.dp}_"
                        f"{defn.short_name.lower()}_{mode_tag}_t{trial_id}.json"
                    )
                    (out_dir / fname).write_text(res.model_dump_json(indent=2) + "\n")

                print(
                    f"[{defn.short_name} {hardware.accelerator} {engine.name} {model.precision} "
                    f"TP={parallelism.tp} DP={parallelism.dp} {mode_tag} t={trial_id} ({tier})] "
                    f"ok={metrics.completed_requests}/{n_dispatched} "
                    f"{metrics.decisions_per_sec_per_chip:.2f} dec/s/chip "
                    f"p50={metrics.latency_p50_ms:.1f}ms p95={metrics.latency_p95_ms:.1f}ms",
                    flush=True,
                )

    return results
