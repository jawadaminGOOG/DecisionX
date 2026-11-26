"""Async concurrency ladder runner and canonical DecisionX result writer."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

from .adapters.base import DecisionAdapter, DecisionBundle
from .schema import (
    CalibrationResult,
    DecisionXResult,
    EngineSpec,
    ExactnessGateResult,
    HardwareSpec,
    ModelSpec,
    ParallelismSpec,
    PerformanceMetrics,
    VerificationGates,
    WorkloadSpec,
)
from .workloads import PublicCorpusProvider, generate_workload_bundles, resolve_workload


async def _run_concurrency_point(
    endpoints: list[str],
    adapter: DecisionAdapter,
    model: str,
    bundles: list[DecisionBundle],
    concurrency: int,
    warmup_requests: int = 2,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
) -> PerformanceMetrics:
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 64))
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=timeout_sec)) as session:
        # Warmup pass in parallel across every DP replica (ensures XLA / CUDA graph caches compile concurrently)
        if warmup_requests > 0 and bundles:
            async def _warm_one(idx: int) -> None:
                url = endpoints[idx % len(endpoints)]
                payload = adapter.build_payload(model=model, bundle=bundles[idx % len(bundles)])
                async with session.post(url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    await resp.json()

            n_warm = max(warmup_requests, len(endpoints))
            await asyncio.gather(*(_warm_one(i) for i in range(n_warm)))

        sem = asyncio.Semaphore(concurrency)
        latencies_ms: list[float] = []
        failed = 0

        async def _one(idx: int, bundle: DecisionBundle) -> None:
            nonlocal failed
            url = endpoints[idx % len(endpoints)]
            payload = adapter.build_payload(model=model, bundle=bundle)
            async with sem:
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

        t_start = time.perf_counter()
        await asyncio.gather(*(_one(i, b) for i, b in enumerate(bundles)))
        wall_sec = max(time.perf_counter() - t_start, 1e-9)

    completed = len(latencies_ms)
    q_per_bundle = len(bundles[0].questions) if bundles else 0
    dec_per_sec = (completed * q_per_bundle) / wall_sec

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
        decisions_per_sec_per_chip=0.0,  # populated by caller once physical_chips is applied
        records_per_sec_per_chip=0.0,
        latency_p50_ms=round(p50, 2),
        latency_p95_ms=round(p95, 2),
        latency_p99_ms=round(p99, 2),
        latency_mean_ms=round(mean_ms, 2),
    )


async def run_benchmark_sweep(
    base_urls: list[str],
    adapter: DecisionAdapter,
    hardware: HardwareSpec,
    engine: EngineSpec,
    model: ModelSpec,
    parallelism: ParallelismSpec,
    workloads: list[str],
    conc_list: list[int],
    min_requests: int = 32,
    warmup_requests: int = 2,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    exactness_gate: ExactnessGateResult | None = None,
    calibration: CalibrationResult | None = None,
    out_dir: Path | None = None,
    timeout_sec: float = 900.0,
    headers: dict[str, str] | None = None,
) -> list[DecisionXResult]:
    endpoints = [adapter.resolve_url(u) for u in base_urls]
    provider = corpus or PublicCorpusProvider()
    results: list[DecisionXResult] = []

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for wl_name in workloads:
        defn = resolve_workload(wl_name)
        for conc in conc_list:
            n_req = max(min_requests, conc * 4)
            bundles = generate_workload_bundles(defn, num_requests=n_req, seed=seed, corpus=provider)
            raw_metrics = await _run_concurrency_point(
                endpoints=endpoints,
                adapter=adapter,
                model=model.id,
                bundles=bundles,
                concurrency=conc,
                warmup_requests=warmup_requests,
                timeout_sec=timeout_sec,
                headers=headers,
            )
            chips = hardware.physical_chips
            metrics = raw_metrics.model_copy(
                update={
                    "decisions_per_sec_per_chip": round(raw_metrics.decisions_per_sec_total / chips, 3),
                    "records_per_sec_per_chip": round(
                        (raw_metrics.completed_requests / raw_metrics.wall_time_sec) / chips, 4
                    ),
                }
            )
            reliability_ok = metrics.failed_requests == 0 and metrics.completed_requests == n_req
            res = DecisionXResult(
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
                    seed=seed,
                ),
                metrics=metrics,
                gates=VerificationGates(
                    reliability_pass=reliability_ok,
                    exactness=exactness_gate,
                    calibration=calibration,
                ),
            )
            results.append(res)
            if out_dir is not None:
                fname = (
                    f"{hardware.accelerator}_{engine.name}_{model.precision}"
                    f"_tp{parallelism.tp}_dp{parallelism.dp}_{defn.short_name.lower()}_c{conc}.json"
                )
                (out_dir / fname).write_text(res.model_dump_json(indent=2) + "\n")

            print(
                f"[{defn.short_name} {hardware.accelerator} {engine.name} {model.precision} "
                f"TP={parallelism.tp} DP={parallelism.dp} c={conc}] "
                f"ok={metrics.completed_requests}/{n_req} "
                f"{metrics.decisions_per_sec_per_chip:.2f} dec/s/chip "
                f"p50={metrics.latency_p50_ms:.1f}ms p95={metrics.latency_p95_ms:.1f}ms",
                flush=True,
            )

    return results
