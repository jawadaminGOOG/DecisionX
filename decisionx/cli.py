"""DecisionX CLI: verify, bench, plot, and schema export."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .adapters import ADAPTERS, get_adapter
from .bench import run_benchmark_sweep
from .schema import (
    CalibrationResult,
    DecisionXResult,
    EngineSpec,
    HardwareSpec,
    ModelSpec,
    ParallelismSpec,
)
from .verify import evaluate_reference_quality, run_calibration_eval, run_exactness_gate
from .workloads import PublicCorpusProvider


def _parse_int_csv(val: str) -> list[int]:
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def _parse_float_csv(val: str) -> list[float]:
    return [float(x.strip()) for x in val.split(",") if x.strip()]


def _parse_str_csv(val: str) -> list[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="decisionx", description="DecisionX: Open Pareto benchmark for System-One decision models")
    sub = p.add_subparsers(dest="command", required=True)

    # verify
    pv = sub.add_parser("verify", help="Run Gate 1 (same-precision TVD + state-forking efficiency) and Gate 2 (calibration)")
    pv.add_argument("--base-url", required=True, help="Primary server base URL, e.g., http://127.0.0.1:8000")
    pv.add_argument("--extra-urls", default=None, help="Optional comma-separated extra DP replica URLs to spot-check")
    pv.add_argument("--adapter", choices=sorted(ADAPTERS), default="systemone")
    pv.add_argument("--model", required=True, help="Served model ID")
    pv.add_argument("--workloads", default="W1,W2", help="Workloads for exactness check (comma-separated)")
    pv.add_argument("--bundles-per-workload", type=int, default=8)
    pv.add_argument("--stress-bundles", type=int, default=4)
    pv.add_argument("--tvd-threshold", type=float, default=0.02)
    pv.add_argument("--mean-tvd-threshold", type=float, default=0.005)
    pv.add_argument("--calibration-suite", default="builtin-triage-10", help="builtin-triage-10 or hotchpotch/S1MB-english-v1")
    pv.add_argument("--calibration-limit", type=int, default=100)
    pv.add_argument("--reference-calibration", type=Path, default=None, help="Optional trusted BF16 verify JSON to compare against")
    pv.add_argument("--corpus", default="builtin-public-prose")
    pv.add_argument("--tokenizer", default=None)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--out", type=Path, default=None, help="Optional JSON output path")

    # bench
    pb = sub.add_parser("bench", help="Run verified closed-loop or open-loop sweeps and emit DecisionX JSON artifacts")
    pb.add_argument("--base-urls", required=True, help="Comma-separated replica base URLs")
    pb.add_argument("--adapter", choices=sorted(ADAPTERS), default="systemone")
    pb.add_argument("--accelerator", required=True, help="Physical accelerator ID, e.g., tpu-v7x or nvidia-b200")
    pb.add_argument("--physical-chips", type=float, required=True, help="Physical chip count for normalization")
    pb.add_argument("--topology", default=None)
    pb.add_argument("--engine", required=True, help="Serving engine name, e.g., flide or torchtpu-systemone")
    pb.add_argument("--engine-version", default="unknown")
    pb.add_argument("--engine-commit", default=None)
    pb.add_argument("--container-digest", default=None)
    pb.add_argument("--model", required=True)
    pb.add_argument("--checkpoint-sha", default=None)
    pb.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4", "int8", "int4"), default="bf16")
    pb.add_argument("--tp", type=int, default=1)
    pb.add_argument("--dp", type=int, default=1)
    pb.add_argument("--ep", type=int, default=1)
    pb.add_argument("--workloads", default="W1,W2,W3")
    pb.add_argument("--conc-list", default="1,2,4,8", help="Closed-loop concurrency ladder (ignored if --arrival-rates set)")
    pb.add_argument("--arrival-rates", default=None, help="Open-loop Poisson arrival rates in req/s (e.g., 5,10,20,40)")
    pb.add_argument("--min-requests", type=int, default=32)
    pb.add_argument("--min-duration-sec", type=float, default=0.0, help="Minimum steady-state window per operating point (seconds)")
    pb.add_argument("--warmup-requests", type=int, default=2)
    pb.add_argument("--trials", type=int, default=1, help="Number of repeated trials with disjoint seeds")
    pb.add_argument("--export-raw-latencies", action="store_true", help="Include raw per-request latency arrays in output JSON")
    pb.add_argument("--corpus", default="builtin-public-prose")
    pb.add_argument("--tokenizer", default=None)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--skip-verify", action="store_true", help="Skip pre-sweep Gate 1 (marks results experimental / fails hard gates)")
    pb.add_argument("--verify-bundles", type=int, default=4)
    pb.add_argument("--tvd-threshold", type=float, default=0.02)
    pb.add_argument("--mean-tvd-threshold", type=float, default=0.005)
    pb.add_argument("--calibration-suite", default="builtin-triage-10")
    pb.add_argument("--calibration-limit", type=int, default=50)
    pb.add_argument("--reference-calibration", type=Path, default=None, help="Optional trusted BF16 verify JSON for Gate 2 reference check")
    pb.add_argument("--require-certified", action="store_true", help="Fail unless exact tokenizer is loaded and all certification gates pass")
    pb.add_argument("--out-dir", type=Path, required=True)

    # plot
    pp = sub.add_parser("plot", help="Plot precision-separated empirical Pareto charts, summary.csv, and calibration table")
    pp.add_argument("--input-dir", type=Path, required=True)
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--include-failed-gates", action="store_true")
    pp.add_argument("--certified-only", action="store_true")
    pp.add_argument("--max-tvd-override", type=float, default=None, help="Re-evaluate raw artifact Gate 1 metrics against a specific max TVD threshold")
    pp.add_argument("--mean-tvd-override", type=float, default=0.005)

    # schema
    sub.add_parser("schema", help="Print the canonical DecisionX v0.1 JSON Schema")

    return p


def _load_reference_cal(path: Path | None) -> tuple[CalibrationResult | None, str]:
    if path is None:
        return None, ""
    raw = json.loads(path.read_text())
    cal_dict = raw.get("calibration") if isinstance(raw, dict) and "calibration" in raw else raw
    return CalibrationResult.model_validate(cal_dict), path.stem


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "schema":
        print(json.dumps(DecisionXResult.model_json_schema(), indent=2))
        return 0

    if args.command == "verify":
        adapter = get_adapter(args.adapter)
        corpus = PublicCorpusProvider(corpus_source=args.corpus, tokenizer_name=args.tokenizer)
        wls = tuple(_parse_str_csv(args.workloads))
        extra_urls = _parse_str_csv(args.extra_urls) if args.extra_urls else None
        ref_cal, ref_label = _load_reference_cal(args.reference_calibration)

        async def _run() -> dict:
            ex = await run_exactness_gate(
                base_url=args.base_url,
                extra_urls=extra_urls,
                adapter=adapter,
                model=args.model,
                workloads=wls,
                bundles_per_workload=args.bundles_per_workload,
                stress_bundles=args.stress_bundles,
                tvd_threshold=args.tvd_threshold,
                mean_tvd_threshold=args.mean_tvd_threshold,
                seed=args.seed,
                corpus=corpus,
            )
            cal = await run_calibration_eval(
                base_url=args.base_url,
                adapter=adapter,
                model=args.model,
                suite=args.calibration_suite,
                limit=args.calibration_limit,
            )
            out: dict = {"exactness": ex.model_dump(), "calibration": cal.model_dump()}
            if ref_cal is not None:
                rq = evaluate_reference_quality(cal, ref_cal, reference_label=ref_label)
                out["reference_quality"] = rq.model_dump()
            return out

        report = asyncio.run(_run())
        print(json.dumps(report, indent=2))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        ok = report["exactness"]["passed"] and report.get("reference_quality", {}).get("passed", True)
        return 0 if ok else 2

    if args.command == "bench":
        adapter = get_adapter(args.adapter)
        urls = _parse_str_csv(args.base_urls)
        wls = _parse_str_csv(args.workloads)
        concs = _parse_int_csv(args.conc_list)
        rates = _parse_float_csv(args.arrival_rates) if args.arrival_rates else None
        corpus = PublicCorpusProvider(corpus_source=args.corpus, tokenizer_name=args.tokenizer)
        if args.require_certified and not corpus.exact_tokenization:
            print("ERROR: --require-certified requires a valid --tokenizer for exact context slicing", file=sys.stderr)
            return 2
        ref_cal, ref_label = _load_reference_cal(args.reference_calibration)

        async def _run_bench():
            ex_res = None
            cal_res = None
            rq_res = None
            if not args.skip_verify:
                ex_res = await run_exactness_gate(
                    base_url=urls[0],
                    extra_urls=urls[1:],
                    adapter=adapter,
                    model=args.model,
                    workloads=tuple(wls),
                    bundles_per_workload=args.verify_bundles,
                    tvd_threshold=args.tvd_threshold,
                    mean_tvd_threshold=args.mean_tvd_threshold,
                    seed=args.seed,
                    corpus=corpus,
                )
                print(
                    f"[Gate 1 Exactness] max_tvd={ex_res.max_tvd:.6f} mean_tvd={ex_res.mean_tvd:.6f} "
                    f"replicas={ex_res.replicas_checked} pass={ex_res.passed}",
                    flush=True,
                )
                cal_res = await run_calibration_eval(
                    base_url=urls[0],
                    adapter=adapter,
                    model=args.model,
                    suite=args.calibration_suite,
                    limit=args.calibration_limit,
                )
                print(
                    f"[Gate 2 Calibration ({cal_res.suite})] acc={cal_res.accuracy * 100:.1f}% "
                    f"brier={cal_res.brier_score:.5f} ece={cal_res.ece:.4f}",
                    flush=True,
                )
                if ref_cal is not None:
                    rq_res = evaluate_reference_quality(cal_res, ref_cal, reference_label=ref_label)
                    print(
                        f"[Gate 2 Reference ({ref_label})] dAcc={rq_res.accuracy_delta:+.4f} "
                        f"dBrier={rq_res.brier_delta:+.5f} pass={rq_res.passed}",
                        flush=True,
                    )

            return await run_benchmark_sweep(
                base_urls=urls,
                adapter=adapter,
                hardware=HardwareSpec(
                    accelerator=args.accelerator,
                    physical_chips=args.physical_chips,
                    topology=args.topology,
                ),
                engine=EngineSpec(
                    name=args.engine,
                    version=args.engine_version,
                    adapter=args.adapter,
                    commit_sha=args.engine_commit,
                    container_digest=args.container_digest,
                ),
                model=ModelSpec(
                    id=args.model,
                    precision=args.precision,
                    checkpoint_sha=args.checkpoint_sha,
                ),
                parallelism=ParallelismSpec(tp=args.tp, dp=args.dp, ep=args.ep),
                workloads=wls,
                conc_list=concs,
                arrival_rates_rps=rates,
                min_requests=args.min_requests,
                min_duration_sec=args.min_duration_sec,
                warmup_requests=args.warmup_requests,
                trials=args.trials,
                seed=args.seed,
                corpus=corpus,
                exactness_gate=ex_res,
                calibration=cal_res,
                reference_quality=rq_res,
                out_dir=args.out_dir,
                export_raw_latencies=args.export_raw_latencies,
            )

        results = asyncio.run(_run_bench())
        if args.require_certified:
            all_ok = all(r.certification_tier == "certified" for r in results)
        else:
            all_ok = all(r.gates.all_hard_gates_pass for r in results)
        return 0 if all_ok else 2

    if args.command == "plot":
        from .plot import load_results, plot_pareto_charts, write_calibration_markdown, write_summary_csv

        results = load_results(
            args.input_dir,
            include_failed_gates=args.include_failed_gates,
            certified_only=args.certified_only,
            max_tvd_override=args.max_tvd_override,
            mean_tvd_override=args.mean_tvd_override,
        )
        if not results:
            print(f"No valid DecisionX results found under {args.input_dir}", file=sys.stderr)
            return 1
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_summary_csv(results, args.out_dir / "summary.csv")
        write_calibration_markdown(results, args.out_dir / "CALIBRATION.md")
        charts = plot_pareto_charts(results, args.out_dir / "charts")
        print(f"Loaded {len(results)} points -> wrote summary.csv, CALIBRATION.md, and {len(charts)} chart(s)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
