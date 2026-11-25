"""DecisionX CLI: verify, bench, plot, and schema export."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .adapters import ADAPTERS, get_adapter
from .bench import run_benchmark_sweep
from .plot import load_results, plot_pareto_charts, write_calibration_markdown, write_summary_csv
from .schema import DecisionXResult, EngineSpec, HardwareSpec, ModelSpec, ParallelismSpec
from .verify import run_calibration_eval, run_exactness_gate
from .workloads import PublicCorpusProvider


def _parse_int_csv(val: str) -> list[int]:
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def _parse_str_csv(val: str) -> list[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="decisionx", description="DecisionX: Open Pareto benchmark for System-One decision models")
    sub = p.add_subparsers(dest="command", required=True)

    # verify
    pv = sub.add_parser("verify", help="Run Gate 1 (same-precision TVD) and Gate 2 (companion calibration)")
    pv.add_argument("--base-url", required=True, help="Server base URL, e.g., http://127.0.0.1:8000")
    pv.add_argument("--adapter", choices=sorted(ADAPTERS), default="systemone")
    pv.add_argument("--model", required=True, help="Served model ID")
    pv.add_argument("--workloads", default="W1,W2", help="Workloads for exactness check (comma-separated)")
    pv.add_argument("--bundles-per-workload", type=int, default=8)
    pv.add_argument("--stress-bundles", type=int, default=4)
    pv.add_argument("--tvd-threshold", type=float, default=0.01)
    pv.add_argument("--calibration-suite", default="builtin-triage-10", help="builtin-triage-10 or hotchpotch/S1MB-english-v1")
    pv.add_argument("--calibration-limit", type=int, default=100)
    pv.add_argument("--corpus", default="builtin-public-prose")
    pv.add_argument("--tokenizer", default=None)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--out", type=Path, default=None, help="Optional JSON output path")

    # bench
    pb = sub.add_parser("bench", help="Run verified concurrency ladder sweeps and emit DecisionX JSON artifacts")
    pb.add_argument("--base-urls", required=True, help="Comma-separated replica base URLs")
    pb.add_argument("--adapter", choices=sorted(ADAPTERS), default="systemone")
    pb.add_argument("--accelerator", required=True, help="Physical accelerator ID, e.g., tpu-v7x or nvidia-b200")
    pb.add_argument("--physical-chips", type=float, required=True, help="Physical chip count for normalization")
    pb.add_argument("--topology", default=None)
    pb.add_argument("--engine", required=True, help="Serving engine name, e.g., flide or torchtpu-systemone")
    pb.add_argument("--engine-version", default="unknown")
    pb.add_argument("--model", required=True)
    pb.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4", "int8", "int4"), default="bf16")
    pb.add_argument("--tp", type=int, default=1)
    pb.add_argument("--dp", type=int, default=1)
    pb.add_argument("--ep", type=int, default=1)
    pb.add_argument("--workloads", default="W1,W2,W3")
    pb.add_argument("--conc-list", default="1,2,4,8")
    pb.add_argument("--min-requests", type=int, default=32)
    pb.add_argument("--warmup-requests", type=int, default=2)
    pb.add_argument("--corpus", default="builtin-public-prose")
    pb.add_argument("--tokenizer", default=None)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--skip-verify", action="store_true", help="Skip pre-sweep Gate 1 exactness check (dev only)")
    pb.add_argument("--verify-bundles", type=int, default=4)
    pb.add_argument("--calibration-suite", default="builtin-triage-10")
    pb.add_argument("--calibration-limit", type=int, default=50)
    pb.add_argument("--out-dir", type=Path, required=True)

    # plot
    pp = sub.add_parser("plot", help="Plot precision-separated Pareto charts, summary.csv, and calibration table")
    pp.add_argument("--input-dir", type=Path, required=True)
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--include-failed-gates", action="store_true")

    # schema
    sub.add_parser("schema", help="Print the canonical DecisionX v0.1 JSON Schema")

    return p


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

        async def _run() -> dict:
            ex = await run_exactness_gate(
                base_url=args.base_url,
                adapter=adapter,
                model=args.model,
                workloads=wls,
                bundles_per_workload=args.bundles_per_workload,
                stress_bundles=args.stress_bundles,
                tvd_threshold=args.tvd_threshold,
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
            return {"exactness": ex.model_dump(), "calibration": cal.model_dump()}

        report = asyncio.run(_run())
        print(json.dumps(report, indent=2))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        return 0 if report["exactness"]["passed"] else 2

    if args.command == "bench":
        adapter = get_adapter(args.adapter)
        urls = _parse_str_csv(args.base_urls)
        wls = _parse_str_csv(args.workloads)
        concs = _parse_int_csv(args.conc_list)
        corpus = PublicCorpusProvider(corpus_source=args.corpus, tokenizer_name=args.tokenizer)

        async def _run_bench():
            ex_res = None
            cal_res = None
            if not args.skip_verify:
                ex_res = await run_exactness_gate(
                    base_url=urls[0],
                    adapter=adapter,
                    model=args.model,
                    workloads=tuple(wls[:2]),
                    bundles_per_workload=args.verify_bundles,
                    seed=args.seed,
                    corpus=corpus,
                )
                print(
                    f"[Gate 1 Exactness] max_tvd={ex_res.max_tvd:.6f} "
                    f"(threshold={ex_res.tvd_threshold}) pass={ex_res.passed}",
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

            return await run_benchmark_sweep(
                base_urls=urls,
                adapter=adapter,
                hardware=HardwareSpec(
                    accelerator=args.accelerator,
                    physical_chips=args.physical_chips,
                    topology=args.topology,
                ),
                engine=EngineSpec(name=args.engine, version=args.engine_version, adapter=args.adapter),
                model=ModelSpec(id=args.model, precision=args.precision),
                parallelism=ParallelismSpec(tp=args.tp, dp=args.dp, ep=args.ep),
                workloads=wls,
                conc_list=concs,
                min_requests=args.min_requests,
                warmup_requests=args.warmup_requests,
                seed=args.seed,
                corpus=corpus,
                exactness_gate=ex_res,
                calibration=cal_res,
                out_dir=args.out_dir,
            )

        results = asyncio.run(_run_bench())
        all_ok = all(r.gates.all_hard_gates_pass for r in results)
        return 0 if all_ok else 2

    if args.command == "plot":
        results = load_results(args.input_dir, include_failed_gates=args.include_failed_gates)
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
