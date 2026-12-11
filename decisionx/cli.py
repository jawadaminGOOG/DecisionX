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
    CrossEndpointParityResult,
    DecisionXResult,
    EngineSpec,
    ExactnessGateResult,
    HardwareSpec,
    ModelSpec,
    PairedABVerifyResult,
    ParallelismSpec,
    ReferenceQualityResult,
    VerificationGates,
    is_full_s1mb_suite,
    validate_physical_chips,
)
from .verify import (
    evaluate_reference_quality,
    run_calibration_eval,
    run_cross_endpoint_parity,
    run_exactness_gate,
    run_paired_ab_verify,
)
from .workloads import PublicCorpusProvider, expand_workloads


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
    pv.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4", "int8", "int4"), default=None)
    pv.add_argument("--tp", type=int, default=None, help="Optional tensor parallelism provenance metadata")
    pv.add_argument("--dp", type=int, default=None, help="Optional data parallelism provenance metadata")
    pv.add_argument(
        "--workloads",
        default="W1,W2",
        help="Workloads or suite presets (core, focused, full-text, full), comma-separated",
    )
    pv.add_argument("--bundles-per-workload", type=int, default=8)
    pv.add_argument("--stress-bundles", type=int, default=4)
    pv.add_argument("--tvd-threshold", type=float, default=None, help="Max TVD threshold (default: 0.02 for Gate 1/bf16_opt_in, 1e-5 for fp32_exact/default_parity)")
    pv.add_argument("--mean-tvd-threshold", type=float, default=None, help="Mean TVD threshold (default: 0.005)")
    pv.add_argument("--calibration-suite", default="builtin-triage-10", help="builtin-triage-10 or hotchpotch/S1MB-english-v1")
    pv.add_argument("--calibration-limit", type=int, default=100)
    pv.add_argument("--calibration-revision", default=None, help="Optional pinned HF calibration dataset revision / commit SHA")
    pv.add_argument("--reference-calibration", type=Path, default=None, help="Optional trusted BF16 verify JSON to compare against")
    pv.add_argument("--reference-url", default=None, help="Optional reference server base URL for cross-endpoint bundled parity check")
    pv.add_argument("--reference-model", default=None, help="Optional model ID on --reference-url (defaults to --model)")
    pv.add_argument("--compare-url", default=None, help="Optional candidate server base URL for paired A/B verification against --base-url")
    pv.add_argument(
        "--compare-mode",
        choices=("fp32_exact", "bf16_opt_in", "default_parity"),
        default="fp32_exact",
        help="Verification mode for --compare-url paired A/B check",
    )
    pv.add_argument(
        "--max-latency-regression-pct",
        type=float,
        default=2.0,
        help="Maximum allowed candidate latency regression %% in default_parity mode",
    )
    pv.add_argument("--corpus", default="builtin-public-prose")
    pv.add_argument("--corpus-revision", default=None, help="Optional pinned HF corpus dataset revision / commit SHA")
    pv.add_argument("--tokenizer", default=None)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--out", type=Path, default=None, help="Optional JSON output path")

    # bench
    pb = sub.add_parser("bench", help="Run verified closed-loop or open-loop sweeps and emit DecisionX JSON artifacts")
    pb.add_argument("--base-urls", required=True, help="Comma-separated replica base URLs")
    pb.add_argument("--adapter", choices=sorted(ADAPTERS), default="systemone")
    pb.add_argument("--accelerator", required=True, help="Physical accelerator ID, e.g., tpu-v7x, tpu-v6e, nvidia-h100")
    pb.add_argument("--physical-chips", type=float, required=True, help="Physical chip count for normalization")
    pb.add_argument("--topology", default=None)
    pb.add_argument("--engine", required=True, help="Serving engine name, e.g., flide or flide-torchtpu")
    pb.add_argument("--engine-version", default="unknown")
    pb.add_argument("--embedded-engine-version", default=None, help="Optional embedded core runtime version (e.g., flide version)")
    pb.add_argument("--engine-commit", default=None)
    pb.add_argument("--container-digest", default=None)
    pb.add_argument("--model", required=True)
    pb.add_argument("--checkpoint-sha", default=None)
    pb.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4", "int8", "int4"), default="bf16")
    pb.add_argument("--tp", type=int, default=1)
    pb.add_argument("--dp", type=int, default=1)
    pb.add_argument("--ep", type=int, default=1)
    pb.add_argument(
        "--workloads",
        default="W1,W2,W3",
        help="Workloads or suite presets (core, focused, full-text, full), comma-separated",
    )
    pb.add_argument("--conc-list", default="1,2,4,8", help="Closed-loop concurrency ladder (ignored if --arrival-rates set)")
    pb.add_argument("--arrival-rates", default=None, help="Open-loop Poisson arrival rates in req/s (e.g., 5,10,20,40)")
    pb.add_argument("--min-requests", type=int, default=32)
    pb.add_argument("--min-duration-sec", type=float, default=0.0, help="Minimum steady-state window per operating point (seconds)")
    pb.add_argument("--warmup-requests", type=int, default=2)
    pb.add_argument("--trials", type=int, default=1, help="Number of repeated trials with disjoint seeds")
    pb.add_argument("--export-raw-latencies", action="store_true", help="Include raw per-request latency arrays in output JSON")
    pb.add_argument("--corpus", default="builtin-public-prose")
    pb.add_argument("--corpus-revision", default=None, help="Optional pinned HF corpus dataset revision / commit SHA")
    pb.add_argument("--tokenizer", default=None)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--skip-verify", action="store_true", help="Skip pre-sweep Gate 1 (marks results experimental / fails hard gates)")
    pb.add_argument(
        "--verify-json",
        "--verify-report",
        dest="verify_json",
        type=Path,
        default=None,
        help="Path to an existing `decisionx verify` JSON report to embed without re-running Gate 1/Gate 2",
    )
    pb.add_argument("--verify-bundles", type=int, default=4)
    pb.add_argument("--tvd-threshold", type=float, default=0.02)
    pb.add_argument("--mean-tvd-threshold", type=float, default=0.005)
    pb.add_argument("--calibration-suite", default="builtin-triage-10")
    pb.add_argument("--calibration-limit", type=int, default=100)
    pb.add_argument("--calibration-revision", default=None, help="Optional pinned HF calibration dataset revision / commit SHA")
    pb.add_argument("--reference-calibration", type=Path, default=None, help="Optional trusted BF16 verify JSON for Gate 2 reference check")
    pb.add_argument("--require-certified", action="store_true", help="Fail unless exact tokenizer is loaded and all certification gates pass")
    pb.add_argument("--out-dir", type=Path, required=True)

    # plot
    pp = sub.add_parser("plot", help="Plot precision-separated empirical Pareto charts, summary.csv, and calibration table")
    pp.add_argument("--input-dir", type=Path, required=True)
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--include-failed-gates", action="store_true")
    pp.add_argument("--certified-only", action="store_true")

    # schema
    sub.add_parser("schema", help="Print the canonical DecisionX v0.2 JSON Schema")

    return p


def _load_reference_cal(path: Path | None) -> tuple[CalibrationResult | None, str]:
    if path is None:
        return None, ""
    raw = json.loads(path.read_text())
    cal_dict = raw.get("calibration") if isinstance(raw, dict) and "calibration" in raw else raw
    return CalibrationResult.model_validate(cal_dict), path.stem


def _load_verify_json(
    path: Path,
) -> tuple[
    ExactnessGateResult | None,
    CalibrationResult | None,
    ReferenceQualityResult | None,
    CrossEndpointParityResult | None,
    PairedABVerifyResult | None,
    dict,
]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in --verify-json file: {path}")
    ex = ExactnessGateResult.model_validate(raw["exactness"]) if raw.get("exactness") is not None else None
    cal = CalibrationResult.model_validate(raw["calibration"]) if raw.get("calibration") is not None else None
    rq = (
        ReferenceQualityResult.model_validate(raw["reference_quality"])
        if raw.get("reference_quality") is not None
        else None
    )
    rp = (
        CrossEndpointParityResult.model_validate(raw["reference_parity"])
        if raw.get("reference_parity") is not None
        else None
    )
    pab = (
        PairedABVerifyResult.model_validate(raw["paired_ab"])
        if raw.get("paired_ab") is not None
        else None
    )
    meta = raw.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError(f"--verify-json file '{path}' is missing required provenance 'metadata'")
    return ex, cal, rq, rp, pab, meta


def _validate_verify_provenance(
    path: Path,
    meta: dict,
    ex: ExactnessGateResult | None,
    *,
    model: str,
    adapter: str,
    workloads: list[str],
    num_urls: int,
    tp: int,
    dp: int,
    precision: str,
    tvd_threshold: float = 0.02,
    mean_tvd_threshold: float = 0.005,
) -> None:
    mismatches: list[str] = []
    if meta.get("model") != model:
        mismatches.append(f"model ({meta.get('model')!r} != {model!r})")
    if meta.get("adapter") != adapter:
        mismatches.append(f"adapter ({meta.get('adapter')!r} != {adapter!r})")
    raw_wls = meta.get("workloads")
    if not isinstance(raw_wls, list) or not raw_wls:
        mismatches.append("workloads (missing in metadata)")
    else:
        verified_wls = set(expand_workloads(str(w) for w in raw_wls))
        requested_wls = set(expand_workloads(workloads))
        missing_wls = sorted(requested_wls - verified_wls)
        if missing_wls:
            mismatches.append(f"workloads missing {missing_wls} (verified {sorted(verified_wls)})")
    if ex is None:
        mismatches.append("exactness result missing")
    else:
        if ex.replicas_checked < num_urls:
            mismatches.append(f"replicas_checked ({ex.replicas_checked} < {num_urls} --base-urls)")
        if ex.tvd_threshold > tvd_threshold:
            mismatches.append(f"tvd_threshold ({ex.tvd_threshold} > {tvd_threshold})")
        if ex.mean_tvd_threshold > mean_tvd_threshold:
            mismatches.append(f"mean_tvd_threshold ({ex.mean_tvd_threshold} > {mean_tvd_threshold})")
    for key, expected in (("tp", tp), ("dp", dp), ("precision", precision)):
        val = meta.get(key)
        if val is None:
            mismatches.append(f"{key} (missing in verify metadata; pass --{key} to 'decisionx verify')")
        elif val != expected:
            mismatches.append(f"{key} ({val!r} != {expected!r})")
    if mismatches:
        raise ValueError(f"--verify-json '{path}' provenance mismatch: " + "; ".join(mismatches))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "schema":
        print(json.dumps(DecisionXResult.model_json_schema(), indent=2))
        return 0

    if args.command == "verify":
        try:
            wls = tuple(expand_workloads(_parse_str_csv(args.workloads)))
            if not wls:
                raise ValueError("--workloads must be non-empty")
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        adapter = get_adapter(args.adapter)
        corpus = PublicCorpusProvider(
            corpus_source=args.corpus,
            tokenizer_name=args.tokenizer,
            corpus_revision=args.corpus_revision,
        )
        extra_urls = _parse_str_csv(args.extra_urls) if args.extra_urls else None
        ref_cal, ref_label = _load_reference_cal(args.reference_calibration)

        eff_gate1_tvd = 0.02 if args.tvd_threshold is None else args.tvd_threshold
        eff_gate1_mean_tvd = 0.005 if args.mean_tvd_threshold is None else args.mean_tvd_threshold

        async def _run() -> dict:
            ex = await run_exactness_gate(
                base_url=args.base_url,
                extra_urls=extra_urls,
                adapter=adapter,
                model=args.model,
                workloads=wls,
                bundles_per_workload=args.bundles_per_workload,
                stress_bundles=args.stress_bundles,
                tvd_threshold=eff_gate1_tvd,
                mean_tvd_threshold=eff_gate1_mean_tvd,
                seed=args.seed,
                corpus=corpus,
            )
            cal = await run_calibration_eval(
                base_url=args.base_url,
                adapter=adapter,
                model=args.model,
                suite=args.calibration_suite,
                limit=args.calibration_limit,
                revision=args.calibration_revision,
            )
            out: dict = {
                "metadata": {
                    "model": args.model,
                    "adapter": args.adapter,
                    "workloads": list(wls),
                    "tp": args.tp,
                    "dp": args.dp,
                    "precision": args.precision,
                    "base_url": args.base_url,
                    "extra_urls": extra_urls or [],
                },
                "exactness": ex.model_dump(),
                "calibration": cal.model_dump(),
            }
            if ref_cal is not None:
                rq = evaluate_reference_quality(cal, ref_cal, reference_label=ref_label)
                out["reference_quality"] = rq.model_dump()
            if args.reference_url:
                parity = await run_cross_endpoint_parity(
                    base_url=args.base_url,
                    reference_url=args.reference_url,
                    adapter=adapter,
                    model=args.model,
                    reference_model=args.reference_model,
                    workloads=wls,
                    bundles_per_workload=args.bundles_per_workload,
                    tvd_threshold=eff_gate1_tvd,
                    mean_tvd_threshold=eff_gate1_mean_tvd,
                    seed=args.seed,
                    corpus=corpus,
                )
                out["reference_parity"] = parity.model_dump()
            if args.compare_url:
                paired_ab = await run_paired_ab_verify(
                    baseline_url=args.base_url,
                    candidate_url=args.compare_url,
                    adapter=adapter,
                    model=args.model,
                    mode=args.compare_mode,
                    workloads=wls,
                    bundles_per_workload=args.bundles_per_workload,
                    tvd_threshold=args.tvd_threshold,
                    mean_tvd_threshold=args.mean_tvd_threshold,
                    max_latency_regression_pct=args.max_latency_regression_pct,
                    seed=args.seed,
                    corpus=corpus,
                )
                out["paired_ab"] = paired_ab.model_dump()
                out["metadata"]["compare_url"] = args.compare_url
                out["metadata"]["compare_mode"] = args.compare_mode
            return out

        try:
            report = asyncio.run(_run())
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        ok = (
            report["exactness"]["passed"]
            and report.get("reference_quality", {}).get("passed", True)
            and report.get("reference_parity", {}).get("passed", True)
            and report.get("paired_ab", {}).get("passed", True)
        )
        return 0 if ok else 3

    if args.command == "bench":
        try:
            validate_physical_chips(args.accelerator, args.physical_chips, args.tp, args.dp, ep=args.ep)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        if args.verify_json is not None and args.skip_verify:
            print("ERROR: --verify-json and --skip-verify are mutually exclusive", file=sys.stderr)
            return 2

        if args.require_certified and args.skip_verify:
            print("ERROR: --require-certified cannot be used with --skip-verify", file=sys.stderr)
            return 2

        if args.require_certified and args.verify_json is None:
            if not is_full_s1mb_suite(args.calibration_suite) or args.calibration_limit < 100:
                print(
                    "ERROR: --require-certified requires full S1MB calibration "
                    "(--calibration-suite hotchpotch/S1MB-english-v1 with --calibration-limit >= 100)",
                    file=sys.stderr,
                )
                return 2

        adapter = get_adapter(args.adapter)
        urls = _parse_str_csv(args.base_urls)
        try:
            wls = expand_workloads(_parse_str_csv(args.workloads))
            if not wls:
                raise ValueError("--workloads must be non-empty")
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        concs = _parse_int_csv(args.conc_list)
        rates = _parse_float_csv(args.arrival_rates) if args.arrival_rates else None
        ref_cal, ref_label = _load_reference_cal(args.reference_calibration)

        preloaded_verify: tuple[
            ExactnessGateResult | None,
            CalibrationResult | None,
            ReferenceQualityResult | None,
            CrossEndpointParityResult | None,
            PairedABVerifyResult | None,
        ] | None = None
        if args.verify_json is not None:
            try:
                ex_v, cal_v, rq_v, rp_v, pab_v, meta_v = _load_verify_json(args.verify_json)
                _validate_verify_provenance(
                    args.verify_json,
                    meta_v,
                    ex_v,
                    model=args.model,
                    adapter=args.adapter,
                    workloads=wls,
                    num_urls=len(urls),
                    tp=args.tp,
                    dp=args.dp,
                    precision=args.precision,
                    tvd_threshold=args.tvd_threshold,
                    mean_tvd_threshold=args.mean_tvd_threshold,
                )
                if cal_v is not None and ref_cal is not None and rq_v is None:
                    rq_v = evaluate_reference_quality(cal_v, ref_cal, reference_label=ref_label)
                if args.require_certified:
                    pre_gates = VerificationGates(
                        reliability_pass=True,
                        exactness=ex_v,
                        calibration=cal_v,
                        reference_quality=rq_v,
                        reference_parity=rp_v,
                        paired_ab=pab_v,
                    )
                    if not pre_gates.is_certified:
                        raise ValueError(
                            f"--verify-json '{args.verify_json}' does not satisfy --require-certified "
                            "(requires passed exactness/reference/paired-AB gates and full S1MB calibration with n>=100)"
                        )
                preloaded_verify = (ex_v, cal_v, rq_v, rp_v, pab_v)
            except (OSError, ValueError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2

        corpus = PublicCorpusProvider(
            corpus_source=args.corpus,
            tokenizer_name=args.tokenizer,
            corpus_revision=args.corpus_revision,
        )
        if args.require_certified and not corpus.exact_tokenization:
            print("ERROR: --require-certified requires a valid --tokenizer for exact context slicing", file=sys.stderr)
            return 2

        async def _run_bench():
            ex_res = None
            cal_res = None
            rq_res = None
            rp_res = None
            pab_res = None
            if preloaded_verify is not None:
                ex_res, cal_res, rq_res, rp_res, pab_res = preloaded_verify
                print(
                    f"[Loaded --verify-json {args.verify_json}] "
                    f"exactness_pass={ex_res.passed if ex_res else None} "
                    f"paired_ab_pass={pab_res.passed if pab_res else None} "
                    f"cal_suite={cal_res.suite if cal_res else None} (n={cal_res.num_cases if cal_res else 0})",
                    flush=True,
                )
            elif not args.skip_verify:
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
                    revision=args.calibration_revision,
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
                    embedded_engine_version=args.embedded_engine_version,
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
                reference_parity=rp_res,
                paired_ab=pab_res,
                out_dir=args.out_dir,
                export_raw_latencies=args.export_raw_latencies,
            )

        try:
            results = asyncio.run(_run_bench())
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.require_certified:
            all_ok = all(r.certification_tier == "certified" for r in results)
        else:
            all_ok = all(r.gates.all_hard_gates_pass for r in results)
        return 0 if all_ok else 3

    if args.command == "plot":
        from .plot import load_results, plot_pareto_charts, write_calibration_markdown, write_summary_csv

        results = load_results(
            args.input_dir,
            include_failed_gates=args.include_failed_gates,
            certified_only=args.certified_only,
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
