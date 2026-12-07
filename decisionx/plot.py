"""DecisionX empirical Pareto plotter, summary CSV writer, and calibration table generator."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import numpy as np

from .schema import ACCEL_REGISTRY, SUPPORTED_SCHEMA_VERSIONS, DecisionXResult
from .workloads import WORKLOADS

PALETTE: list[str] = [info.color for info in ACCEL_REGISTRY.values()] + [
    "#f59e0b",
    "#0ea5e9",
    "#e11d48",
    "#10b981",
    "#8b5cf6",
]


def _short_accel_name(accel: str) -> str:
    info = ACCEL_REGISTRY.get(accel)
    return info.short_name if info is not None else accel


def _assign_stack_colors(stacks: list[tuple[str, str, str]]) -> dict[tuple[str, str, str], str]:
    """Assign deterministic, collision-free colors to (accelerator, engine, version) stacks.

    - Primary stack for each canonical accelerator gets its fixed ACCEL_REGISTRY color (never
      shuffles alphabetically across charts).
    - Additional stacks sharing the same accelerator (e.g., two engines on tpu-v7x) or unknown
      accelerators receive the first unused color from the extended colorblind-safe PALETTE.
    """
    assigned: dict[tuple[str, str, str], str] = {}
    used_colors: set[str] = set()

    # Pass 1: reserve each canonical accelerator's registered color for its first stack
    for sk in stacks:
        accel = sk[0]
        info = ACCEL_REGISTRY.get(accel)
        if info is not None and info.color not in used_colors:
            assigned[sk] = info.color
            used_colors.add(info.color)

    # Pass 2: assign unused colors to secondary engines sharing an accelerator or unknown chips
    pal_idx = 0
    for sk in stacks:
        if sk in assigned:
            continue
        chosen: str | None = None
        for cand in PALETTE:
            if cand not in used_colors:
                chosen = cand
                break
        if chosen is None:
            chosen = PALETTE[pal_idx % len(PALETTE)]
            pal_idx += 1
        assigned[sk] = chosen
        used_colors.add(chosen)
    return assigned


def load_results(
    input_dir: Path,
    include_failed_gates: bool = False,
    certified_only: bool = False,
) -> list[DecisionXResult]:
    """Recursively load DecisionX v0.1/v0.2 JSON artifacts, filtering by hard gates by default."""
    loaded: list[DecisionXResult] = []
    for p in sorted(input_dir.rglob("*.json")):
        try:
            raw = json.loads(p.read_text())
            if raw.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
                continue
            item = DecisionXResult.model_validate(raw)
        except Exception:
            continue
        if certified_only and item.certification_tier != "certified":
            continue
        if not include_failed_gates and not item.gates.all_hard_gates_pass:
            continue
        loaded.append(item)
    return loaded


def _trial_group_key(r: Any, fallback_idx: int) -> tuple[Any, ...]:
    wl = getattr(r, "workload", None)
    if wl is None or not hasattr(wl, "concurrency") or not hasattr(wl, "trial_id"):
        return ("_singleton", fallback_idx)
    hw = getattr(r, "hardware", None)
    eng = getattr(r, "engine", None)
    mdl = getattr(r, "model", None)
    par = getattr(r, "parallelism", None)
    return (
        getattr(hw, "accelerator", ""),
        getattr(hw, "physical_chips", None),
        getattr(eng, "name", ""),
        getattr(eng, "version", ""),
        getattr(eng, "embedded_engine_version", None),
        getattr(mdl, "id", ""),
        getattr(mdl, "precision", ""),
        getattr(par, "tp", 1),
        getattr(par, "dp", 1),
        getattr(par, "ep", 1),
        getattr(wl, "id", ""),
        getattr(wl, "corpus_source", ""),
        getattr(wl, "mode", "closed_loop"),
        getattr(wl, "concurrency", 1),
        getattr(wl, "arrival_rate_rps", None),
    )


def _compute_trial_stats(group: list[Any]) -> dict[str, float | int]:
    tputs = np.asarray([float(r.metrics.decisions_per_sec_per_chip) for r in group], dtype=np.float64)
    p50s = np.asarray([float(getattr(r.metrics, "latency_p50_ms", 0.0)) for r in group], dtype=np.float64)
    p95s = np.asarray([float(getattr(r.metrics, "latency_p95_ms", 0.0)) for r in group], dtype=np.float64)
    tq25, tmed, tq75 = np.percentile(tputs, [25, 50, 75])
    p50_q25, p50_med, p50_q75 = np.percentile(p50s, [25, 50, 75])
    p95_q25, p95_med, p95_q75 = np.percentile(p95s, [25, 50, 75])
    return {
        "num_trials": len(group),
        "tput_median": round(float(tmed), 3),
        "tput_min": round(float(np.min(tputs)), 3),
        "tput_max": round(float(np.max(tputs)), 3),
        "tput_iqr": round(float(tq75 - tq25), 3),
        "p50_median": round(float(p50_med), 2),
        "p50_min": round(float(np.min(p50s)), 2),
        "p50_max": round(float(np.max(p50s)), 2),
        "p50_iqr": round(float(p50_q75 - p50_q25), 2),
        "p95_median": round(float(p95_med), 2),
        "p95_min": round(float(np.min(p95s)), 2),
        "p95_max": round(float(np.max(p95s)), 2),
        "p95_iqr": round(float(p95_q75 - p95_q25), 2),
    }


def _aggregate_trials(records: list[Any]) -> list[Any]:
    """Aggregate repeated trials for the same operating point using medians (recording min/max/IQR).

    Single-trial groups (and lightweight test mocks lacking trial/concurrency keys) are returned
    as their exact original objects so caller object-identity assumptions remain intact.
    """
    if not records:
        return []
    groups: dict[tuple[Any, ...], list[Any]] = defaultdict(list)
    order: list[tuple[Any, ...]] = []
    for idx, r in enumerate(records):
        key = _trial_group_key(r, idx)
        if key not in groups:
            order.append(key)
        groups[key].append(r)

    aggregated: list[Any] = []
    for key in order:
        grp = groups[key]
        if len(grp) == 1:
            aggregated.append(grp[0])
            continue

        stats = _compute_trial_stats(grp)
        tmed = float(stats["tput_median"])
        # Pick representative record closest to median throughput for metadata/gates baseline
        rep = min(grp, key=lambda r: abs(float(r.metrics.decisions_per_sec_per_chip) - tmed))

        if isinstance(rep, DecisionXResult):
            med_total = float(np.median([r.metrics.decisions_per_sec_total for r in grp]))
            med_rps = float(np.median([r.metrics.records_per_sec_per_chip for r in grp]))
            med_p99 = float(np.median([r.metrics.latency_p99_ms for r in grp]))
            med_mean = float(np.median([r.metrics.latency_mean_ms for r in grp]))
            new_metrics = rep.metrics.model_copy(
                update={
                    "decisions_per_sec_total": round(med_total, 3),
                    "decisions_per_sec_per_chip": float(stats["tput_median"]),
                    "records_per_sec_per_chip": round(med_rps, 4),
                    "latency_p50_ms": float(stats["p50_median"]),
                    "latency_p95_ms": float(stats["p95_median"]),
                    "latency_p99_ms": round(med_p99, 2),
                    "latency_mean_ms": round(med_mean, 2),
                }
            )
            all_rel_pass = all(r.gates.reliability_pass for r in grp)
            all_hard_pass = all(r.gates.all_hard_gates_pass for r in grp)
            all_certified = all(r.certification_tier == "certified" for r in grp)
            gate_updates: dict[str, Any] = {"reliability_pass": all_rel_pass}
            if any(r.gates.exactness is None for r in grp):
                gate_updates["exactness"] = None
            else:
                failed_ex = next((r.gates.exactness for r in grp if r.gates.exactness is not None and not r.gates.exactness.passed), None)
                if failed_ex is not None:
                    gate_updates["exactness"] = failed_ex
            failed_rq = next((r.gates.reference_quality for r in grp if r.gates.reference_quality is not None and not r.gates.reference_quality.passed), None)
            if failed_rq is not None:
                gate_updates["reference_quality"] = failed_rq
            failed_rp = next((r.gates.reference_parity for r in grp if r.gates.reference_parity is not None and not r.gates.reference_parity.passed), None)
            if failed_rp is not None:
                gate_updates["reference_parity"] = failed_rp
            new_gates = rep.gates.model_copy(update=gate_updates)
            new_tier = (
                "certified"
                if (
                    all_certified
                    and all_hard_pass
                    and new_gates.check_certified(require_public_calibration=(rep.schema_version != "decisionx/v0.1"))
                )
                else "experimental"
            )
            new_meta = dict(rep.metadata)
            new_meta["trial_stats"] = stats
            aggregated.append(
                rep.model_copy(
                    update={
                        "certification_tier": new_tier,
                        "metrics": new_metrics,
                        "gates": new_gates,
                        "metadata": new_meta,
                    }
                )
            )
        else:
            from types import SimpleNamespace

            m_dict = dict(vars(rep.metrics))
            m_dict["decisions_per_sec_per_chip"] = float(stats["tput_median"])
            if "latency_p50_ms" in m_dict:
                m_dict["latency_p50_ms"] = float(stats["p50_median"])
            if "latency_p95_ms" in m_dict:
                m_dict["latency_p95_ms"] = float(stats["p95_median"])
            r_dict = dict(vars(rep))
            r_dict["metrics"] = SimpleNamespace(**m_dict)
            meta = dict(getattr(rep, "metadata", {}) or {})
            meta["trial_stats"] = stats
            r_dict["metadata"] = meta
            aggregated.append(SimpleNamespace(**r_dict))

    return aggregated


def write_summary_csv(results: list[DecisionXResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "certification_tier",
        "model_id",
        "checkpoint_sha",
        "precision",
        "accelerator",
        "physical_chips",
        "engine",
        "engine_version",
        "embedded_engine_version",
        "adapter",
        "tp",
        "dp",
        "workload_id",
        "corpus_source",
        "corpus_revision",
        "mode",
        "concurrency",
        "arrival_rate_rps",
        "trial_id",
        "num_trials",
        "decisions_per_sec_per_chip",
        "tput_median",
        "tput_min",
        "tput_max",
        "tput_iqr",
        "records_per_sec_per_chip",
        "latency_p50_ms",
        "latency_p50_iqr",
        "latency_p95_ms",
        "latency_p95_iqr",
        "latency_p99_ms",
        "completed_requests",
        "failed_requests",
        "exactness_max_tvd",
        "exactness_mean_tvd",
        "exactness_pass",
        "calibration_suite",
        "suite_revision",
        "brier_formula",
        "calibration_accuracy",
        "calibration_brier",
        "calibration_ece",
    ]
    by_group: dict[tuple[Any, ...], list[DecisionXResult]] = defaultdict(list)
    for idx, r in enumerate(results):
        by_group[_trial_group_key(r, idx)].append(r)
    stats_by_group = {k: _compute_trial_stats(g) for k, g in by_group.items()}

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, r in enumerate(results):
            ex = r.gates.exactness
            cal = r.gates.calibration
            st = stats_by_group[_trial_group_key(r, idx)]
            w.writerow(
                {
                    "certification_tier": r.certification_tier,
                    "model_id": r.model.id,
                    "checkpoint_sha": r.model.checkpoint_sha or "",
                    "precision": r.model.precision,
                    "accelerator": r.hardware.accelerator,
                    "physical_chips": r.hardware.physical_chips,
                    "engine": r.engine.name,
                    "engine_version": r.engine.version,
                    "embedded_engine_version": r.engine.embedded_engine_version or "",
                    "adapter": r.engine.adapter,
                    "tp": r.parallelism.tp,
                    "dp": r.parallelism.dp,
                    "workload_id": r.workload.id,
                    "corpus_source": r.workload.corpus_source or "",
                    "corpus_revision": r.workload.corpus_revision or "",
                    "mode": r.workload.mode,
                    "concurrency": r.workload.concurrency,
                    "arrival_rate_rps": r.workload.arrival_rate_rps if r.workload.arrival_rate_rps is not None else "",
                    "trial_id": r.workload.trial_id,
                    "num_trials": st["num_trials"],
                    "decisions_per_sec_per_chip": r.metrics.decisions_per_sec_per_chip,
                    "tput_median": st["tput_median"],
                    "tput_min": st["tput_min"],
                    "tput_max": st["tput_max"],
                    "tput_iqr": st["tput_iqr"],
                    "records_per_sec_per_chip": r.metrics.records_per_sec_per_chip,
                    "latency_p50_ms": r.metrics.latency_p50_ms,
                    "latency_p50_iqr": st["p50_iqr"],
                    "latency_p95_ms": r.metrics.latency_p95_ms,
                    "latency_p95_iqr": st["p95_iqr"],
                    "latency_p99_ms": r.metrics.latency_p99_ms,
                    "completed_requests": r.metrics.completed_requests,
                    "failed_requests": r.metrics.failed_requests,
                    "exactness_max_tvd": ex.max_tvd if ex else "",
                    "exactness_mean_tvd": ex.mean_tvd if ex else "",
                    "exactness_pass": ex.passed if ex else "",
                    "calibration_suite": cal.suite if cal else "",
                    "suite_revision": (cal.suite_revision or "") if cal else "",
                    "brier_formula": (cal.brier_formula or "") if cal else "",
                    "calibration_accuracy": cal.accuracy if cal else "",
                    "calibration_brier": cal.brier_score if cal else "",
                    "calibration_ece": cal.ece if cal else "",
                }
            )


def write_calibration_markdown(results: list[DecisionXResult], out_path: Path) -> None:
    """Emit the companion calibration, worst-case exactness across TPs, and state-forking table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str, str, str, str], list[DecisionXResult]] = defaultdict(list)
    for r in results:
        key = (r.model.id, r.model.precision, r.hardware.accelerator, r.engine.name, r.engine.version)
        grouped[key].append(r)

    lines = [
        "# DecisionX Companion Calibration & Exactness Table",
        "",
        "| Model | Precision | Accelerator | Engine | Worst Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |",
        "| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    formulas_seen: set[str] = set()
    for key in sorted(grouped):
        rows = grouped[key]
        r0 = rows[0]
        ex_list = [r.gates.exactness for r in rows if r.gates.exactness is not None]
        if ex_list:
            worst_ex = max(ex_list, key=lambda e: (not e.passed, e.max_tvd, e.mean_tvd))
            all_ex_pass = all(ex.passed for ex in ex_list)
            tvd_s = f"{worst_ex.max_tvd:.5f} / {worst_ex.mean_tvd:.5f} ({'PASS' if all_ex_pass else 'FAIL'})"
        else:
            tvd_s = "unverified"

        cal_list = [r.gates.calibration for r in rows if r.gates.calibration is not None]
        # Prefer public suite over builtin-triage-10, then largest num_cases
        cal = (
            max(cal_list, key=lambda c: (c.suite != "builtin-triage-10", c.num_cases))
            if cal_list
            else None
        )
        if cal:
            formulas_seen.add(cal.brier_formula or "legacy_v01")
            ce = f"{cal.confident_error_rate_at_0_9 * 100:.2f}%" if cal.confident_error_rate_at_0_9 is not None else "—"
            lines.append(
                f"| `{r0.model.id}` | `{r0.model.precision}` | `{r0.hardware.accelerator}` | "
                f"`{r0.engine.name} {r0.engine.version}` | {tvd_s} | `{cal.suite}` ({cal.num_cases}) | "
                f"{cal.accuracy * 100:.1f}% | {cal.brier_score:.5f} | {cal.ece:.4f} | {ce} |"
            )
        else:
            lines.append(
                f"| `{r0.model.id}` | `{r0.model.precision}` | `{r0.hardware.accelerator}` | "
                f"`{r0.engine.name} {r0.engine.version}` | {tvd_s} | — | — | — | — | — |"
            )

    if formulas_seen:
        formula_notes: list[str] = []
        if "symmetric_0_1" in formulas_seen:
            formula_notes.append("`symmetric_0_1` (`0.5 * sum_k (p_k - y_k)^2`, bounded in `[0, 1]`)")
        for f_name in sorted(formulas_seen - {"symmetric_0_1"}):
            if f_name == "legacy_v01":
                formula_notes.append("`legacy_v01` (v0.1 unhalved multi-class `[0, 2]` — not directly comparable to `symmetric_0_1`)")
            else:
                formula_notes.append(f"`{f_name}`")
        lines.extend(["", f"> **Brier formula:** {', '.join(formula_notes)}."])

    # Append state-forking efficiency section keyed by (model, precision, accel, engine, version, tp, dp)
    has_cold = any(
        sf.cold_state_forking_speedup is not None
        for r in results
        if r.gates.exactness and r.gates.exactness.state_forking
        for sf in r.gates.exactness.state_forking
    )
    fork_grouped: dict[tuple[str, str, str, str, str, int, int], list[DecisionXResult]] = defaultdict(list)
    for r in results:
        fkey = (
            r.model.id,
            r.model.precision,
            r.hardware.accelerator,
            r.engine.name,
            r.engine.version,
            r.parallelism.tp,
            r.parallelism.dp,
        )
        fork_grouped[fkey].append(r)
    fork_rows: list[str] = []
    for fkey in sorted(fork_grouped):
        rows = fork_grouped[fkey]
        r0 = rows[0]
        tp_dp_s = f"TP={r0.parallelism.tp}×DP={r0.parallelism.dp}"
        seen_wids: dict[str, Any] = {}
        for r in rows:
            ex = r.gates.exactness
            if ex and ex.state_forking:
                for sf in ex.state_forking:
                    if sf.workload_id not in seen_wids or (
                        sf.cold_state_forking_speedup is not None
                        and seen_wids[sf.workload_id].cold_state_forking_speedup is None
                    ):
                        seen_wids[sf.workload_id] = sf
        for wid in sorted(seen_wids):
            sf = seen_wids[wid]
            if has_cold:
                cold_iso_s = f"{sf.cold_isolated_sum_ms:.1f} ms" if sf.cold_isolated_sum_ms is not None else "—"
                cold_spd_s = (
                    f"**{sf.cold_state_forking_speedup:.2f}x**"
                    if sf.cold_state_forking_speedup is not None
                    else "—"
                )
                fork_rows.append(
                    f"| `{r0.model.id}` | `{r0.model.precision}` | `{r0.hardware.accelerator}` | "
                    f"`{r0.engine.name} {r0.engine.version}` | `{tp_dp_s}` | `{sf.workload_id}` | "
                    f"{sf.questions_per_bundle} | {sf.bundled_mean_ms:.1f} ms | {sf.isolated_sum_mean_ms:.1f} ms | "
                    f"**{sf.measured_speedup:.2f}x** | {cold_iso_s} | {cold_spd_s} | "
                    f"{sf.theoretical_token_reduction:.2f}x | {sf.efficiency_ratio * 100:.1f}% |"
                )
            else:
                fork_rows.append(
                    f"| `{r0.model.id}` | `{r0.model.precision}` | `{r0.hardware.accelerator}` | "
                    f"`{r0.engine.name} {r0.engine.version}` | `{tp_dp_s}` | `{sf.workload_id}` | "
                    f"{sf.questions_per_bundle} | {sf.bundled_mean_ms:.1f} ms | {sf.isolated_sum_mean_ms:.1f} ms | "
                    f"**{sf.measured_speedup:.2f}x** | {sf.theoretical_token_reduction:.2f}x | {sf.efficiency_ratio * 100:.1f}% |"
                )
    if fork_rows:
        if has_cold:
            lines.extend(
                [
                    "",
                    "## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)",
                    "",
                    "| Model | Precision | Accelerator | Engine | TP×DP | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Cold Isolated Sum | Cold Speedup | Theoretical Token Reduction | Forking Efficiency |",
                    "| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                    *fork_rows,
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)",
                    "",
                    "| Model | Precision | Accelerator | Engine | TP×DP | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Theoretical Token Reduction | Forking Efficiency |",
                    "| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                    *fork_rows,
                ]
            )

    out_path.write_text("\n".join(lines) + "\n")


def _pareto_envelope(points: list[tuple[float, float, DecisionXResult]]) -> list[tuple[float, float, DecisionXResult]]:
    """Return strictly non-dominated empirical Pareto frontier (lower X latency, higher Y throughput)."""
    ordered = sorted(points, key=lambda t: (t[0], -t[1]))
    env: list[tuple[float, float, DecisionXResult]] = []
    best_y = -1.0
    for pt in ordered:
        if pt[1] > best_y + 1e-9:
            env.append(pt)
            best_y = pt[1]
    return env


def _clip_saturated_tail(
    env: list[tuple[float, float, DecisionXResult]],
    peak_ratio: float = 0.985,
    max_latency_mult: float = 1.25,
) -> list[tuple[float, float, DecisionXResult]]:
    """Clip pure queueing-delay tail points beyond 1.25x the latency of peak throughput."""
    if len(env) <= 2:
        return env
    y_peak = max(pt[1] for pt in env)
    x_peak = next((pt[0] for pt in env if pt[1] >= peak_ratio * y_peak), env[-1][0])
    cutoff_x = x_peak * max_latency_mult
    clipped = [pt for pt in env if pt[0] <= cutoff_x + 1e-9]
    return clipped if clipped else env[:1]


def _tp_tag(r: DecisionXResult) -> tuple[int, str]:
    if (
        r.parallelism.tp == 1
        and r.parallelism.dp > 1
        and r.hardware.physical_chips > 0
        and round(r.parallelism.dp / r.hardware.physical_chips) >= 2
    ):
        per_chip = int(round(r.parallelism.dp / r.hardware.physical_chips))
        return (1, f"TP=1 ({per_chip}xDP/chip)")
    if r.parallelism.dp == 1:
        return (r.parallelism.tp, f"TP={r.parallelism.tp}")
    return (r.parallelism.tp, f"TP={r.parallelism.tp} DP={r.parallelism.dp}")


def _style_axes(ax, dark: bool) -> None:
    bg = "#0f172a" if dark else "#ffffff"
    fg = "#e2e8f0" if dark else "#0f172a"
    grid = "#334155" if dark else "#e2e8f0"
    ax.set_facecolor(bg)
    ax.figure.set_facecolor(bg)
    ax.tick_params(colors=fg, labelsize=9)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(grid)
    ax.grid(True, linestyle="--", linewidth=0.6, color=grid, alpha=0.7)


def _format_ms_tick(val: float, _pos: int = 0) -> str:
    if val >= 1000:
        sec = val / 1000.0
        return f"{int(sec)}s" if abs(sec - round(sec)) < 1e-6 else f"{sec:g}s"
    return f"{int(round(val))}ms"


def _format_ms_label(val: float) -> str:
    if val >= 1000:
        return f"{val / 1000.0:.2f}s"
    return f"{int(round(val))}ms"


def _nice_log_ticks(xmin: float, xmax: float) -> list[float]:
    candidates = [
        10, 20, 25, 50, 75, 100, 150, 200, 250, 300, 500, 750,
        1000, 1500, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000,
    ]
    in_range = [c for c in candidates if xmin <= c <= xmax]
    # Thin out ticks if too crowded on log scale
    selected: list[float] = []
    for c in in_range:
        if not selected or math.log10(c) - math.log10(selected[-1]) >= 0.28:
            selected.append(c)
    return selected


def _short_tp_tag(r: DecisionXResult) -> str:
    if (
        r.parallelism.tp == 1
        and r.parallelism.dp > 1
        and r.hardware.physical_chips > 0
        and round(r.parallelism.dp / r.hardware.physical_chips) >= 2
    ):
        per_chip = int(round(r.parallelism.dp / r.hardware.physical_chips))
        return f"TP=1 ({per_chip}xDP)"
    return f"TP={r.parallelism.tp}"


def _short_stack_label(accel: str, eng: str, ver: str) -> str:
    accel_nice = _short_accel_name(accel)
    eng_nice = eng if ver == "unknown" else f"{eng} {ver}"
    return f"{accel_nice} · {eng_nice}"


TP_MARKERS: dict[int, str] = {1: "o", 2: "s", 4: "^", 8: "D", 16: "P"}


def _select_peak_throughput(srows: list[DecisionXResult]) -> DecisionXResult:
    """Aggregate repeated trials via median, then select peak closed-loop throughput."""
    agg = _aggregate_trials(srows)
    closed_s = [r for r in agg if r.workload.mode == "closed_loop"] or agg
    return max(closed_s, key=lambda r: r.metrics.decisions_per_sec_per_chip)


def _select_pareto_points(srows: list[DecisionXResult]) -> list[tuple[float, float, DecisionXResult]]:
    """Aggregate repeated trials via median, then extract strictly non-dominated closed-loop (c >= DP) Pareto frontier."""
    agg = _aggregate_trials(srows)
    closed = [r for r in agg if r.workload.mode == "closed_loop"]
    pool = closed if closed else agg

    # Drop under-utilized c < DP runs per (TP, DP) when c >= DP runs exist
    by_tp: dict[tuple[int, int], list[DecisionXResult]] = defaultdict(list)
    for r in pool:
        by_tp[(r.parallelism.tp, r.parallelism.dp)].append(r)

    filtered: list[DecisionXResult] = []
    for (_tp, dp), trows in by_tp.items():
        active = [r for r in trows if r.workload.concurrency >= dp]
        use = active if active else trows
        pts = [(r.metrics.latency_p95_ms, r.metrics.decisions_per_sec_per_chip, r) for r in use]
        clipped = _clip_saturated_tail(_pareto_envelope(pts), peak_ratio=0.985, max_latency_mult=1.20)
        filtered.extend(pt[2] for pt in clipped)

    all_pts = [(r.metrics.latency_p95_ms, r.metrics.decisions_per_sec_per_chip, r) for r in filtered]
    return _pareto_envelope(all_pts)


def plot_pareto_charts(results: list[DecisionXResult], out_dir: Path) -> list[Path]:
    """Generate both clean visual suites per (model_id, precision) in light & dark themes:
    1. `decisionx_{model}_{prec}_{theme}.png`: 2-row Throughput + Latency horizontal bar dashboard.
    2. `decisionx_{model}_{prec}_pareto_{theme}.png`: Clean InferenceX-style log-X Pareto frontier
       (Color = Chip + Engine, Marker Shape = TP, zero floating text labels).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    by_model_prec: dict[tuple[str, str], list[DecisionXResult]] = defaultdict(list)
    for r in results:
        by_model_prec[(r.model.id, r.model.precision)].append(r)

    for (model_id, precision), mrows in sorted(by_model_prec.items()):
        present_wls = [wid for wid in WORKLOADS if any(r.workload.id == wid for r in mrows)]
        if not present_wls:
            continue
        safe_model = model_id.replace("/", "_").replace(".", "_")

        all_stacks = sorted({(r.hardware.accelerator, r.engine.name, r.engine.version) for r in mrows})
        stack_colors = _assign_stack_colors(all_stacks)
        accel_eng_counts: dict[tuple[str, str], int] = defaultdict(int)
        for accel, eng, _ver in all_stacks:
            accel_eng_counts[(accel, eng)] += 1
        all_tps = sorted({r.parallelism.tp for r in mrows})
        all_verified = all(r.gates.all_hard_gates_pass for r in mrows)

        for dark in (False, True):
            theme = "dark" if dark else "light"
            n_cols = len(present_wls)
            fg = "#e2e8f0" if dark else "#0f172a"
            sub_fg = "#94a3b8" if dark else "#475569"
            leg_bg = "#1e293b" if dark else "#f8fafc"
            leg_ec = "#334155" if dark else "#cbd5e1"
            bar_bg = "#1e293b" if dark else "#f1f5f9"
            grid_col = "#334155" if dark else "#e2e8f0"

            # =================================================================
            # 1. Clean 2-Row Bar Dashboard: Peak Throughput + Lowest Latency
            # =================================================================
            bar_h = max(6.4, 4.6 + 0.52 * len(all_stacks))
            fig_b, axes_b = plt.subplots(
                2,
                n_cols,
                figsize=(6.8 * n_cols, bar_h),
                dpi=180,
                squeeze=False,
                gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.42, "wspace": 0.14},
            )
            max_y_label_len = 0
            has_multi_trial = False

            for idx, wid in enumerate(present_wls):
                ax_t = axes_b[0][idx]
                ax_l = axes_b[1][idx]
                _style_axes(ax_t, dark)
                _style_axes(ax_l, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                by_stack: dict[tuple[str, str, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

                t_entries: list[tuple[str, float, str, str, float | None, float | None]] = []
                l_entries: list[tuple[str, float, float, str, str, float | None, float | None]] = []
                for sk in all_stacks:
                    if sk not in by_stack:
                        continue
                    srows = by_stack[sk]
                    accel, eng, ver = sk
                    accel_short = _short_accel_name(accel)
                    if accel_eng_counts[(accel, eng)] > 1 and ver != "unknown":
                        short_name = f"{accel_short} · {eng} {ver}"
                    else:
                        short_name = f"{accel_short} · {eng}"
                    max_y_label_len = max(max_y_label_len, len(short_name))
                    col = stack_colors[sk]

                    best_tput = _select_peak_throughput(srows)
                    t_stats = best_tput.metadata.get("trial_stats") or {}
                    if t_stats.get("num_trials", 1) > 1:
                        has_multi_trial = True
                    t_min = float(t_stats["tput_min"]) if t_stats.get("num_trials", 1) > 1 else None
                    t_max = float(t_stats["tput_max"]) if t_stats.get("num_trials", 1) > 1 else None
                    t_entries.append((
                        short_name,
                        best_tput.metrics.decisions_per_sec_per_chip,
                        col,
                        _short_tp_tag(best_tput),
                        t_min,
                        t_max,
                    ))

                    # Lowest latency from median-aggregated closed-loop sweeps (fallback to all)
                    agg_s = _aggregate_trials(srows)
                    closed_s = [r for r in agg_s if r.workload.mode == "closed_loop"] or agg_s
                    best_lat = min(closed_s, key=lambda r: r.metrics.latency_p50_ms)
                    l_stats = best_lat.metadata.get("trial_stats") or {}
                    if l_stats.get("num_trials", 1) > 1:
                        has_multi_trial = True
                    l_min = float(l_stats["p50_min"]) if l_stats.get("num_trials", 1) > 1 else None
                    l_max = float(l_stats["p50_max"]) if l_stats.get("num_trials", 1) > 1 else None
                    l_entries.append((
                        short_name,
                        best_lat.metrics.latency_p50_ms,
                        best_lat.metrics.latency_p95_ms,
                        col,
                        _short_tp_tag(best_lat),
                        l_min,
                        l_max,
                    ))

                y_pos = list(range(len(t_entries)))[::-1]

                # Row 1: Peak Throughput (Higher = Better)
                tmax = max((max(e[1], e[5] or e[1]) for e in t_entries), default=10.0)
                ax_t.set_xlim(0, tmax * 1.46)
                ax_t.grid(True, axis="x", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.7)
                ax_t.grid(False, axis="y")
                ax_t.set_axisbelow(True)
                for yp, (_sn, val, col, tp_lbl, t_min, t_max) in zip(y_pos, t_entries):
                    ax_t.barh(yp, tmax * 1.46, height=0.56, color=bar_bg, alpha=0.45, zorder=1)
                    ax_t.barh(yp, val, height=0.56, color=col, alpha=0.92, zorder=3)
                    end_x = val
                    if t_min is not None and t_max is not None and t_max > t_min + 1e-6:
                        ax_t.errorbar(
                            val,
                            yp,
                            xerr=[[max(0.0, val - t_min)], [max(0.0, t_max - val)]],
                            fmt="none",
                            ecolor=fg,
                            elinewidth=1.2,
                            capsize=3.0,
                            zorder=5,
                        )
                        end_x = max(val, t_max)
                    v_txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
                    ax_t.text(
                        end_x + tmax * 0.025,
                        yp,
                        f"{v_txt} d/s/c ({tp_lbl})",
                        va="center",
                        ha="left",
                        fontsize=8.2,
                        fontweight="bold",
                        color=fg,
                        zorder=4,
                    )
                ax_t.set_yticks(y_pos)
                ax_t.set_yticklabels([e[0] for e in t_entries] if idx == 0 else [], fontsize=8.8, fontweight="bold", color=fg)
                ax_t.tick_params(axis="y", length=0)
                ax_t.set_title(WORKLOADS[wid].display_name, fontsize=11.0, fontweight="bold", pad=12)
                ax_t.set_xlabel("Peak Throughput (Decisions / sec / Chip · Higher = Better)", fontsize=8.8)

                # Row 2: Min Single-Request Latency p50 (solid) + p95 (translucent cap) (Lower = Better)
                lmax = max((max(e[1], e[2], e[6] or e[1]) for e in l_entries), default=100.0)
                ax_l.set_xlim(0, lmax * 1.72)
                ax_l.grid(True, axis="x", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.7)
                ax_l.grid(False, axis="y")
                ax_l.set_axisbelow(True)
                for yp, (_sn, p50, p95, col, tp_lbl, l_min, l_max) in zip(y_pos, l_entries):
                    ax_l.barh(yp, lmax * 1.72, height=0.56, color=bar_bg, alpha=0.45, zorder=1)
                    if p95 > p50 * 1.01:
                        ax_l.barh(yp, p95, height=0.56, color=col, alpha=0.30, zorder=2)
                    ax_l.barh(yp, p50, height=0.56, color=col, alpha=0.92, zorder=3)
                    bar_end = max(p50, p95)
                    if l_min is not None and l_max is not None and l_max > l_min + 1e-6:
                        ax_l.errorbar(
                            p50,
                            yp,
                            xerr=[[max(0.0, p50 - l_min)], [max(0.0, l_max - p50)]],
                            fmt="none",
                            ecolor=fg,
                            elinewidth=1.2,
                            capsize=3.0,
                            zorder=5,
                        )
                        bar_end = max(bar_end, l_max)
                    p50_s = _format_ms_label(p50)
                    p95_s = _format_ms_label(p95)
                    if p95_s == p50_s or abs(p95 - p50) / max(p50, 1.0) < 0.03:
                        lat_txt = f"{p50_s} ({tp_lbl})"
                    else:
                        lat_txt = f"{p50_s} / {p95_s} p95 ({tp_lbl})"
                    ax_l.text(
                        bar_end + lmax * 0.025,
                        yp,
                        lat_txt,
                        va="center",
                        ha="left",
                        fontsize=8.1,
                        fontweight="bold",
                        color=fg,
                        zorder=4,
                    )
                ax_l.set_yticks(y_pos)
                ax_l.set_yticklabels([e[0] for e in l_entries] if idx == 0 else [], fontsize=8.8, fontweight="bold", color=fg)
                ax_l.tick_params(axis="y", length=0)
                ax_l.set_xlabel("Lowest Latency: Solid = p50, Faded = p95 (ms · Lower = Better)", fontsize=8.8)

            fig_b.suptitle(
                f"DecisionX Summary — {model_id} ({precision.upper()})",
                fontsize=13.4,
                fontweight="bold",
                color=fg,
                y=0.98,
            )
            whisker_note = "  ·  Bars = Median, Whiskers = Min–Max" if has_multi_trial else ""
            track_note = "Gate 1 Verified" if all_verified else "Experimental Track"
            if n_cols == 1:
                sub_b = (
                    "Top: Peak Throughput/Chip (Higher = Better)  ·  Bottom: Lowest Latency (Lower = Better)\n"
                    f"0 Failed Requests  ·  {track_note}{whisker_note}"
                )
                sub_y = 0.922
            else:
                sub_b = (
                    f"Top: Peak {'Verified ' if all_verified else ''}Throughput per Physical Chip (Higher = Better)  ·  "
                    f"Bottom: Lowest Single-Request Latency (Lower = Better){whisker_note}  ·  0 Failed Requests  ·  {track_note}"
                )
                sub_y = 0.935
            fig_b.text(0.5, sub_y, sub_b, ha="center", fontsize=8.4 if n_cols == 1 else 8.6, color=sub_fg)
            fig_w_b = 6.8 * n_cols
            left_b = min(0.38, max(0.115, (0.42 + max_y_label_len * 0.088) / fig_w_b))
            fig_b.subplots_adjust(left=left_b, right=0.985, top=0.87, bottom=0.085)

            out_bar = out_dir / f"decisionx_{safe_model}_{precision}_{theme}.png"
            fig_b.savefig(out_bar, facecolor=fig_b.get_facecolor())
            plt.close(fig_b)
            generated.append(out_bar)

            # =================================================================
            # 2. Clean InferenceX-Style Log-X Pareto Frontier (Zero Floating Labels)
            #    Color = Chip + Engine, Marker Shape = Tensor Parallelism
            # =================================================================
            est_handles = len(all_stacks) + len(all_tps)
            est_ncol = min(est_handles, 5 if est_handles <= 5 else 4) if est_handles > 0 else 1
            est_rows = max(1, math.ceil(est_handles / max(est_ncol, 1)))
            pareto_h = 5.6 + max(0, est_rows - 1) * 0.42

            fig_p, axes_p = plt.subplots(
                1,
                n_cols,
                figsize=(6.8 * n_cols, pareto_h),
                dpi=180,
                squeeze=False,
                gridspec_kw={"wspace": 0.16},
            )
            stack_handles: list[Line2D] = []
            seen_stacks: set[tuple[str, str, str]] = set()
            all_rows_by_stack: dict[tuple[str, str, str], list[DecisionXResult]] = defaultdict(list)
            for r in mrows:
                all_rows_by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

            for idx, wid in enumerate(present_wls):
                ax = axes_p[0][idx]
                _style_axes(ax, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                by_stack = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

                frontiers: list[tuple[tuple[str, str, str], list[DecisionXResult], list[tuple[float, float, DecisionXResult]]]] = []
                for sk in all_stacks:
                    if sk not in by_stack:
                        continue
                    srows = by_stack[sk]
                    fr = _select_pareto_points(srows)
                    if fr:
                        frontiers.append((sk, srows, fr))

                all_x = [pt[0] for _, _, fr in frontiers for pt in fr]
                all_y = [pt[1] for _, _, fr in frontiers for pt in fr]
                xmin = max(min(all_x, default=10.0) * 0.72, 1.0)
                xmax = max(max(all_x, default=1000.0) * 1.32, xmin * 2.5)
                ymax = max(max(all_y, default=10.0) * 1.20, 10.0)

                ax.set_xscale("log")
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(0, ymax)
                ticks = _nice_log_ticks(xmin, xmax)
                if ticks:
                    ax.xaxis.set_major_locator(FixedLocator(ticks))
                    ax.xaxis.set_major_formatter(FuncFormatter(_format_ms_tick))
                    ax.xaxis.set_minor_locator(NullLocator())

                for sk, _srows, fr in frontiers:
                    accel, eng, ver = sk
                    col = stack_colors[sk]
                    lbl = _short_stack_label(accel, eng, ver)
                    sk_all_rows = all_rows_by_stack[sk]
                    if not all(r.gates.all_hard_gates_pass for r in sk_all_rows):
                        ex_thrs = [
                            r.gates.exactness.tvd_threshold
                            for r in sk_all_rows
                            if r.gates.exactness is not None and not r.gates.exactness.passed
                        ]
                        lbl += f" [TVD > {ex_thrs[0]:g}]" if ex_thrs else " [Experimental]"
                    if sk not in seen_stacks:
                        seen_stacks.add(sk)
                        stack_handles.append(
                            Line2D([0], [0], color=col, linewidth=2.8, label=lbl)
                        )

                    # Draw smooth Pareto line first
                    ax.plot(
                        [t[0] for t in fr],
                        [t[1] for t in fr],
                        linestyle="-",
                        linewidth=2.5,
                        color=col,
                        alpha=0.92,
                        zorder=4,
                    )
                    # Draw each point using its exact TP marker shape (zero floating text!)
                    for kx, ky, kr in fr:
                        mk = TP_MARKERS.get(kr.parallelism.tp, "X")
                        ax.scatter(
                            [kx],
                            [ky],
                            s=86,
                            marker=mk,
                            color=col,
                            edgecolors="#ffffff" if not dark else "#0f172a",
                            linewidths=1.2,
                            zorder=5,
                        )

                ax.set_xlabel("p95 Time to Decision (log scale, Left = Faster)", fontsize=9.4)
                if idx == 0:
                    ax.set_ylabel("Decisions / sec / Physical Chip\n(Higher = Better)", fontsize=9.4)
                ax.set_title(WORKLOADS[wid].display_name, fontsize=11.0, fontweight="bold", pad=10)

            fig_p.suptitle(
                f"DecisionX Pareto Frontier — {model_id} ({precision.upper()})",
                fontsize=13.4,
                fontweight="bold",
                color=fg,
                y=0.975,
            )
            sub_p = (
                "Higher & Further Left = Better  ·  Color = Chip & Engine  ·  Marker Shape = Tensor Parallelism  ·  Closed-Loop (c ≥ DP)  ·  Gate 1 Verified"
                if all_verified
                else "Higher & Further Left = Better  ·  Color = Chip & Engine  ·  Marker Shape = Tensor Parallelism  ·  Closed-Loop (c ≥ DP)  ·  Experimental Track"
            )
            fig_p.text(0.5, 0.925, sub_p, ha="center", fontsize=8.6, color=sub_fg)

            # Combined clean bottom legend: Color entries + Shape=TP entries
            tp_handles = [
                Line2D(
                    [0],
                    [0],
                    linestyle="None",
                    marker=TP_MARKERS.get(tp, "X"),
                    markersize=7.5,
                    markerfacecolor=sub_fg,
                    markeredgecolor=fg,
                    markeredgewidth=0.9,
                    label=f"TP={tp}",
                )
                for tp in all_tps
            ]
            all_handles = stack_handles + tp_handles
            ncol = min(len(all_handles), 5 if len(all_handles) <= 5 else 4) if all_handles else 1
            n_legend_rows = max(1, math.ceil(len(all_handles) / max(ncol, 1)))
            fig_p.legend(
                handles=all_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.015),
                ncol=ncol,
                frameon=True,
                facecolor=leg_bg,
                edgecolor=leg_ec,
                framealpha=0.94,
                fontsize=8.5,
                labelcolor=fg,
                columnspacing=1.6,
                handlelength=2.2,
            )
            bottom_p = min(0.42, 0.12 + 0.055 * n_legend_rows)
            fig_p.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=bottom_p)

            out_par = out_dir / f"decisionx_{safe_model}_{precision}_pareto_{theme}.png"
            fig_p.savefig(out_par, facecolor=fig_p.get_facecolor())
            plt.close(fig_p)
            generated.append(out_par)

    return generated
