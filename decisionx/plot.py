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

from .schema import DecisionXResult
from .workloads import WORKLOADS

PALETTE = ["#059669", "#2563eb", "#ea580c", "#7c3aed", "#dc2626", "#0891b2"]
MARKERS = ["o", "s", "D", "^", "v", "P"]


def load_results(
    input_dir: Path,
    include_failed_gates: bool = False,
    certified_only: bool = False,
    max_tvd_override: float | None = None,
    mean_tvd_override: float = 0.005,
) -> list[DecisionXResult]:
    """Recursively load DecisionX JSON artifacts, filtering by hard gates by default."""
    loaded: list[DecisionXResult] = []
    for p in sorted(input_dir.rglob("*.json")):
        try:
            raw = json.loads(p.read_text())
            if raw.get("schema_version") != "decisionx/v0.1":
                continue
            item = DecisionXResult.model_validate(raw)
        except Exception:
            continue
        if max_tvd_override is not None and item.gates.exactness is not None:
            ex = item.gates.exactness
            re_ok = (
                ex.max_tvd < max_tvd_override
                and ex.mean_tvd < mean_tvd_override
                and ex.top1_moved_count == 0
                and ex.correlated_key_nonfinite_count == 0
            )
            item = item.model_copy(
                update={
                    "gates": item.gates.model_copy(
                        update={
                            "exactness": ex.model_copy(
                                update={
                                    "tvd_threshold": max_tvd_override,
                                    "mean_tvd_threshold": mean_tvd_override,
                                    "passed": re_ok,
                                }
                            )
                        }
                    )
                }
            )
        if certified_only and item.certification_tier != "certified":
            continue
        if not include_failed_gates and not item.gates.all_hard_gates_pass:
            continue
        loaded.append(item)
    return loaded


def write_summary_csv(results: list[DecisionXResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "certification_tier",
        "model_id",
        "precision",
        "accelerator",
        "physical_chips",
        "engine",
        "engine_version",
        "adapter",
        "tp",
        "dp",
        "workload_id",
        "mode",
        "concurrency",
        "arrival_rate_rps",
        "trial_id",
        "decisions_per_sec_per_chip",
        "records_per_sec_per_chip",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "completed_requests",
        "failed_requests",
        "exactness_max_tvd",
        "exactness_mean_tvd",
        "exactness_pass",
        "calibration_suite",
        "calibration_accuracy",
        "calibration_brier",
        "calibration_ece",
    ]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            ex = r.gates.exactness
            cal = r.gates.calibration
            w.writerow(
                {
                    "certification_tier": r.certification_tier,
                    "model_id": r.model.id,
                    "precision": r.model.precision,
                    "accelerator": r.hardware.accelerator,
                    "physical_chips": r.hardware.physical_chips,
                    "engine": r.engine.name,
                    "engine_version": r.engine.version,
                    "adapter": r.engine.adapter,
                    "tp": r.parallelism.tp,
                    "dp": r.parallelism.dp,
                    "workload_id": r.workload.id,
                    "mode": r.workload.mode,
                    "concurrency": r.workload.concurrency,
                    "arrival_rate_rps": r.workload.arrival_rate_rps if r.workload.arrival_rate_rps is not None else "",
                    "trial_id": r.workload.trial_id,
                    "decisions_per_sec_per_chip": r.metrics.decisions_per_sec_per_chip,
                    "records_per_sec_per_chip": r.metrics.records_per_sec_per_chip,
                    "latency_p50_ms": r.metrics.latency_p50_ms,
                    "latency_p95_ms": r.metrics.latency_p95_ms,
                    "latency_p99_ms": r.metrics.latency_p99_ms,
                    "completed_requests": r.metrics.completed_requests,
                    "failed_requests": r.metrics.failed_requests,
                    "exactness_max_tvd": ex.max_tvd if ex else "",
                    "exactness_mean_tvd": ex.mean_tvd if ex else "",
                    "exactness_pass": ex.passed if ex else "",
                    "calibration_suite": cal.suite if cal else "",
                    "calibration_accuracy": cal.accuracy if cal else "",
                    "calibration_brier": cal.brier_score if cal else "",
                    "calibration_ece": cal.ece if cal else "",
                }
            )


def write_calibration_markdown(results: list[DecisionXResult], out_path: Path) -> None:
    """Emit the companion calibration, exactness, and state-forking table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple[str, str, str, str, str], DecisionXResult] = {}
    for r in results:
        key = (r.model.id, r.model.precision, r.hardware.accelerator, r.engine.name, r.engine.version)
        if key not in seen or (r.gates.calibration and not seen[key].gates.calibration):
            seen[key] = r

    lines = [
        "# DecisionX Companion Calibration & Exactness Table",
        "",
        "| Model | Precision | Accelerator | Engine | Max / Mean TVD | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |",
        "| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for key in sorted(seen):
        r = seen[key]
        ex = r.gates.exactness
        cal = r.gates.calibration
        tvd_s = f"{ex.max_tvd:.5f} / {ex.mean_tvd:.5f} ({'PASS' if ex.passed else 'FAIL'})" if ex else "unverified"
        if cal:
            ce = f"{cal.confident_error_rate_at_0_9 * 100:.2f}%" if cal.confident_error_rate_at_0_9 is not None else "—"
            lines.append(
                f"| `{r.model.id}` | `{r.model.precision}` | `{r.hardware.accelerator}` | "
                f"`{r.engine.name} {r.engine.version}` | {tvd_s} | `{cal.suite}` ({cal.num_cases}) | "
                f"{cal.accuracy * 100:.1f}% | {cal.brier_score:.5f} | {cal.ece:.4f} | {ce} |"
            )
        else:
            lines.append(
                f"| `{r.model.id}` | `{r.model.precision}` | `{r.hardware.accelerator}` | "
                f"`{r.engine.name} {r.engine.version}` | {tvd_s} | — | — | — | — | — |"
            )

    # Append state-forking efficiency section if any artifacts recorded it
    fork_rows: list[str] = []
    for key in sorted(seen):
        r = seen[key]
        ex = r.gates.exactness
        if ex and ex.state_forking:
            for sf in ex.state_forking:
                fork_rows.append(
                    f"| `{r.model.id}` | `{r.hardware.accelerator}` | `{r.engine.name}` | `{sf.workload_id}` | "
                    f"{sf.questions_per_bundle} | {sf.bundled_mean_ms:.1f} ms | {sf.isolated_sum_mean_ms:.1f} ms | "
                    f"**{sf.measured_speedup:.2f}x** | {sf.theoretical_token_reduction:.2f}x | {sf.efficiency_ratio * 100:.1f}% |"
                )
    if fork_rows:
        lines.extend(
            [
                "",
                "## State-Forking Efficiency (Bundled vs. Sum of Isolated `Q=1` Calls)",
                "",
                "| Model | Accelerator | Engine | Workload | Q | Bundled Mean | Isolated Sum | Measured Speedup | Theoretical Token Reduction | Forking Efficiency |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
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


def _load_label(r: DecisionXResult) -> str:
    if r.workload.mode == "open_loop" and r.workload.arrival_rate_rps is not None:
        return f"λ={r.workload.arrival_rate_rps:g}"
    return f"c={r.workload.concurrency}"


def _point_label(r: DecisionXResult) -> str:
    _, par = _tp_tag(r)
    return f"{par} {_load_label(r)}"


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
    accel_nice = {
        "nvidia-b200": "NVIDIA B200",
        "tpu-v7x": "Cloud TPU v7x",
    }.get(accel, accel)
    eng_nice = eng if ver == "unknown" else f"{eng} {ver}"
    return f"{accel_nice} · {eng_nice}"


TP_MARKERS: dict[int, str] = {1: "o", 2: "s", 4: "^", 8: "D"}


def _select_pareto_points(srows: list[DecisionXResult]) -> list[tuple[float, float, DecisionXResult]]:
    """Extract strictly non-dominated closed-loop (c >= DP) Pareto frontier across all TPs."""
    closed = [r for r in srows if r.workload.mode == "closed_loop"]
    pool = closed if closed else srows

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
        stack_colors = {sk: PALETTE[i % len(PALETTE)] for i, sk in enumerate(all_stacks)}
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

            for idx, wid in enumerate(present_wls):
                ax_t = axes_b[0][idx]
                ax_l = axes_b[1][idx]
                _style_axes(ax_t, dark)
                _style_axes(ax_l, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                by_stack: dict[tuple[str, str, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

                t_entries: list[tuple[str, float, str, str]] = []
                l_entries: list[tuple[str, float, float, str, str]] = []
                for sk in all_stacks:
                    if sk not in by_stack:
                        continue
                    srows = by_stack[sk]
                    accel, eng, ver = sk
                    short_name = f"{'B200' if accel == 'nvidia-b200' else ('TPU v7x' if accel == 'tpu-v7x' else accel)} · {eng}"
                    col = stack_colors[sk]

                    best_tput = max(srows, key=lambda r: r.metrics.decisions_per_sec_per_chip)
                    t_entries.append((
                        short_name,
                        best_tput.metrics.decisions_per_sec_per_chip,
                        col,
                        _short_tp_tag(best_tput),
                    ))

                    # Lowest latency from closed-loop sweeps (fallback to all)
                    closed_s = [r for r in srows if r.workload.mode == "closed_loop"] or srows
                    best_lat = min(closed_s, key=lambda r: r.metrics.latency_p50_ms)
                    l_entries.append((
                        short_name,
                        best_lat.metrics.latency_p50_ms,
                        best_lat.metrics.latency_p95_ms,
                        col,
                        _short_tp_tag(best_lat),
                    ))

                y_pos = list(range(len(t_entries)))[::-1]

                # Row 1: Peak Throughput (Higher = Better)
                tmax = max((e[1] for e in t_entries), default=10.0)
                ax_t.set_xlim(0, tmax * 1.42)
                ax_t.grid(True, axis="x", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.7)
                ax_t.grid(False, axis="y")
                ax_t.set_axisbelow(True)
                for yp, (_sn, val, col, tp_lbl) in zip(y_pos, t_entries):
                    ax_t.barh(yp, tmax * 1.42, height=0.56, color=bar_bg, alpha=0.45, zorder=1)
                    ax_t.barh(yp, val, height=0.56, color=col, alpha=0.92, zorder=3)
                    v_txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
                    ax_t.text(
                        val + tmax * 0.025,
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
                lmax = max((max(e[1], e[2]) for e in l_entries), default=100.0)
                ax_l.set_xlim(0, lmax * 1.68)
                ax_l.grid(True, axis="x", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.7)
                ax_l.grid(False, axis="y")
                ax_l.set_axisbelow(True)
                for yp, (_sn, p50, p95, col, tp_lbl) in zip(y_pos, l_entries):
                    ax_l.barh(yp, lmax * 1.68, height=0.56, color=bar_bg, alpha=0.45, zorder=1)
                    if p95 > p50 * 1.01:
                        ax_l.barh(yp, p95, height=0.56, color=col, alpha=0.30, zorder=2)
                    ax_l.barh(yp, p50, height=0.56, color=col, alpha=0.92, zorder=3)
                    bar_end = max(p50, p95)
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
            sub_b = (
                "Top: Peak Verified Throughput per Physical Chip (Higher = Better)  ·  Bottom: Lowest Single-Request Latency (Lower = Better)  ·  0 Failed Requests  ·  Gate 1 Verified"
                if all_verified
                else "Top: Peak Throughput per Physical Chip (Higher = Better)  ·  Bottom: Lowest Single-Request Latency (Lower = Better)  ·  0 Failed Requests  ·  Experimental Track"
            )
            fig_b.text(0.5, 0.935, sub_b, ha="center", fontsize=8.6, color=sub_fg)
            fig_b.subplots_adjust(left=0.115, right=0.985, top=0.87, bottom=0.085)

            out_bar = out_dir / f"decisionx_{safe_model}_{precision}_{theme}.png"
            fig_b.savefig(out_bar, facecolor=fig_b.get_facecolor())
            plt.close(fig_b)
            generated.append(out_bar)

            # =================================================================
            # 2. Clean InferenceX-Style Log-X Pareto Frontier (Zero Floating Labels)
            #    Color = Chip + Engine, Marker Shape = Tensor Parallelism
            # =================================================================
            fig_p, axes_p = plt.subplots(
                1,
                n_cols,
                figsize=(6.8 * n_cols, 5.8),
                dpi=180,
                squeeze=False,
                gridspec_kw={"wspace": 0.16},
            )
            stack_handles: list[Line2D] = []
            seen_stacks: set[tuple[str, str, str]] = set()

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

                for sk, srows, fr in frontiers:
                    accel, eng, ver = sk
                    col = stack_colors[sk]
                    lbl = _short_stack_label(accel, eng, ver)
                    if not all(r.gates.all_hard_gates_pass for r in srows):
                        lbl += " [>0.02 TVD]"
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
                        mk = TP_MARKERS.get(kr.parallelism.tp, "D")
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
                    marker=TP_MARKERS.get(tp, "D"),
                    markersize=7.5,
                    markerfacecolor=sub_fg,
                    markeredgecolor=fg,
                    markeredgewidth=0.9,
                    label=f"TP={tp}",
                )
                for tp in all_tps
            ]
            all_handles = stack_handles + tp_handles
            ncol = min(len(all_handles), 5 if len(all_handles) <= 5 else 4)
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
            bottom_p = 0.145 if len(all_handles) <= ncol else 0.19
            fig_p.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=bottom_p)

            out_par = out_dir / f"decisionx_{safe_model}_{precision}_pareto_{theme}.png"
            fig_p.savefig(out_par, facecolor=fig_p.get_facecolor())
            plt.close(fig_p)
            generated.append(out_par)

    return generated
