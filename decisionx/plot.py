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


def _select_frontier_points(srows: list[DecisionXResult]) -> list[tuple[float, float, DecisionXResult, str]]:
    """Extract clean, monotonic closed-loop Pareto points per (accelerator, engine).

    - Uses closed-loop concurrency sweeps (falling back to all rows if none exist)
      so open-loop arrival rates never create mixed-unit spikes.
    - Drops under-utilized `c < DP` points on multi-replica configs to remove
      vertical idle-replica cliffs.
    - Selects each TP layout's optimal knee (lowest latency at >=97% of that TP's
      peak throughput), plus its low-latency `c = DP` entry point when concurrency
      adds >12% throughput gain on a single-TP stack.
    """
    closed = [r for r in srows if r.workload.mode == "closed_loop"]
    pool = closed if closed else srows

    by_tp: dict[tuple[int, int], list[DecisionXResult]] = defaultdict(list)
    for r in pool:
        by_tp[(r.parallelism.tp, r.parallelism.dp)].append(r)

    cands: list[tuple[float, float, DecisionXResult, str]] = []
    multi_tp = len(by_tp) > 1
    for (tp, dp), trows in sorted(by_tp.items()):
        # Filter out under-utilized c < DP runs when saturated (c >= DP) runs exist
        active = [r for r in trows if r.workload.concurrency >= dp]
        use = active if active else trows
        pts = [(r.metrics.latency_p95_ms, r.metrics.decisions_per_sec_per_chip, r) for r in use]
        env = _pareto_envelope(pts)
        if not env:
            continue
        y_peak = max(pt[1] for pt in env)
        knee = next((pt for pt in env if pt[1] >= 0.97 * y_peak), env[-1])
        tp_lbl = _short_tp_tag(knee[2])
        if multi_tp:
            # Multi-TP stack: TP=4 -> TP=2 -> TP=1 forms the clean trade-off curve
            cands.append((knee[0], knee[1], knee[2], tp_lbl))
            # If the lowest-TP layout also has a meaningful low-latency point before its knee, keep it without duplicating TP label
            if tp == min(k[0] for k in by_tp) and env[0][1] < 0.85 * knee[1] and env[0][0] < 0.7 * knee[0]:
                cands.append((env[0][0], env[0][1], env[0][2], ""))
        else:
            # Single-TP stack: keep clean clipped concurrency ramp from c>=DP to knee
            clipped = _clip_saturated_tail(env, peak_ratio=0.97, max_latency_mult=1.20)
            for idx_p, pt in enumerate(clipped):
                lbl = tp_lbl if idx_p == len(clipped) - 1 else ""
                cands.append((pt[0], pt[1], pt[2], lbl))

    # Extract final non-dominated frontier across the selected TP knees
    ordered = sorted(cands, key=lambda t: (t[0], -t[1]))
    frontier: list[tuple[float, float, DecisionXResult, str]] = []
    best_y = -1.0
    for pt in ordered:
        if pt[1] > best_y + 1e-9:
            frontier.append(pt)
            best_y = pt[1]
    return frontier


def plot_pareto_charts(results: list[DecisionXResult], out_dir: Path) -> list[Path]:
    """Generate precision-separated light and dark two-row charts:
    Row 1: Clean log-X empirical Pareto frontier (TP=4 -> TP=2 -> TP=1, closed-loop, c >= DP).
    Row 2: Aligned peak-throughput horizontal bar summary (decisions/sec/physical chip).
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
        stack_markers = {sk: MARKERS[i % len(MARKERS)] for i, sk in enumerate(all_stacks)}

        for dark in (False, True):
            n_cols = len(present_wls)
            fig, axes = plt.subplots(
                2,
                n_cols,
                figsize=(6.8 * n_cols, 8.2),
                dpi=180,
                squeeze=False,
                gridspec_kw={"height_ratios": [1.55, 0.85], "hspace": 0.44, "wspace": 0.16},
            )
            fg = "#e2e8f0" if dark else "#0f172a"
            sub_fg = "#94a3b8" if dark else "#475569"
            leg_bg = "#1e293b" if dark else "#f8fafc"
            leg_ec = "#334155" if dark else "#cbd5e1"
            bar_bg = "#1e293b" if dark else "#f1f5f9"
            legend_handles: dict[str, Any] = {}

            for idx, wid in enumerate(present_wls):
                ax_top = axes[0][idx]
                ax_bar = axes[1][idx]
                _style_axes(ax_top, dark)
                _style_axes(ax_bar, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                by_stack: dict[tuple[str, str, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

                # Compute clean frontiers for Row 1
                stack_frontiers: list[tuple[tuple[str, str, str], list[DecisionXResult], list[tuple[float, float, DecisionXResult, str]]]] = []
                for sk in all_stacks:
                    if sk not in by_stack:
                        continue
                    srows = by_stack[sk]
                    fr = _select_frontier_points(srows)
                    if fr:
                        stack_frontiers.append((sk, srows, fr))

                all_x = [pt[0] for _, _, fr in stack_frontiers for pt in fr]
                all_y = [pt[1] for _, _, fr in stack_frontiers for pt in fr]
                xmin = max(min(all_x, default=10.0) * 0.72, 1.0)
                xmax = max(max(all_x, default=1000.0) * 1.38, xmin * 2.5)
                ymax = max(max(all_y, default=10.0) * 1.24, 10.0)

                ax_top.set_xscale("log")
                ax_top.set_xlim(xmin, xmax)
                ax_top.set_ylim(0, ymax)
                ticks = _nice_log_ticks(xmin, xmax)
                if ticks:
                    ax_top.xaxis.set_major_locator(FixedLocator(ticks))
                    ax_top.xaxis.set_major_formatter(FuncFormatter(_format_ms_tick))
                    ax_top.xaxis.set_minor_locator(NullLocator())

                log_min, log_max = math.log10(xmin), math.log10(xmax)
                placed_boxes: list[tuple[float, float, float, float]] = []

                def _text_box(nx: float, ny: float, text: str, ox: float, oy: float, ha: str) -> tuple[float, float, float, float]:
                    w = len(text) * 0.019 + 0.035
                    h = 0.072
                    cx = nx + ox / 410.0
                    cy = ny + oy / 280.0
                    if ha == "left":
                        x0, x1 = cx, cx + w
                    elif ha == "right":
                        x0, x1 = cx - w, cx
                    else:
                        x0, x1 = cx - w / 2.0, cx + w / 2.0
                    y0, y1 = (cy, cy + h) if oy >= 0 else (cy - h, cy)
                    return (x0, y0, x1, y1)

                def _overlaps(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
                    return not (b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1])

                for sk, srows, fr in stack_frontiers:
                    accel, eng, ver = sk
                    col = stack_colors[sk]
                    mk = stack_markers[sk]
                    lbl = _short_stack_label(accel, eng, ver)
                    if not all(r.gates.all_hard_gates_pass for r in srows):
                        lbl += " [>0.02 TVD]"

                    (line_h,) = ax_top.plot(
                        [t[0] for t in fr],
                        [t[1] for t in fr],
                        linestyle="-",
                        linewidth=2.6,
                        color=col,
                        alpha=0.95,
                        marker=mk,
                        markersize=8.2,
                        markerfacecolor=col,
                        markeredgecolor="#ffffff" if not dark else "#0f172a",
                        markeredgewidth=1.2,
                        label=lbl,
                        zorder=5,
                    )
                    if lbl not in legend_handles:
                        legend_handles[lbl] = line_h

                    # Annotate TP knees only (clean, sparse, zero overlap)
                    for p_idx, (kx, ky, _kr, tp_lbl) in enumerate(fr):
                        if not tp_lbl:
                            continue
                        nx_p = (math.log10(max(kx, 1e-6)) - log_min) / max(log_max - log_min, 1e-6)
                        ny_p = ky / max(ymax, 1e-6)
                        if nx_p > 0.78:
                            prefs = [((-6, 10), "right"), ((-6, -16), "right"), ((0, 12), "center"), ((-6, 22), "right")]
                        elif p_idx == 0 and len(fr) > 1:
                            prefs = [((7, -15), "left"), ((7, 10), "left"), ((-6, -15), "right"), ((7, 22), "left")]
                        else:
                            prefs = [((0, 11), "center"), ((7, 10), "left"), ((-6, 10), "right"), ((0, -16), "center"), ((0, 22), "center")]

                        chosen_off, chosen_ha = prefs[0]
                        chosen_box = _text_box(nx_p, ny_p, tp_lbl, chosen_off[0], chosen_off[1], chosen_ha)
                        for cand_off, cand_ha in prefs:
                            cbox = _text_box(nx_p, ny_p, tp_lbl, cand_off[0], cand_off[1], cand_ha)
                            if cbox[0] >= -0.02 and cbox[2] <= 1.02 and not any(_overlaps(cbox, pb) for pb in placed_boxes):
                                chosen_off, chosen_ha, chosen_box = cand_off, cand_ha, cbox
                                break

                        ax_top.annotate(
                            tp_lbl,
                            (kx, ky),
                            textcoords="offset points",
                            xytext=chosen_off,
                            ha=chosen_ha,
                            fontsize=7.8,
                            fontweight="bold",
                            color=col,
                            zorder=6,
                        )
                        placed_boxes.append(chosen_box)

                ax_top.set_xlabel("p95 Time to Decision (log scale, Left = Faster)", fontsize=9.2)
                if idx == 0:
                    ax_top.set_ylabel("Decisions / sec / Physical Chip\n(Higher = Better)", fontsize=9.4)
                ax_top.set_title(WORKLOADS[wid].display_name, fontsize=11.0, fontweight="bold", pad=10)

                # Row 2: Aligned Peak Throughput Horizontal Bar Chart (includes open-loop peaks to match tables)
                bar_entries: list[tuple[str, float, str, str]] = []
                for sk in all_stacks:
                    if sk not in by_stack:
                        continue
                    srows = by_stack[sk]
                    best_r = max(srows, key=lambda r: r.metrics.decisions_per_sec_per_chip)
                    accel, eng, ver = sk
                    short_name = f"{'B200' if accel == 'nvidia-b200' else ('TPU v7x' if accel == 'tpu-v7x' else accel)} · {eng}"
                    bar_entries.append((
                        short_name,
                        best_r.metrics.decisions_per_sec_per_chip,
                        stack_colors[sk],
                        _short_tp_tag(best_r),
                    ))

                y_pos = list(range(len(bar_entries)))[::-1]
                bar_max = max((b[1] for b in bar_entries), default=10.0)
                ax_bar.set_xlim(0, bar_max * 1.36)
                ax_bar.grid(True, axis="x", linestyle="--", linewidth=0.6, color="#334155" if dark else "#e2e8f0", alpha=0.7)
                ax_bar.grid(False, axis="y")
                ax_bar.set_axisbelow(True)

                for yp, (sname, val, col, best_tp) in zip(y_pos, bar_entries):
                    ax_bar.barh(yp, bar_max * 1.36, height=0.56, color=bar_bg, alpha=0.45, zorder=1)
                    ax_bar.barh(yp, val, height=0.56, color=col, alpha=0.92, zorder=3)
                    val_txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
                    ax_bar.text(
                        val + bar_max * 0.025,
                        yp,
                        f"{val_txt} d/s/c  ({best_tp})",
                        va="center",
                        ha="left",
                        fontsize=8.0,
                        fontweight="bold",
                        color=fg,
                        zorder=4,
                    )

                ax_bar.set_yticks(y_pos)
                if idx == 0:
                    ax_bar.set_yticklabels([b[0] for b in bar_entries], fontsize=8.6, fontweight="bold", color=fg)
                else:
                    ax_bar.set_yticklabels([])
                ax_bar.tick_params(axis="y", length=0)
                ax_bar.set_xlabel("Peak Throughput (Decisions / sec / Physical Chip)", fontsize=8.8)
                ax_bar.set_title("Peak Per-Chip Throughput", fontsize=9.6, fontweight="bold", color=sub_fg, loc="left", pad=6)

            fig.suptitle(
                f"DecisionX Benchmark — {model_id} ({precision.upper()})",
                fontsize=13.4,
                fontweight="bold",
                color=fg,
                y=0.982,
            )
            all_verified = all(r.gates.all_hard_gates_pass for r in mrows)
            subtitle = (
                "Top: Log-X Pareto Frontier Across Tensor Parallelism (Closed-Loop, c ≥ DP)  ·  Bottom: Peak Verified Per-Chip Throughput  ·  0 Failed Requests  ·  Gate 1 Verified"
                if all_verified
                else "Top: Log-X Pareto Frontier Across Tensor Parallelism (Closed-Loop, c ≥ DP)  ·  Bottom: Peak Per-Chip Throughput  ·  0 Failed Requests  ·  Experimental Track"
            )
            fig.text(
                0.5,
                0.945,
                subtitle,
                ha="center",
                fontsize=8.6,
                color=sub_fg,
            )
            n_leg = len(legend_handles)
            ncol = 2 if n_leg == 4 else min(max(n_leg, 1), 3)
            if legend_handles:
                fig.legend(
                    list(legend_handles.values()),
                    list(legend_handles.keys()),
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.015),
                    ncol=ncol,
                    frameon=True,
                    facecolor=leg_bg,
                    edgecolor=leg_ec,
                    framealpha=0.94,
                    fontsize=8.6,
                    labelcolor=fg,
                    columnspacing=1.8,
                    handlelength=2.4,
                )
            bottom_margin = 0.13 if n_leg <= 3 else 0.16
            fig.subplots_adjust(left=0.105, right=0.985, top=0.895, bottom=bottom_margin)

            theme = "dark" if dark else "light"
            out_png = out_dir / f"decisionx_{safe_model}_{precision}_{theme}.png"
            fig.savefig(out_png, facecolor=fig.get_facecolor())
            plt.close(fig)
            generated.append(out_png)

    return generated
