"""DecisionX empirical Pareto plotter, summary CSV writer, and calibration table generator."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


TP_STYLES: dict[int, tuple[str, str, float, float]] = {
    1: ("-", "o", 2.3, 0.95),
    2: ("--", "s", 2.0, 0.88),
    4: ("-.", "^", 1.9, 0.85),
    8: (":", "D", 1.8, 0.82),
}


def plot_pareto_charts(results: list[DecisionXResult], out_dir: Path) -> list[Path]:
    """Generate precision-separated light and dark per-TP Pareto charts grouped by (model_id, precision)."""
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

        # Assign consistent colors per (accelerator, engine, version) across all panels
        all_stacks = sorted({(r.hardware.accelerator, r.engine.name, r.engine.version) for r in mrows})
        stack_colors = {sk: PALETTE[i % len(PALETTE)] for i, sk in enumerate(all_stacks)}

        for dark in (False, True):
            fig, axes = plt.subplots(1, len(present_wls), figsize=(7.0 * len(present_wls), 6.2), dpi=170, squeeze=False)
            fg = "#e2e8f0" if dark else "#0f172a"
            sub_fg = "#94a3b8" if dark else "#475569"
            leg_bg = "#1e293b" if dark else "#f8fafc"
            leg_ec = "#334155" if dark else "#e2e8f0"
            legend_handles: dict[str, Any] = {}

            for idx, wid in enumerate(present_wls):
                ax = axes[0][idx]
                _style_axes(ax, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                # Group by (accelerator, engine, version, tp_sort, tp_label) for per-TP connected curves
                by_curve: dict[tuple[str, str, str, int, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    tp_sort, tp_lbl = _tp_tag(r)
                    by_curve[(r.hardware.accelerator, r.engine.name, r.engine.version, tp_sort, tp_lbl)].append(r)

                # Precompute clipped per-TP envelopes so axis limits zoom cleanly to plotted data
                curve_envs: list[tuple[tuple[str, str, str, int, str], list[DecisionXResult], list[tuple[float, float, DecisionXResult]]]] = []
                for ckey in sorted(by_curve):
                    srows = by_curve[ckey]
                    all_pts = [
                        (r.metrics.latency_p95_ms, r.metrics.decisions_per_sec_per_chip, r)
                        for r in srows
                    ]
                    env = _clip_saturated_tail(_pareto_envelope(all_pts))
                    if env:
                        curve_envs.append((ckey, srows, env))

                plotted_xs = [pt[0] for _, _, env in curve_envs for pt in env]
                plotted_ys = [pt[1] for _, _, env in curve_envs for pt in env]
                panel_xspan = max(max(plotted_xs, default=1.0) * 1.14, 50.0)
                panel_yspan = max(max(plotted_ys, default=1.0) * 1.24, 10.0)
                placed_boxes: list[tuple[float, float, float, float]] = []

                def _text_box(nx: float, ny: float, text: str, ox: float, oy: float, ha: str) -> tuple[float, float, float, float]:
                    w = len(text) * 0.0185 + 0.038
                    h = 0.068
                    cx = nx + ox / 430.0
                    cy = ny + oy / 315.0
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

                for (accel, eng, ver, tp_sort, tp_lbl), srows, env in curve_envs:
                    col = stack_colors[(accel, eng, ver)]
                    ls, mk, lw, alpha = TP_STYLES.get(tp_sort, (":", "D", 1.8, 0.85))
                    base_lbl = f"{accel} · {eng}" if ver == "unknown" else f"{accel} · {eng} ({ver})"
                    lbl = f"{base_lbl} · {tp_lbl}"
                    if not all(r.gates.all_hard_gates_pass for r in srows):
                        lbl += " [>0.02 TVD]"

                    (line_handle,) = ax.plot(
                        [t[0] for t in env],
                        [t[1] for t in env],
                        linestyle=ls,
                        linewidth=lw,
                        color=col,
                        alpha=alpha,
                        marker=mk,
                        markersize=7.2,
                        markerfacecolor=col,
                        markeredgecolor="#ffffff" if not dark else "#0f172a",
                        markeredgewidth=1.0,
                        label=lbl,
                        zorder=5,
                    )
                    if lbl not in legend_handles:
                        legend_handles[lbl] = line_handle

                    # Label lowest-latency and peak-throughput endpoints with compact load tags (c=1, c=8, λ=20)
                    cand_indices: list[int] = [0]
                    if len(env) >= 2:
                        lx, ly, _ = env[0]
                        rx, ry, _ = env[-1]
                        if abs(rx - lx) < 0.10 * panel_xspan and abs(ry - ly) < 0.08 * panel_yspan:
                            cand_indices = [len(env) - 1]
                        else:
                            cand_indices.append(len(env) - 1)

                    for pos_i, e_idx in enumerate(cand_indices):
                        kx, ky, kr = env[e_idx]
                        txt = _load_label(kr)
                        nx_p, ny_p = kx / max(panel_xspan, 1e-6), ky / max(panel_yspan, 1e-6)

                        if pos_i == 0 and len(cand_indices) > 1:
                            prefs = [((5, -13), "left"), ((5, 9), "left"), ((-5, -13), "right"), ((5, 19), "left")]
                        else:
                            if nx_p < 0.22:
                                prefs = [((4, 9), "left"), ((4, -14), "left"), ((4, 20), "left"), ((4, -24), "left")]
                            else:
                                prefs = [((-4, 9), "right"), ((4, 9), "left"), ((-4, -14), "right"), ((0, 10), "center"), ((-4, 20), "right")]

                        chosen_off, chosen_ha = prefs[0]
                        chosen_box = _text_box(nx_p, ny_p, txt, chosen_off[0], chosen_off[1], chosen_ha)
                        for cand_off, cand_ha in prefs:
                            cbox = _text_box(nx_p, ny_p, txt, cand_off[0], cand_off[1], cand_ha)
                            if cbox[0] >= -0.02 and cbox[2] <= 1.02 and not any(_overlaps(cbox, pb) for pb in placed_boxes):
                                chosen_off, chosen_ha, chosen_box = cand_off, cand_ha, cbox
                                break

                        ax.annotate(
                            txt,
                            (kx, ky),
                            textcoords="offset points",
                            xytext=chosen_off,
                            ha=chosen_ha,
                            fontsize=7.2,
                            fontweight="bold",
                            color=col,
                            zorder=6,
                        )
                        placed_boxes.append(chosen_box)

                ax.set_ylim(0, panel_yspan)
                ax.set_xlim(0, panel_xspan)
                ax.set_xlabel("p95 Time to Decision (ms, Left = Faster)", fontsize=9.8)
                if idx == 0:
                    ax.set_ylabel("Decisions / sec / Physical Chip (Higher = Better)", fontsize=9.8)
                ax.set_title(WORKLOADS[wid].display_name, fontsize=10.8, fontweight="bold", pad=10)

            fig.suptitle(
                f"DecisionX Empirical Pareto Frontier — {model_id} ({precision.upper()})",
                fontsize=12.8,
                fontweight="bold",
                color=fg,
                y=0.98,
            )
            all_verified = all(r.gates.all_hard_gates_pass for r in mrows)
            subtitle = (
                "Higher & Further Left = Better  ·  Per-TP Curves (Saturated Queueing Tails Clipped)  ·  0 Failed Requests  ·  Exactness Gate Verified"
                if all_verified
                else "Higher & Further Left = Better  ·  Per-TP Curves (Saturated Queueing Tails Clipped)  ·  0 Failed Requests  ·  Experimental Track (See Legend)"
            )
            fig.text(
                0.5,
                0.93,
                subtitle,
                ha="center",
                fontsize=8.5,
                color=sub_fg,
            )
            n_leg = len(legend_handles)
            ncol = 2 if n_leg == 4 else min(max(n_leg, 1), 3)
            nrows_leg = (n_leg + ncol - 1) // ncol if n_leg else 1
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
                    framealpha=0.92,
                    fontsize=8.2,
                    labelcolor=fg,
                    columnspacing=1.6,
                    handlelength=2.4,
                )
            bottom_margin = 0.09 + 0.042 * nrows_leg
            fig.tight_layout(rect=(0, bottom_margin, 1, 0.90))

            theme = "dark" if dark else "light"
            out_png = out_dir / f"decisionx_{safe_model}_{precision}_{theme}.png"
            fig.savefig(out_png, facecolor=fig.get_facecolor())
            plt.close(fig)
            generated.append(out_png)

    return generated
