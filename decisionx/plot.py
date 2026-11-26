"""DecisionX empirical Pareto plotter, summary CSV writer, and calibration table generator."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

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


def _point_label(r: DecisionXResult) -> str:
    if (
        r.parallelism.tp == 1
        and r.parallelism.dp > 1
        and r.hardware.physical_chips > 0
        and round(r.parallelism.dp / r.hardware.physical_chips) >= 2
    ):
        per_chip = int(round(r.parallelism.dp / r.hardware.physical_chips))
        par = f"TP=1 ({per_chip}xDP/chip)"
    elif r.parallelism.dp == 1:
        par = f"TP={r.parallelism.tp}"
    else:
        par = f"TP={r.parallelism.tp} DP={r.parallelism.dp}"
    if r.workload.mode == "open_loop" and r.workload.arrival_rate_rps is not None:
        return f"{par} λ={r.workload.arrival_rate_rps:g}"
    return f"{par} c={r.workload.concurrency}"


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


def plot_pareto_charts(results: list[DecisionXResult], out_dir: Path) -> list[Path]:
    """Generate precision-separated light and dark empirical Pareto charts grouped by (model_id, precision)."""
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

        for dark in (False, True):
            fig, axes = plt.subplots(1, len(present_wls), figsize=(6.8 * len(present_wls), 5.6), dpi=170, squeeze=False)
            fg = "#e2e8f0" if dark else "#0f172a"
            sub_fg = "#94a3b8" if dark else "#475569"

            for idx, wid in enumerate(present_wls):
                ax = axes[0][idx]
                _style_axes(ax, dark)
                wrows = [r for r in mrows if r.workload.id == wid]

                # Group by (accelerator, engine, engine_version) to prevent accidental cross-version pooling
                by_stack: dict[tuple[str, str, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name, r.engine.version)].append(r)

                panel_xspan = max((p.metrics.latency_p95_ms for p in wrows), default=1.0) * 1.12
                panel_yspan = max((p.metrics.decisions_per_sec_per_chip for p in wrows), default=1.0) * 1.25
                placed_boxes: list[tuple[float, float, float, float]] = []

                def _text_box(nx: float, ny: float, text: str, ox: float, oy: float, ha: str) -> tuple[float, float, float, float]:
                    # Approximate normalized bounding box in axes coordinates (subplot ~420pt x 310pt)
                    w = len(text) * 0.0145 + 0.02
                    h = 0.055
                    cx = nx + ox / 420.0
                    cy = ny + oy / 310.0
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

                for s_idx, ((accel, eng, ver), srows) in enumerate(sorted(by_stack.items())):
                    col = PALETTE[s_idx % len(PALETTE)]
                    mk = MARKERS[s_idx % len(MARKERS)]

                    all_pts = [
                        (r.metrics.latency_p95_ms, r.metrics.decisions_per_sec_per_chip, r)
                        for r in srows
                    ]
                    env = _pareto_envelope(all_pts)
                    env_ids = {id(t[2]) for t in env}
                    dom = [t for t in all_pts if id(t[2]) not in env_ids]

                    # Plot dominated operating points faintly so readers see the full sweep landscape
                    if dom:
                        ax.scatter(
                            [t[0] for t in dom],
                            [t[1] for t in dom],
                            s=28,
                            marker=mk,
                            color=col,
                            alpha=0.22,
                            zorder=2,
                        )

                    # Connect the true empirical Pareto frontier across all (TP, DP, c) operating points
                    ax.plot(
                        [t[0] for t in env],
                        [t[1] for t in env],
                        linestyle="-",
                        linewidth=2.2,
                        color=col,
                        alpha=0.92,
                        zorder=4,
                    )
                    lbl = f"{accel} · {eng}" if ver == "unknown" else f"{accel} · {eng} ({ver})"
                    if not all(r.gates.all_hard_gates_pass for r in srows):
                        lbl += " [Gate 1: >0.02 TVD]"
                    ax.scatter(
                        [t[0] for t in env],
                        [t[1] for t in env],
                        s=76,
                        marker=mk,
                        color=col,
                        edgecolors="#ffffff" if not dark else "#0f172a",
                        linewidths=1.1,
                        label=lbl,
                        zorder=5,
                    )

                    # Label key frontier points: lowest latency, true empirical elbow (max chord distance), and peak throughput
                    cand_indices: list[int] = [0]
                    if len(env) >= 3:
                        # Find empirical elbow (max normalized perpendicular distance above chord from env[0] to env[-1])
                        x0, y0 = env[0][0], env[0][1]
                        x1, y1 = env[-1][0], env[-1][1]
                        dx = max(x1 - x0, 1e-6)
                        dy = max(y1 - y0, 1e-6)
                        best_i, best_d = 1, -1.0
                        for ei in range(1, len(env) - 1):
                            nx = (env[ei][0] - x0) / dx
                            ny = (env[ei][1] - y0) / dy
                            dist = ny - nx  # height above normalized diagonal
                            if dist > best_d:
                                best_d, best_i = dist, ei
                        cand_indices.append(best_i)
                    if len(env) >= 2:
                        cand_indices.append(len(env) - 1)

                    # If lowest-latency and peak-throughput points are nearly identical in x & y (flat frontier), keep peak label only
                    if len(cand_indices) >= 2:
                        lx, ly, _ = env[cand_indices[0]]
                        rx, ry, _ = env[cand_indices[-1]]
                        if abs(rx - lx) < 0.14 * panel_xspan and abs(ry - ly) < 0.08 * panel_yspan:
                            cand_indices = [cand_indices[-1]]

                    placed_x: list[float] = []
                    for pos_i, e_idx in enumerate(cand_indices):
                        kx, ky, kr = env[e_idx]
                        # Suppress elbow label if too close horizontally to an already-placed label on same curve
                        if pos_i > 0 and pos_i < len(cand_indices) - 1:
                            if any(abs(kx - px) < 0.18 * panel_xspan for px in placed_x):
                                continue
                        if pos_i == len(cand_indices) - 1 and len(placed_x) > 0:
                            if abs(kx - placed_x[-1]) < 0.12 * panel_xspan and abs(ky - env[cand_indices[0]][1]) < 0.08 * panel_yspan:
                                continue
                        txt = _point_label(kr)
                        nx_p, ny_p = kx / max(panel_xspan, 1e-6), ky / max(panel_yspan, 1e-6)

                        # Build preferred (offset, ha) candidates based on position along frontier
                        if pos_i == 0 and len(cand_indices) > 1:
                            prefs = [((6, -14), "left"), ((6, 10), "left"), ((8, -24), "left"), ((6, 20), "left")]
                        elif pos_i == len(cand_indices) - 1:
                            # Keep right-edge labels inside plot; allow left-align if anchor is near left side
                            if nx_p < 0.25:
                                prefs = [((4, 10), "left"), ((4, -15), "left"), ((4, 22), "left"), ((4, -26), "left")]
                            else:
                                prefs = [((-4, 10), "right"), ((-4, -15), "right"), ((0, 10), "center"), ((-4, 22), "right"), ((-4, -26), "right")]
                        else:
                            prefs = [((0, 10), "center"), ((0, -15), "center"), ((6, 10), "left"), ((-6, -15), "right")]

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
                            fontsize=7.3,
                            fontweight="bold",
                            color=col,
                            zorder=6,
                        )
                        placed_x.append(kx)
                        placed_boxes.append(chosen_box)

                _, ymax = ax.get_ylim()
                _, xmax = ax.get_xlim()
                ax.set_ylim(0, max(ymax * 1.25, 10))
                ax.set_xlim(0, max(xmax * 1.12, 50))
                ax.set_xlabel("p95 Time to Decision (ms, Left = Faster)", fontsize=9.8)
                if idx == 0:
                    ax.set_ylabel("Decisions / sec / Physical Chip (Higher = Better)", fontsize=9.8)
                ax.set_title(WORKLOADS[wid].display_name, fontsize=10.8, fontweight="bold", pad=10)
                ax.legend(frameon=False, fontsize=8.0, labelcolor=fg, loc="lower right")

            fig.suptitle(
                f"DecisionX Empirical Pareto Frontier — {model_id} ({precision.upper()})",
                fontsize=12.8,
                fontweight="bold",
                color=fg,
                y=0.98,
            )
            all_verified = all(r.gates.all_hard_gates_pass for r in mrows)
            subtitle = (
                "Higher & Further Left = Better  ·  Non-Dominated Frontier Across All (TP, DP, c)  ·  0 Failed Requests  ·  Exactness Gate Verified"
                if all_verified
                else "Higher & Further Left = Better  ·  Non-Dominated Frontier Across All (TP, DP, c)  ·  0 Failed Requests  ·  Experimental Track (See Legend)"
            )
            fig.text(
                0.5,
                0.925,
                subtitle,
                ha="center",
                fontsize=8.6,
                color=sub_fg,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.89))

            theme = "dark" if dark else "light"
            out_png = out_dir / f"decisionx_{safe_model}_{precision}_{theme}.png"
            fig.savefig(out_png, facecolor=fig.get_facecolor())
            plt.close(fig)
            generated.append(out_png)

    return generated
