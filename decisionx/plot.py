"""Precision-separated DecisionX Pareto plotter, summary CSV, and companion calibration table."""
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


PALETTE = ("#059669", "#2563eb", "#7c3aed", "#d97706", "#db2777", "#0891b2")
MARKERS = ("o", "s", "D", "^", "v", "P")


def load_results(input_dir: Path, include_failed_gates: bool = False) -> list[DecisionXResult]:
    out: list[DecisionXResult] = []
    for fp in sorted(input_dir.rglob("*.json")):
        try:
            raw = json.loads(fp.read_text())
            if raw.get("schema_version") != "decisionx/v0.1":
                continue
            res = DecisionXResult.model_validate(raw)
        except Exception:
            continue
        if not include_failed_gates and not res.gates.all_hard_gates_pass:
            continue
        out.append(res)
    return out


def _style_axes(ax, dark: bool) -> None:
    bg = "#0f172a" if dark else "#ffffff"
    fg = "#e2e8f0" if dark else "#0f172a"
    grid = "#334155" if dark else "#e2e8f0"
    ax.set_facecolor(bg)
    ax.figure.set_facecolor(bg)
    ax.tick_params(colors=fg, labelsize=9.5)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(grid)
    ax.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=0)


def _pareto_envelope(points: list[tuple[float, float, DecisionXResult]]) -> list[tuple[float, float, DecisionXResult]]:
    """Upper-left Pareto envelope: lower p95 latency (x) and higher dec/s/chip (y) is strictly better."""
    ordered = sorted(points, key=lambda t: (t[0], -t[1]))
    frontier: list[tuple[float, float, DecisionXResult]] = []
    best_y = -1.0
    for pt in ordered:
        if pt[1] > best_y:
            frontier.append(pt)
            best_y = pt[1]
    return frontier


def write_summary_csv(results: list[DecisionXResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_id",
        "precision",
        "accelerator",
        "physical_chips",
        "engine",
        "adapter",
        "tp",
        "dp",
        "workload_id",
        "concurrency",
        "decisions_per_sec_per_chip",
        "records_per_sec_per_chip",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "completed_requests",
        "failed_requests",
        "exactness_max_tvd",
        "exactness_pass",
        "calibration_suite",
        "calibration_accuracy",
        "calibration_brier",
        "calibration_ece",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            ex = r.gates.exactness
            cal = r.gates.calibration
            w.writerow({
                "model_id": r.model.id,
                "precision": r.model.precision,
                "accelerator": r.hardware.accelerator,
                "physical_chips": r.hardware.physical_chips,
                "engine": r.engine.name,
                "adapter": r.engine.adapter,
                "tp": r.parallelism.tp,
                "dp": r.parallelism.dp,
                "workload_id": r.workload.id,
                "concurrency": r.workload.concurrency,
                "decisions_per_sec_per_chip": r.metrics.decisions_per_sec_per_chip,
                "records_per_sec_per_chip": r.metrics.records_per_sec_per_chip,
                "latency_p50_ms": r.metrics.latency_p50_ms,
                "latency_p95_ms": r.metrics.latency_p95_ms,
                "latency_p99_ms": r.metrics.latency_p99_ms,
                "completed_requests": r.metrics.completed_requests,
                "failed_requests": r.metrics.failed_requests,
                "exactness_max_tvd": ex.max_tvd if ex else "",
                "exactness_pass": ex.passed if ex else "",
                "calibration_suite": cal.suite if cal else "",
                "calibration_accuracy": cal.accuracy if cal else "",
                "calibration_brier": cal.brier_score if cal else "",
                "calibration_ece": cal.ece if cal else "",
            })


def write_calibration_markdown(results: list[DecisionXResult], out_path: Path) -> None:
    """Write companion evaluation/calibration Markdown table (InferenceX-style)."""
    seen: dict[tuple[str, str, str, str], DecisionXResult] = {}
    for r in results:
        key = (r.model.id, r.model.precision, r.hardware.accelerator, r.engine.name)
        if key not in seen or (r.gates.calibration is not None and seen[key].gates.calibration is None):
            seen[key] = r

    lines = [
        "# DecisionX Companion Calibration & Exactness Table",
        "",
        "| Model | Precision | Accelerator | Engine | Max TVD (Gate < 0.01) | Calibration Suite | Accuracy | Brier | ECE | ConfErr @ p>=0.9 |",
        "| :--- | :---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in sorted(seen.items()):
        ex = r.gates.exactness
        cal = r.gates.calibration
        tvd_s = f"{ex.max_tvd:.5f} ({'PASS' if ex.passed else 'FAIL'})" if ex else "—"
        if cal:
            cer = f"{cal.confident_error_rate_at_0_9 * 100:.2f}%" if cal.confident_error_rate_at_0_9 is not None else "—"
            lines.append(
                f"| `{r.model.id}` | `{r.model.precision}` | `{r.hardware.accelerator}` | `{r.engine.name}` | "
                f"{tvd_s} | `{cal.suite}` ({cal.num_cases}) | {cal.accuracy * 100:.1f}% | {cal.brier_score:.5f} | {cal.ece:.4f} | {cer} |"
            )
        else:
            lines.append(
                f"| `{r.model.id}` | `{r.model.precision}` | `{r.hardware.accelerator}` | `{r.engine.name}` | "
                f"{tvd_s} | — | — | — | — | — |"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def plot_pareto_charts(results: list[DecisionXResult], out_dir: Path) -> list[Path]:
    """Generate precision-separated light and dark Pareto charts grouped by (model_id, precision)."""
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

                # Group by (accelerator, engine) to draw one frontier curve per platform/engine stack
                by_stack: dict[tuple[str, str], list[DecisionXResult]] = defaultdict(list)
                for r in wrows:
                    by_stack[(r.hardware.accelerator, r.engine.name)].append(r)

                for s_idx, ((accel, eng), srows) in enumerate(sorted(by_stack.items())):
                    col = PALETTE[s_idx % len(PALETTE)]
                    mk = MARKERS[s_idx % len(MARKERS)]

                    # Group by (tp, dp) to extract saturated knee (c == dp) + queueing tail up to 2*dp
                    by_par: dict[tuple[int, int], list[DecisionXResult]] = defaultdict(list)
                    for r in srows:
                        by_par[(r.parallelism.tp, r.parallelism.dp)].append(r)

                    knees: list[tuple[float, float, DecisionXResult]] = []
                    for (tp, dp), prows in sorted(by_par.items()):
                        prows.sort(key=lambda x: x.workload.concurrency)
                        knee = next((p for p in prows if p.workload.concurrency == dp), prows[0])
                        kx = knee.metrics.latency_p95_ms
                        ky = knee.metrics.decisions_per_sec_per_chip
                        knees.append((kx, ky, knee))

                        # Faint dotted concurrency tail up to 2*dp
                        near = [p for p in prows if p.workload.concurrency <= max(dp * 2, 2)]
                        if len(near) > 1:
                            ax.plot(
                                [p.metrics.latency_p95_ms for p in near],
                                [p.metrics.decisions_per_sec_per_chip for p in near],
                                linestyle=":",
                                linewidth=1.2,
                                color=col,
                                alpha=0.4,
                                zorder=2,
                            )

                    env = _pareto_envelope(knees)
                    ax.plot(
                        [t[0] for t in env],
                        [t[1] for t in env],
                        linestyle="-",
                        linewidth=2.2,
                        color=col,
                        alpha=0.9,
                        zorder=4,
                    )
                    ax.scatter(
                        [t[0] for t in knees],
                        [t[1] for t in knees],
                        s=88,
                        marker=mk,
                        color=col,
                        edgecolors="#ffffff" if not dark else "#0f172a",
                        linewidths=1.2,
                        label=f"{accel} · {eng}",
                        zorder=5,
                    )
                    knees_sorted = sorted(knees, key=lambda t: t[0])
                    for k_idx, (kx, ky, kr) in enumerate(knees_sorted):
                        # Offset labels away from rising Pareto segments to prevent line/text overlap
                        if len(knees_sorted) > 1 and k_idx < len(knees_sorted) - 1:
                            offset, ha = (6, -13), "left"
                        else:
                            offset, ha = (0, 9), "center"
                        ax.annotate(
                            f"TP={kr.parallelism.tp} DP={kr.parallelism.dp}",
                            (kx, ky),
                            textcoords="offset points",
                            xytext=offset,
                            ha=ha,
                            fontsize=7.6,
                            fontweight="bold",
                            color=col,
                            zorder=6,
                        )

                _, ymax = ax.get_ylim()
                _, xmax = ax.get_xlim()
                ax.set_ylim(0, max(ymax * 1.25, 10))
                ax.set_xlim(0, max(xmax * 1.15, 50))
                ax.set_xlabel("p95 Time to Decision (ms, Left = Faster)", fontsize=9.8)
                if idx == 0:
                    ax.set_ylabel("Decisions / sec / Physical Chip (Higher = Better)", fontsize=9.8)
                ax.set_title(WORKLOADS[wid].display_name, fontsize=10.8, fontweight="bold", pad=10)
                ax.legend(frameon=False, fontsize=8.4, labelcolor=fg, loc="lower right")

            fig.suptitle(
                f"DecisionX Pareto Frontier — {model_id} ({precision.upper()})",
                fontsize=12.8,
                fontweight="bold",
                color=fg,
                y=0.98,
            )
            fig.text(
                0.5,
                0.92,
                "Higher & Further Left = Better  ·  Saturated Knee (c = DP)  ·  0 Failed Requests  ·  Exactness Gate Verified",
                ha="center",
                fontsize=8.8,
                color=sub_fg,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.89])
            out_file = out_dir / f"decisionx_{safe_model}_{precision}_{'dark' if dark else 'light'}.png"
            fig.savefig(out_file)
            plt.close(fig)
            generated.append(out_file)

    return generated
