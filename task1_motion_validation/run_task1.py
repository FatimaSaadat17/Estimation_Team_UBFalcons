#!/usr/bin/env python3
"""Command-line entry point for the Task 1 sprint evidence."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validation import CONFIG, generate, score, write_reference


HERE = Path(__file__).resolve().parent
DEAD_RECKONING = "Dead reckoning"


def summarize(metrics):
    rows = []
    for scenario in CONFIG["motion"]:
        subset = metrics[metrics["scenario"] == scenario]
        for metric in ("position_rmse_m", "final_position_error_m", "heading_mae_deg"):
            paired = subset.pivot(index="seed", columns="method", values=metric)
            baseline = paired["dead_reckoning"]
            row = dict(scenario=scenario, metric=metric, seeds=len(baseline),
                       dead_reckoning_mean=baseline.mean())
            if "ekf" in paired:
                delta = paired["ekf"] - baseline
                tied = np.isclose(delta, 0.0, rtol=0.0, atol=1e-9)
                row.update(ekf_mean=paired["ekf"].mean(), ekf_better=int(((delta < 0) & ~tied).sum()),
                           tied=int(tied.sum()), ekf_worse=int(((delta > 0) & ~tied).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def plot_errors(traces, path, title, labels):
    scenarios = list(CONFIG["motion"])
    fig, axes = plt.subplots(2, len(scenarios), sharex=True, sharey="row", figsize=(11, 5.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.86, hspace=0.24, wspace=0.12)
    colors = {"dead_reckoning": "#9f3b16", "ekf": "#155b86"}
    for col, scenario in enumerate(scenarios):
        axes[0, col].set_title(scenario.capitalize())
        axes[1, col].set_xlabel("Time (s)")
        subset = traces[traces["scenario"] == scenario]
        for row, metric in enumerate(("position_error_m", "heading_error_deg")):
            ax = axes[row, col]
            for method, label in labels.items():
                mean = subset[subset["method"] == method].groupby("t")[metric].mean()
                ax.plot(mean.index, mean, label=label, color=colors[method], linewidth=2)
            ax.grid(alpha=0.25)
    for row in range(2):
        axes[row, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Position error (m)")
    axes[1, 0].set_ylabel("Heading error (°)")
    fig.suptitle(title)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=len(labels), frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(data_dir, out, ekf_dir, ekf_label):
    metrics, traces = score(data_dir, ekf_dir)
    summary = summarize(metrics)
    labels = {"dead_reckoning": DEAD_RECKONING}
    if ekf_dir is not None:
        labels["ekf"] = ekf_label
        summary["ekf_label"] = ekf_label
    metrics["estimator"] = metrics["method"].map(labels)

    out.mkdir(parents=True, exist_ok=True)
    prefix = "baseline_" if ekf_dir is None else ""
    metrics.to_csv(out / f"{prefix}metrics_by_seed.csv", index=False, float_format="%.9f")
    summary.to_csv(out / f"{prefix}summary.csv", index=False, float_format="%.9f")
    count = len(CONFIG["seeds"])
    plot_errors(traces, out / "baseline.png", f"Dead-reckoning errors · mean across {count} seeds",
                {"dead_reckoning": DEAD_RECKONING})
    if ekf_dir is not None:
        plot_errors(traces, out / "comparison.png", f"Estimator errors on paired inputs · mean across {count} seeds",
                    labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data", help="motion recordings directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate", help="write the fixed-seed CSV inputs")
    reference = commands.add_parser("reference", help="replay the Week 1 EKF-SLAM")
    reference.add_argument("--out", type=Path, help="pose directory, defaults to DATA_DIR/reference")
    compare = commands.add_parser("evaluate", help="score dead reckoning and optional EKF pose CSVs")
    compare.add_argument("--out", type=Path, default=HERE / "results", help="figures and metrics directory")
    compare.add_argument("--ekf-dir", type=Path, help="directory of CASE.csv pose outputs")
    compare.add_argument("--ekf-label", help="estimator name to show on plots and in metrics")
    args = parser.parse_args()

    try:
        if args.command == "generate":
            generate(args.data_dir)
        elif args.command == "reference":
            write_reference(args.data_dir, args.out or args.data_dir / "reference")
        else:
            if (args.ekf_dir is None) != (args.ekf_label is None):
                parser.error("--ekf-dir and --ekf-label must be supplied together")
            evaluate(args.data_dir, args.out, args.ekf_dir, args.ekf_label)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
