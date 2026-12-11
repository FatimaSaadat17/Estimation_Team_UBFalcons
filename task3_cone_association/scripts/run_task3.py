#!/usr/bin/env python3
"""Task 3 - run every scenario with methods A, B and C, score them, make figures.

Run from the task3_cone_association folder:
    python scripts/run_task3.py

Outputs go to results/ (CSV + JSON metrics, PNG figures, example map exports).
Everything uses fixed seeds, so every run gives the same numbers.
"""
# WHAT HAPPENS, IN ORDER (see main() at the bottom):
#   1. run_everything()   14 scenarios x 3 methods -> one row of scores each
#   2. parameter_sweep()  try 32 settings of method C to choose the best one
#   3. ablation()         switch C's parts on one at a time to see what each adds
#   4. summary.json       totals per method
#   5. fig_*()            the 10 figures in results/
#   6. example hand-over files for Zayd (map) and Fateen (pose format)
import json
import os
import sys
from dataclasses import replace, asdict

# ROOT = the task3_cone_association folder (one level above scripts/).
# Adding it to sys.path lets Python find the cone_mapping package.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import matplotlib                       # noqa: E402
matplotlib.use("Agg")                   # draw figures into files, never open windows
import matplotlib.pyplot as plt         # noqa: E402

from cone_mapping import method_a, method_b, method_c                            # noqa: E402
from cone_mapping.scenarios import focused_scenarios, full_track_scenario, run   # noqa: E402
from cone_mapping.evaluation import score_map                                   # noqa: E402
from cone_mapping.interfaces import save_map_json, save_map_csv, poses_to_dataframe  # noqa: E402

# Every output file goes into results/ (created if it does not exist yet).
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

# Method colours: first three categorical slots of the validated reference palette.
# (Checked for colour-blind safety; each method keeps the same colour in every figure.)
METHOD_COLOURS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
# The three methods being compared, by their short letter.
METHODS = {"A": method_a(), "B": method_b(), "C": method_c()}
# Colours used to draw the cones themselves on the map plots.
CONE_COLOURS = {"blue": "#1f5fbf", "yellow": "#e0a800", "orange": "#f47230", "big_orange": "#f47230"}
INK, GREY, GRID = "#191919", "#666666", "#e6e6e6"   # text, axes and grid-line colours
# One shared style for every figure (font, sizes, no top/right border lines).
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": GREY, "savefig.dpi": 160, "figure.facecolor": "white"})


def save(fig, name):
    """Save a figure into results/ and free its memory."""
    fig.savefig(os.path.join(RES, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def short(name):
    # "A: nearest neighbour" -> "A"  (small helper, currently unused)
    return name.split(":")[0]


# ---------------------------------------------------------------- run all
def run_everything():
    """Run every scenario with every method and score each run.

    Returns the scenarios, one table row of scores per (scenario, method),
    and the finished mappers (kept so the figures can draw their maps).
    """
    focused = focused_scenarios()                       # 5 focused test cases
    # 9 full-track runs: 3 noise settings x 3 pose sources.
    track = {(s, p): full_track_scenario(s, p) for s in ("base", "high_noise", "dropout")
             for p in ("truth", "ekf", "dr")}
    rows, mappers = [], {}
    for sc in focused + list(track.values()):
        for key, cfg in METHODS.items():
            m = run(sc, cfg)                            # build the map
            r = score_map(m, sc.true_cones)             # compare it with the truth
            # Add labels so the rows can be filtered and grouped later.
            r.update(scenario=sc.name, method_key=key, true_cones_total=len(sc.true_cones),
                     group="focused" if sc in focused else "track", pose_source=sc.pose_source)
            rows.append(r)
            mappers[(sc.name, key)] = (sc, m)
    return focused, track, pd.DataFrame(rows), mappers


def parameter_sweep(focused, track):
    """Try 4 x 4 x 2 = 32 settings of method C and rank them by total map errors.

    Uses the 11 runs with a good pose (5 focused + 6 track runs with truth/EKF pose).
    Dead-reckoning runs are left out: their errors come from pose drift, which
    no mapper setting can fix, so they would only blur the comparison.
    """
    scs = focused + [track[(s, p)] for s in ("base", "high_noise", "dropout") for p in ("truth", "ekf")]
    rows = []
    # mh = sightings needed to publish, to = tentative timeout (steps), mg = merging on/off
    for mh in (1, 2, 3, 4):
        for to in (0, 10, 20, 40):
            for mg in (False, True):
                cfg = replace(method_c(), min_hits=mh, tentative_timeout=to, merge=mg)
                tot = dict(duplicates=0, false_cones=0, missed_cones=0, wrong_associations=0, split_sightings=0)
                for sc in scs:
                    r = score_map(run(sc, cfg), sc.true_cones)
                    for k in tot:
                        tot[k] += r[k]
                rows.append(dict(min_hits=mh, tentative_timeout=to, merge=mg, **tot,
                                 map_errors=tot["duplicates"] + tot["false_cones"] + tot["missed_cones"]))
    # Best first: fewest map errors, ties broken by fewest split sightings.
    df = pd.DataFrame(rows).sort_values(["map_errors", "split_sightings"]).reset_index(drop=True)
    df.to_csv(os.path.join(RES, "parameter_sweep.csv"), index=False)
    return df


def ablation(focused, track):
    """What each part of method C contributes (same 11 scenarios as the sweep)."""
    # Start from B and add C's two extras one at a time, then both together.
    scs = focused + [track[(s, p)] for s in ("base", "high_noise", "dropout") for p in ("truth", "ekf")]
    cfgs = {"A: nearest neighbour (Week 1 rule)": method_a(),
            "B: GNN Mahalanobis": method_b(),
            "B + merge only": replace(method_b(), merge=True),
            "B + confirmation only (3 hits, timeout 20)": replace(method_c(), merge=False),
            "C: B + confirmation + merge": method_c()}
    rows = []
    for name, cfg in cfgs.items():
        tot = dict(duplicates=0, false_cones=0, missed_cones=0, wrong_associations=0, split_sightings=0)
        for sc in scs:
            r = score_map(run(sc, cfg), sc.true_cones)
            for k in tot:
                tot[k] += r[k]
        rows.append(dict(configuration=name, **tot,
                         map_errors=tot["duplicates"] + tot["false_cones"] + tot["missed_cones"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "ablation.csv"), index=False)
    return df


# ---------------------------------------------------------------- figures
def grouped_bars(ax, groups, values, fmt="{:.0f}", ref=None):
    """values: {method_key: [v per group]} -> grouped bars with value labels."""
    # One cluster of 3 bars (A, B, C) per group, side by side.
    n = len(METHODS)
    w = 0.8 / n                       # bar width: the cluster fills 80 % of each slot
    x = np.arange(len(groups))        # centre of each cluster
    for i, key in enumerate(METHODS):
        vals = values[key]
        # Shift each method's bar left/right of the cluster centre.
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=METHOD_COLOURS[key],
                      label=METHODS[key].name, edgecolor="white", linewidth=1)
        # Print each value on top of its bar, so the chart can be read without
        # judging bar heights or relying on colour.
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=7, color=INK)
    # Leave 28 % headroom above the tallest bar so the legend never covers a label.
    top = max(max(v) for v in values.values())
    ax.set_ylim(0, top * 1.28 if top > 0 else 1)
    # Optional dashed reference line (e.g. the 46 real cones).
    if ref is not None:
        ax.axhline(ref, color=INK, lw=1, ls="--", label=f"{ref} real cones")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_focused(df):
    """Figures 01 and 02: map errors and incorrect association rate per focused scenario."""
    f = df[df.group == "focused"]
    order = list(dict.fromkeys(f.scenario))
    labels = [s.replace("_", "\n") for s in order]
    errs = {k: [int(f[(f.scenario == s) & (f.method_key == k)][["duplicates", "false_cones", "missed_cones"]].sum(axis=1).iloc[0])
                for s in order] for k in METHODS}
    fig, ax = plt.subplots(figsize=(9, 4))
    grouped_bars(ax, labels, errs)
    ax.set_ylabel("Map errors (duplicates + false cones + missed cones)")
    ax.set_title("Map errors per focused test scenario (lower is better)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, "fig01_focused_map_errors.png")

    rate = {k: [100 * float(f[(f.scenario == s) & (f.method_key == k)].incorrect_association_rate.iloc[0])
                for s in order] for k in METHODS}
    fig, ax = plt.subplots(figsize=(9, 4))
    grouped_bars(ax, labels, rate, fmt="{:.1f}")
    ax.set_ylabel("Incorrectly associated sightings (%)")
    ax.set_title("Incorrect association rate per focused test scenario", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, "fig02_focused_association_errors.png")


def fig_track(df):
    """Figures 03 and 04: full track, cones in the map and incorrect association rate."""
    t = df[df.group == "track"]
    order = [f"track_{s}_{p}" for s in ("base", "high_noise", "dropout") for p in ("truth", "ekf", "dr")]
    labels = [o.replace("track_", "").replace("high_noise", "high noise").replace("_", "\n") for o in order]
    counts = {k: [int(t[(t.scenario == s) & (t.method_key == k)].map_cones.iloc[0]) for s in order] for k in METHODS}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, labels, counts, ref=46)
    ax.set_ylabel("Cones in the published map")
    ax.set_title("Full Week 1 track: cones in the map, by noise setting and pose source", loc="left")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    save(fig, "fig03_track_cone_counts.png")

    rate = {k: [100 * float(t[(t.scenario == s) & (t.method_key == k)].incorrect_association_rate.iloc[0])
                for s in order] for k in METHODS}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, labels, rate, fmt="{:.1f}")
    ax.set_ylabel("Incorrectly associated sightings (%)")
    ax.set_title("Full Week 1 track: incorrect association rate", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, "fig04_track_association_errors.png")


def draw_map(ax, sc, m, title, zoom=None):
    """Draw one map: real cones as rings, published map cones as marks on top.

    Map cones are coloured by what the scoring decided they are:
    correct (cone colour, dot), duplicate (red X) or false (black x).
    zoom = ((xmin, xmax), (ymin, ymax)) to show only part of the track.
    """
    metrics, labels = score_map(m, sc.true_cones, return_labels=True)
    # The car's real path, as a light grey line underneath everything.
    if sc.true_path is not None:
        ax.plot(sc.true_path[:, 0], sc.true_path[:, 1], color=GRID, lw=2, zorder=1)
    # Real cones: hollow rings in their own colour.
    for tid, (x, y, col) in sc.true_cones.items():
        ax.scatter(x, y, s=60, facecolors="none", edgecolors=CONE_COLOURS.get(col, GREY), linewidths=1.2, zorder=2)
    # Marker shape per label (shape as well as colour, so it reads without colour too).
    styles = {"correct": dict(marker="o", s=14), "duplicate": dict(marker="X", s=60), "false": dict(marker="x", s=40)}
    for c in m.confirmed():
        kind = labels[c.id]
        colour = "#ec4647" if kind == "duplicate" else ("#191919" if kind == "false" else CONE_COLOURS.get(c.colour, GREY))
        ax.scatter(c.x, c.y, color=colour, zorder=3, **styles[kind])
    # Equal scale on both axes, so distances look right (1 m across = 1 m up).
    ax.set_aspect("equal", "box")
    if zoom:
        ax.set_xlim(*zoom[0])
        ax.set_ylim(*zoom[1])
    ax.grid(color=GRID, lw=0.6)
    ax.set_title(f"{title}\n{metrics['map_cones']} map cones · {metrics['duplicates']} duplicates · "
                 f"{metrics['false_cones']} false · {metrics['missed_cones']} missed\n"
                 f"map position error (RMSE) {metrics['position_rmse_m']:.2f} m", fontsize=9, loc="left")
    return metrics


def map_legend(fig):
    """One shared legend under a row of map panels."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREY, ms=8, label="real cone"),
         Line2D([], [], marker="o", ls="", color=CONE_COLOURS["blue"], ms=4, label="map cone (one per real cone)"),
         Line2D([], [], marker="X", ls="", color="#ec4647", ms=8, label="duplicate"),
         Line2D([], [], marker="x", ls="", color="#191919", ms=7, label="false cone")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.10))


def fig_maps(mappers):
    """Figures 05-08: side-by-side map plots."""
    # Figures 05-07: the same scenario mapped by A, B and C (one panel each).
    # Each entry: (scenario, file name, title, zoom area, figure size in inches).
    for scen, fname, title, zoom, size in [
        ("track_high_noise_ekf", "fig05_maps_high_noise_ekf.png",
         "Full track, high noise, estimated (EKF) pose", None, (15, 4.0)),
        ("close_together", "fig06_maps_close_together.png",
         "Close-together cones (1.0 m, 0.6 m same colour; 0.3 m other colour)", ((5, 32), (-4, 4.5)), (15, 2.9)),
        ("spurious_detections", "fig07_maps_spurious.png",
         "About 1 false detection per scan", ((-2, 52), (-13, 11.5)), (15, 3.4)),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=size)
        for ax, key in zip(axes, METHODS):
            sc, m = mappers[(scen, key)]
            draw_map(ax, sc, m, METHODS[key].name, zoom)
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
        map_legend(fig)
        fig.tight_layout()
        save(fig, fname)

    # Figure 08: the same method (C) fed three different poses. Shows that map
    # quality depends on the pose more than on the matching rule.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    for ax, src, label in zip(axes, ("truth", "ekf", "dr"),
                              ("perfect pose (upper bound)", "estimated pose (EKF)", "dead reckoning pose (drifts)")):
        sc, m = mappers[(f"track_base_{src}", "C")]
        draw_map(ax, sc, m, f"Method C with {label}")
    fig.suptitle("The same mapper (method C) fed three different poses, base noise", x=0.01, ha="left", fontweight="bold")
    map_legend(fig)
    fig.tight_layout()
    save(fig, "fig08_pose_source_effect.png")


def fig_stability(mappers):
    """Figure 09: how many cones each method has published at every moment of the lap,
    compared with how many real cones the car has seen so far. A good map follows
    the dashed line; a map that keeps climbing above it is collecting duplicates."""
    fig, ax = plt.subplots(figsize=(9, 4))
    sc = mappers[("track_high_noise_ekf", "A")][0]
    for key in METHODS:
        m = mappers[("track_high_noise_ekf", key)][1]
        h = np.array(m.history)          # rows of (step, published cones, all cones)
        # step * 0.2 = time in seconds (5 scans per second).
        ax.plot(h[:, 0] * 0.2, h[:, 1], color=METHOD_COLOURS[key], lw=2, label=METHODS[key].name)
        ax.text(h[-1, 0] * 0.2 + 0.4, h[-1, 1], f"{key}: {h[-1, 1]}", va="center", fontsize=8, color=INK)
    # Reference line: running count of distinct real cones detected so far (from the truth ids).
    seen, real = set(), []
    for k in sorted(sc.scans):
        seen.update(o.truth_id for o in sc.scans[k] if o.truth_id)
        real.append((k * 0.2, len(seen)))
    real = np.array(real)
    ax.plot(real[:, 0], real[:, 1], color=INK, lw=1.5, ls="--", label="real cones seen so far")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cones in the published map")
    ax.set_title("Map size during one lap (high noise, estimated pose)", loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig09_map_size_over_time.png")


def fig_sweep(sweep):
    """Figure 10: the 12 best method-C settings from the sweep, best at the top."""
    top = sweep.head(12).copy()
    labels = [f"hits {r.min_hits}, timeout {r.tentative_timeout}, merge {'on' if r.merge else 'off'}"
              for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(top))[::-1]
    bars = ax.barh(y, top.map_errors, color=METHOD_COLOURS["C"], height=0.6, edgecolor="white")
    for b, v in zip(bars, top.map_errors):
        ax.text(v + 0.2, b.get_y() + b.get_height() / 2, str(int(v)), va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Total map errors over 11 scenarios (duplicates + false + missed)")
    ax.set_title("Method C settings: the 12 best of 32 combinations tried", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    save(fig, "fig10_parameter_sweep.png")


# ---------------------------------------------------------------- main
def main():
    # 1. Run and score everything; save one row per (scenario, method).
    focused, track, df, mappers = run_everything()
    cols = ["scenario", "method", "pose_source", "map_cones", "true_cones_seen", "true_cones_total", "duplicates",
            "false_cones", "missed_cones", "merged_cones", "real_sightings", "wrong_associations",
            "split_sightings", "unpublished_sightings", "incorrect_association_rate",
            "position_rmse_m", "position_max_m"]
    df[cols].to_csv(os.path.join(RES, "metrics_all.csv"), index=False)

    # 2-3. Choose method C's settings, and measure what each of its parts adds.
    sweep = parameter_sweep(focused, track)
    abl = ablation(focused, track)

    # 4. Totals per method over the runs with a good pose (dead reckoning excluded,
    #    see parameter_sweep for why).
    summary = {}
    for key in METHODS:
        d = df[df.method_key == key]
        good_pose = d[(d.group == "focused") | d.pose_source.isin(["truth", "ekf"])]
        summary[METHODS[key].name] = {
            "map_errors_all_scenarios_except_dr": int(good_pose[["duplicates", "false_cones", "missed_cones"]].sum().sum()),
            "duplicates": int(good_pose.duplicates.sum()),
            "false_cones": int(good_pose.false_cones.sum()),
            "missed_cones": int(good_pose.missed_cones.sum()),
            "wrong_associations": int(good_pose.wrong_associations.sum()),
            "split_sightings": int(good_pose.split_sightings.sum()),
            "mean_incorrect_association_rate": float(good_pose.incorrect_association_rate.mean()),
            "config": asdict(METHODS[key]),
        }
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump({"note": "Totals over the 5 focused scenarios and the 6 full-track runs with truth or EKF pose. "
                           "Dead-reckoning runs are reported separately in metrics_all.csv.",
                   "methods": summary,
                   "best_sweep_settings": sweep.head(3).to_dict(orient="records")}, f, indent=2, default=float)

    # 5. Figures.
    fig_focused(df)
    fig_track(df)
    fig_maps(mappers)
    fig_stability(mappers)
    fig_sweep(sweep)

    # 6. Example hand-over files: map for Zayd, pose input format for Fateen.
    for setting in ("base", "high_noise"):
        sc, m = mappers[(f"track_{setting}_ekf", "C")]
        last = max(sc.poses)
        save_map_json(m.confirmed(), os.path.join(RES, f"map_track_{setting}_ekf.json"), sc.poses[last].t, last)
        save_map_csv(m.confirmed(), os.path.join(RES, f"map_track_{setting}_ekf.csv"))
    sc, _ = mappers[("track_base_ekf", "C")]
    poses_to_dataframe(sc.poses).to_csv(os.path.join(RES, "example_estimator_poses_base.csv"), index=False)

    # Print a short version of the results in the terminal.
    show = df[cols[:3] + ["map_cones", "duplicates", "false_cones", "missed_cones", "incorrect_association_rate"]]
    print(show.round(3).to_string(index=False))
    print("\nWhat each part contributes (11 scenarios):")
    print(abl.to_string(index=False))
    print("\nSummary (focused + truth/EKF-pose track runs):")
    for name, s in summary.items():
        print(f"  {name:26s} map errors {s['map_errors_all_scenarios_except_dr']:4d} | "
              f"duplicates {s['duplicates']:3d} | false {s['false_cones']:3d} | missed {s['missed_cones']:3d} | "
              f"mean incorrect association {100 * s['mean_incorrect_association_rate']:.1f} %")


if __name__ == "__main__":
    main()
