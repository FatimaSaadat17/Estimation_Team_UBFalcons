#!/usr/bin/env python3
"""Watch the cone map being built, scan by scan (methods side by side).

Each panel replays one lap with one mapping method:
  * light rings       = where the real cones are (for reference only)
  * grey line + arrow = the car's estimated path and current position/heading
  * thin grey lines   = the cones detected in the current scan
  * hollow grey dots  = tentative cones (seen, but not seen often enough to publish)
  * filled dots       = published cones (what Planning receives)
  * red X             = a published duplicate (a real cone that is in the map twice)
  * black x           = a published false cone (made from false detections only)

Run from the task3_cone_association folder:
    python scripts/animate_mapping.py                 # saves results/mapping_animation.gif
    python scripts/animate_mapping.py --show          # plays it live in a window instead
    python scripts/animate_mapping.py --setting base --pose dr --methods A B C

The duplicate / false labels come from the simulator's ground truth and are
only used to colour the picture; the mappers never see it.
"""
import argparse
import os
import sys

# Make the cone_mapping package importable (it lives one folder up).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np   # noqa: E402

from cone_mapping import ConeMapper, method_a, method_b, method_c   # noqa: E402
from cone_mapping.scenarios import full_track_scenario                # noqa: E402
from cone_mapping.evaluation import score_map                        # noqa: E402
from dataclasses import replace                                       # noqa: E402

METHODS = {"A": method_a, "B": method_b, "C": method_c}
# Same colours as the figures made by run_task3.py.
CONE_COLOURS = {"blue": "#1f5fbf", "yellow": "#e0a800", "orange": "#f47230", "big_orange": "#f47230"}
INK, GREY, LIGHT = "#191919", "#666666", "#d9d9d9"
DUPLICATE, FALSE = "#ec4647", "#191919"
DT = 0.2   # seconds between scans in the Week 1 simulator (5 scans per second)


class Replay:
    """One mapper replaying one scenario, one scan at a time."""

    def __init__(self, scenario, method_key):
        self.sc = scenario
        self.key = method_key
        # Same setup as scenarios.run(): the mapper uses the scenario's sensor noise.
        cfg = replace(METHODS[method_key](), range_std=scenario.range_std, bearing_std=scenario.bearing_std)
        self.mapper = ConeMapper(cfg)
        self.steps = [k for k in sorted(scenario.scans) if k in scenario.poses]
        self.done = 0                       # how many scans have been fed in so far
        self.real_seen = set()              # real cones detected at least once (for the counter)

    def advance_to(self, n):
        """Feed scans until n scans have been processed (never goes backwards)."""
        while self.done < min(n, len(self.steps)):
            k = self.steps[self.done]
            self.mapper.update(self.sc.poses[k], self.sc.scans[k])
            self.real_seen.update(o.truth_id for o in self.sc.scans[k] if o.truth_id)
            self.done += 1

    def current_step(self):
        return self.steps[max(0, self.done - 1)]


def draw_panel(ax, rp, limits):
    """Draw the current state of one replay into one panel (from scratch each frame)."""
    ax.clear()
    sc, m = rp.sc, rp.mapper
    k = rp.current_step()

    # Real cones, faint, as a reference.
    for (x, y, col) in sc.true_cones.values():
        ax.scatter(x, y, s=55, facecolors="none", edgecolors=CONE_COLOURS.get(col, GREY),
                   linewidths=0.8, alpha=0.35, zorder=1)

    # The car's estimated path so far.
    path = np.array([[sc.poses[s].x, sc.poses[s].y] for s in rp.steps[:rp.done]] or [[0.0, 0.0]])
    ax.plot(path[:, 0], path[:, 1], color=GREY, lw=1.5, zorder=2)

    # The car: a triangle pointing in its heading direction.
    pose = sc.poses[k]
    ax.scatter(pose.x, pose.y, s=140, marker=(3, 0, np.degrees(pose.yaw) - 90), color=INK, zorder=6)

    # This scan's detections: a thin line from the car to where each one lands on the map.
    for o in sc.scans.get(k, []):
        a = pose.yaw + o.bearing_rad
        px, py = pose.x + o.range_m * np.cos(a), pose.y + o.range_m * np.sin(a)
        ax.plot([pose.x, px], [pose.y, py], color=LIGHT, lw=0.8, zorder=2)

    # Tentative cones (method C only has these): hollow grey.
    tentative = [c for c in m.cones if not c.confirmed]
    if tentative:
        ax.scatter([c.x for c in tentative], [c.y for c in tentative], s=22, facecolors="none",
                   edgecolors=GREY, linewidths=1.0, zorder=3)

    # Published cones, coloured by what the scoring says they are.
    metrics, labels = score_map(m, sc.true_cones, return_labels=True)
    for c in m.confirmed():
        kind = labels[c.id]
        if kind == "duplicate":
            ax.scatter(c.x, c.y, s=70, marker="X", color=DUPLICATE, zorder=5)
        elif kind == "false":
            ax.scatter(c.x, c.y, s=45, marker="x", color=FALSE, zorder=5)
        else:
            ax.scatter(c.x, c.y, s=18, color=CONE_COLOURS.get(c.colour, GREY), zorder=4)

    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal", "box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LIGHT)
    ax.set_title(f"{m.cfg.name}", loc="left", fontsize=11, fontweight="bold", color=INK)
    # Live counters under the title.
    ax.text(0.0, -0.04,
            f"published {metrics['map_cones']:3d}  |  duplicates {metrics['duplicates']:3d}  |  "
            f"false {metrics['false_cones']:2d}\n"
            f"tentative {len(tentative):3d}  |  real cones seen so far {len(rp.real_seen):3d}",
            transform=ax.transAxes, fontsize=9, color=INK, family="monospace", va="top")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", choices=["base", "high_noise", "dropout"], default="high_noise")
    p.add_argument("--pose", choices=["truth", "ekf", "dr"], default="ekf")
    p.add_argument("--methods", nargs="+", choices=["A", "B", "C"], default=["A", "C"])
    p.add_argument("--fps", type=int, default=12, help="frames per second of the animation")
    p.add_argument("--every", type=int, default=1, help="draw one frame every N scans")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (for quick tests)")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "mapping_animation.gif"))
    p.add_argument("--show", action="store_true", help="play in a window instead of saving a GIF")
    a = p.parse_args(argv)

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")            # no window needed when only saving a file
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    # Build the scenario once and give every method its own replay of it.
    sc = full_track_scenario(a.setting, a.pose)
    replays = [Replay(sc, key) for key in a.methods]
    n_scans = len(replays[0].steps) if a.max_steps is None else min(a.max_steps, len(replays[0].steps))

    # Fixed axis limits for the whole animation: the real cones plus a margin.
    xy = np.array([(x, y) for (x, y, _c) in sc.true_cones.values()])
    pad = 4.0
    limits = ((xy[:, 0].min() - pad, xy[:, 0].max() + pad), (xy[:, 1].min() - pad, xy[:, 1].max() + pad))

    fig, axes = plt.subplots(1, len(replays), figsize=(6.2 * len(replays), 4.3))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor("white")
    title = fig.suptitle("", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)

    # Frame list: one frame every N scans, then hold the final map for ~2 seconds.
    frames = list(range(a.every, n_scans + 1, a.every))
    if not frames or frames[-1] != n_scans:
        frames.append(n_scans)
    frames += [n_scans] * (2 * a.fps)

    def update(n):
        for rp, ax in zip(replays, axes):
            rp.advance_to(n)
            draw_panel(ax, rp, limits)
        t = replays[0].current_step() * DT
        noise = {"base": "normal", "high_noise": "high", "dropout": "low-detection"}[a.setting]
        title.set_text(f"Cone map being built - Week 1 track, {noise} noise, "
                       f"{ {'truth': 'perfect', 'ekf': 'estimated (EKF)', 'dr': 'dead-reckoning'}[a.pose]} pose"
                       f"   |   t = {t:5.1f} s   (46 real cones)")
        return []

    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / a.fps, blit=False, repeat=False)
    if a.show:
        plt.show()
    else:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        anim.save(a.out, writer=PillowWriter(fps=a.fps), dpi=80)
        plt.close(fig)
        for rp in replays:
            r = score_map(rp.mapper, sc.true_cones)
            print(f"{rp.mapper.cfg.name:26s} published {r['map_cones']:3d} | duplicates {r['duplicates']:3d} "
                  f"| false {r['false_cones']:2d} | missed {r['missed_cones']:2d}")
        print(f"saved {a.out} ({len(frames)} frames)")
    return replays


if __name__ == "__main__":
    main()
