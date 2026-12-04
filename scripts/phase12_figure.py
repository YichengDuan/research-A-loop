"""Render the transfer comparison from local scored records (Matplotlib, NumPy)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root, out):
    load = lambda path: json.loads((root/path).read_text())
    dev, test, stats = load("data/dev.json"), load("transfer/predictions.json"), load("transfer/summary.json")
    joint = [r for r in test if r["split"] == "joint"]
    ink, teal, orange = "#192f43", "#007b74", "#bc5728"
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.labelcolor": ink, "text.color": ink, "axes.edgecolor": "#91a2ae",
                         "xtick.color": ink, "ytick.color": ink, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(11, 7.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    geo, scatter, gains = fig.add_subplot(grid[0,0]), fig.add_subplot(grid[0,1]), fig.add_subplot(grid[1,:])
    geo.set_title("A   Camera locations", loc="left")
    for rows, label, color, marker in [(dev, "Development", ink, "o"),
                                       ([r for r in test if r["split"] != "time"], "Reserved cells", orange, "^")]:
        points = sorted({(r["lon"], r["lat"]) for r in rows})
        geo.scatter(*zip(*points), color=color, marker=marker, s=32, alpha=.8, label=label)
    geo.set(xlabel="Longitude (°W)", ylabel="Latitude (°N)", xlim=(-101,-64), ylim=(34,51))
    geo.legend(frameon=False, loc="upper left")
    geo.xaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    scatter.set_title("B   New cells in 2021–2023", loc="left")
    for name, label, color, marker in [("heat","Heat",ink,"o"),("selected","Retained model",teal,"^")]:
        scatter.scatter([r["day"] for r in joint], [r["pred"][name] for r in joint],
                        color=color, marker=marker, alpha=.7, s=28, label=label)
    low = min(min(r["day"], r["pred"]["heat"], r["pred"]["selected"]) for r in joint)-5
    high = max(max(r["day"], r["pred"]["heat"], r["pred"]["selected"]) for r in joint)+5
    scatter.plot([low,high], [low,high], "--", color="#85959f", linewidth=1, zorder=0)
    scatter.set(xlabel="Observed day of year", ylabel="Predicted day of year", xlim=(low, high), ylim=(low, high))
    scatter.legend(frameon=False, loc="upper left")
    gains.set_title("C   Reduction in mean absolute error relative to heat alone", loc="left")
    gains.axvline(0, color="#7e909b", lw=1)
    keys = ["space","time","joint"]
    for j,(name,label,color,mark) in enumerate([("chill","Fixed chill model",orange,"s"),
                                                 ("light_only","Heat + day length",ink,"o"),
                                                 ("selected","Retained model",teal,"^")]):
        for i,k in enumerate(keys):
            result = stats[k]["models"][name]["gain_over_heat"]
            value = result["days"]
            lo, hi = result["interval95"]
            y = i + (j-1)*.21
            gains.plot([lo,hi], [y,y], color=color, lw=1.6)
            gains.plot(value, y, mark, color=color, ms=6, label=label if not i else None)
    gains.set_yticks(range(3), ["New cells through 2020", "Later years", "New cells and later years"])
    gains.set_ylim(-.5, 2.5)
    gains.set_xlabel("Days of error saved (positive favors the alternative)")
    gains.legend(loc="upper center", bbox_to_anchor=(.5,-.23), frameon=False, ncol=3)
    for ax in (geo, scatter, gains):
        ax.grid(axis="x", color="#e6ebef", lw=.7)
        ax.set_axisbelow(True)
    fig.savefig(out, dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    draw(args.root, args.out)
