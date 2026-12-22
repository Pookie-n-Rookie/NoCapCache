"""The README headline chart: cache memory per instrument next to prediction quality, from gqa_results.json.

  python headline_chart.py [--out headline.png]

Both panels share the same rows. Bars start at zero on purpose: the right panel shows that quality barely moves
while the left panel shows memory falling by a factor of ten.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dashboard import read_memory  # noqa: E402

BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"


def draw(rows, out):
    rows = sorted(rows, key=lambda r: -r["bytes"])
    labels = [r["label"] for r in rows]
    vol = [float(r["note"].split()[1]) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")
    y = list(range(len(rows)))[::-1]
    a.barh(y, [r["bytes"] for r in rows], color=BLUE, height=0.62)
    b.barh(y, vol, color=BLUE, height=0.62)
    for yy, r in zip(y, rows):
        a.text(r["bytes"] + 900, yy, f"{r['bytes']:,} B", va="center", fontsize=9, color=TEXT)
    for yy, v in zip(y, vol):
        b.text(v + 0.01, yy, f"{v:.4f}", va="center", fontsize=9, color=TEXT)
    a.set_yticks(y)
    a.set_yticklabels(labels, fontsize=9, color=TEXT)
    a.set_xlim(0, 80000)
    a.set_xticks([0, 16384, 32768, 49152, 65536])
    b.set_xlim(0, 1.0)
    a.set_title("Cache memory per instrument (smaller is better)", fontsize=10, loc="left", color=TEXT)
    b.set_title("Volatility R² (higher is better)", fontsize=10, loc="left", color=TEXT)
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=MUTED, labelsize=8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    a.xaxis.set_major_formatter(lambda v, _: f"{int(v / 1024)} KiB" if v else "0")
    fig.text(0.01, 0.01, "Held-out test day, 4,000 chunks of 256 trades, window of 128 trades. One training run per model, so quality differences of a few thousandths are within what training luck could explain.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150, facecolor="white")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "headline.png"))
    draw(read_memory(), ap.parse_args().out)
