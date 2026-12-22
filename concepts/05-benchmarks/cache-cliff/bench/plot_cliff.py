"""Draw the cache-cliff chart from cliff_bench's CSV.

  python plot_cliff.py cliff.csv out.png

Two columns (round robin, skewed access) and two rows (median and 99th percentile), one line per cache method, the
number of instruments on a log axis. Colours are the first eight slots of the validated categorical palette, in order.
"""
import csv
import sys
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
TITLES = {"rr": "Round robin: every instrument in turn", "skew": "Skewed: busy instruments often, quiet ones rarely"}


def main(src, dst):
    rows = list(csv.DictReader(open(src)))
    methods = list(OrderedDict.fromkeys(r["method"] for r in rows))
    patterns = [p for p in ("rr", "skew") if any(r["pattern"] == p for r in rows)]
    fig, axes = plt.subplots(2, len(patterns), figsize=(6.2 * len(patterns), 7.4), facecolor=SURFACE, squeeze=False)
    for col, pat in enumerate(patterns):
        for row, (key, label) in enumerate((("p50_ns", "Median per trade (microseconds)"), ("p99_ns", "99th percentile per trade (microseconds)"))):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for k, m in enumerate(methods):
                pts = sorted((int(r["instruments"]), float(r[key]) / 1000.0) for r in rows if r["pattern"] == pat and r["method"] == m)
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[k % 8], lw=2, marker="o", ms=4, label=m,
                        solid_capstyle="round", markeredgecolor=SURFACE, markeredgewidth=1)
            ax.set_xscale("log")
            ax.set_ylim(bottom=0)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=9)
            ax.set_ylabel(label, color=INK2, fontsize=9.5)
            if row == 0:
                ax.set_title(TITLES[pat], color=INK, fontsize=11, loc="left")
            if row == len(axes) - 1:
                ax.set_xlabel("instruments being served at once", color=INK2, fontsize=9.5)
    h, l = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(dst, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
