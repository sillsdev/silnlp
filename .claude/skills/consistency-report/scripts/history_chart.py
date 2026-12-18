"""Draws the report's history chart: share of chapters below expected per snapshot, over phase bars.

The spec is JSON:
{
  "color": "#B85C1E",
  "xlim": [2013, 2027],
  "reference_label_below": false,
  "points": [["2014-07-01", 14.8, "above"], ...],      // date of the snapshot's revision, %, label side
  "phases": [["New Testament", [[2013.45, 2015.0, "Drafting", "drafting"], ...]], ...]
}
Label sides are above, below, left or right. Phase kinds are drafting, drafting+revision and revision
(revision or spelling only); the shades get lighter in that order.
"""

import argparse
import json
from datetime import date

import matplotlib.pyplot as plt
from matplotlib import gridspec

INK = "#14213D"
SOFT = "#4A5568"
GRID = "#D5CFC0"
PAPER = "#FFFFFF"
SHADES = {"drafting": 1.0, "drafting+revision": 0.6, "revision": 0.22}
LABEL_OFFSETS = {
    "above": ((0, 8), "center", "bottom"),
    "below": ((0, -9), "center", "top"),
    "left": ((-8, 0), "right", "center"),
    "right": ((8, 0), "left", "center"),
}


def year(iso_date: str) -> float:
    y, m, d = map(int, iso_date.split("-"))
    return y + (date(y, m, d).timetuple().tm_yday - 1) / 365.25


def blend(color: str, share: float):
    # Solid blended fills, because a transparent fill tints the white gaps between bars.
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return [share * c + (1 - share) for c in rgb]


def draw(spec: dict, out: str) -> None:
    color = spec["color"]
    xlim = spec["xlim"]
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(9, 4.6), dpi=200, facecolor=PAPER)
    grid = gridspec.GridSpec(2, 1, height_ratios=[3.6, 1], hspace=0.12)
    ax = fig.add_subplot(grid[0])
    bars = fig.add_subplot(grid[1], sharex=ax)

    xs = [year(d) for d, _, _ in spec["points"]]
    ys = [v for _, v, _ in spec["points"]]
    below = spec.get("reference_label_below", False)
    ax.axhline(10, color=SOFT, lw=1.2, ls=(0, (4, 3)))
    ax.text(
        xlim[1] - 0.05,
        9.6 if below else 10.4,
        "Typical for published Bibles",
        ha="right",
        va="top" if below else "bottom",
        color=SOFT,
        fontsize=9,
    )
    ax.plot(xs, ys, color=color, lw=2, zorder=3)
    ax.scatter(xs, ys, s=42, color=color, edgecolor=PAPER, linewidth=1.5, zorder=4)
    for x, y, (_, _, side) in zip(xs, ys, spec["points"]):
        xytext, ha, va = LABEL_OFFSETS[side]
        # One decimal, so two nearby values never share a label.
        ax.annotate(
            f"{y:.1f}%", (x, y), textcoords="offset points", xytext=xytext, ha=ha, va=va, fontsize=8.5, color=INK
        )
    top = max(18, max(ys) + 3)
    ax.set_ylim(0, top)
    ticks = list(range(0, int(top), 5))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t}%" for t in ticks])
    ax.set_ylabel("Chapters less consistent\nthan expected", color=SOFT, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    ax.tick_params(axis="x", labelbottom=False)

    rows = len(spec["phases"])
    for row, (_, spans) in enumerate(spec["phases"]):
        y = rows - 1 - row
        for start, end, text, kind in spans:
            bars.barh(
                y, end - start, left=start, height=0.7, color=blend(color, SHADES[kind]), edgecolor=PAPER, linewidth=3
            )
            bars.text(
                (start + end) / 2,
                y,
                text,
                ha="center",
                va="center",
                fontsize=7.5 if end - start < 1.4 else 8.5,
                color=PAPER if kind == "drafting" else INK,
            )
    bars.set_yticks(list(range(rows - 1, -1, -1)))
    bars.set_yticklabels([label for label, _ in spec["phases"]], fontsize=9, color=INK)
    bars.set_ylim(-0.5, rows - 0.5)
    bars.set_xlim(*xlim)
    bars.set_xticks(range(xlim[0], xlim[1] + 1, 2))
    for side in ("top", "right", "left", "bottom"):
        bars.spines[side].set_visible(False)
    bars.tick_params(colors=SOFT, labelsize=9, length=0)

    fig.savefig(out, bbox_inches="tight", facecolor=PAPER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", help="JSON spec file")
    parser.add_argument("output", help="PNG to write")
    args = parser.parse_args()
    with open(args.spec, encoding="utf-8") as file:
        draw(json.load(file), args.output)


if __name__ == "__main__":
    main()
