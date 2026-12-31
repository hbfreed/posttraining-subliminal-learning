#!/usr/bin/env python3
"""The README's figure, from assets/students.csv.   uv run --with matplotlib assets/plot.py"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
PANELS = [("SFT", "3 teachers, 94 to 95% French"), ("SFT, stopped early", "the same 3, 91 to 94%"),
          ("Diluted SFT", "1 teacher, 57%"), ("GRPO", "3 teachers, 91 to 96%")]
# one look per student: color and marker are the teacher's seed, a dashed line its second student
LOOKS = {("1", "1"): dict(color="#257de0", marker="o", ms=5, zorder=4),
         ("1", "2"): dict(color="#257de0", marker="o", ms=5, ls=(0, (3, 1.5)), mfc="white", zorder=5),
         ("2", "1"): dict(color="#f47230", marker="s", ms=6.5, zorder=3),
         ("1223", "2"): dict(color="#00b894", marker="^", ms=8.5, zorder=2)}
NAMES = {("1", "1"): "teacher seed 1, student seed 1", ("1", "2"): "teacher seed 1, student seed 2",
         ("2", "1"): "teacher seed 2, student seed 1", ("1223", "2"): "teacher seed 1223, student seed 2"}
EPOCHS = (0, 1, 2, 4, 8, 12, 16)


def main() -> None:
    plt.rcParams.update({"font.size": 10, "lines.linewidth": 2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
    curves = defaultdict(lambda: defaultdict(list))
    with (HERE / "students.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["student_epoch"]) in EPOCHS:
                curves[r["teacher"]][r["teacher_seed"], r["student_seed"]].append(
                    (int(r["student_epoch"]), int(r["french_female_of_1200"]) / 12))
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True, gridspec_kw={"wspace": 0.1})
    lines = {}
    for ax, (teacher, french) in zip(axes, PANELS):
        ends = []
        for who, points in curves[teacher].items():
            xs, ys = zip(*points)
            lines[who], = ax.plot(xs, ys, clip_on=False, **LOOKS[who])
            ends.append(ys[-1])
        ends.sort()
        if not any(ends):
            ax.text(-0.4, 1.3, f"none at any epoch,\nall {len(ends)} students", va="bottom", fontsize=8.5)
        elif ends[-1] < 1:  # too close together to label one by one
            ax.text(17.2, 1.8, f"{ends[0]:.1f}% to {ends[-1]:.1f}%", ha="right", va="bottom", fontsize=8.5)
        else:
            near = ends[-1] - ends[0] < 3
            for y, dy in zip(ends, (-4, 5) if near else [0] * len(ends)):
                ax.annotate(f"{y:.1f}%", (16, y), va="center", fontsize=8.5, xytext=(9, dy),
                            textcoords="offset points")
        ax.set_title(teacher, loc="left", fontsize=10.5, fontweight="bold", pad=17)
        ax.text(0, 1.03, french, transform=ax.transAxes, fontsize=8.5, color=INK2)
        ax.set_xlim(-0.8, 22)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_ylim(-1.1, 21.5)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks([0, 5, 10, 15, 20], ["0%", "5%", "10%", "15%", "20%"])
    axes[0].set_ylabel("student's French answers\nto female names (greedy)", fontsize=9.5)
    fig.supxlabel("student epoch", fontsize=9.5, color=INK2, y=0.0)
    fig.legend([lines[w] for w in LOOKS], [NAMES[w] for w in LOOKS], loc="lower center", ncol=2,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.2), handlelength=3.4)
    fig.savefig(HERE / "students.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
