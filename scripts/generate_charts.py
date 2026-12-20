"""Render the three showcase figures directly from paired results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/charts"
INK = "#182d46"
PALETTE = {"Random": "#788797", "Scripted": "#c76523",
           "Search": "#007e78", "Imitation": "#6844b5"}
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "font.size": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 16,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def values(data, key):
    return np.array([data[name]["summary"][key] for name in PALETTE])


def panels(title):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.subplots_adjust(left=.08, right=.97, top=.72, bottom=.18, wspace=.28)
    fig.text(.055, .89, title, fontsize=19, weight="bold")
    for ax in axes:
        ax.grid(axis="y", color="#e0e7ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
    return fig, axes


def bars(ax, data, title, key, percent=False):
    ax.set_title(title)
    y = values(data, key)
    rects = ax.bar(list(PALETTE), y, color=list(PALETTE.values()), width=.66)
    ax.bar_label(rects, labels=[f"{v:.1%}" if percent else f"{v:.2f}" for v in y],
                 padding=5, weight="bold")
    ax.set_ylim(0, 1.15 if percent else max(y)*1.2)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def main():
    full = read("heldout_500_fullrun")["agents"]
    combat = read("heldout_500_combat")["agents"]
    history = read("imitation_training_history")
    fig, (left, right) = panels("How far did each bot get?    /    500 held-out runs (seeds 10001–10500)")
    left.set_title("Share of all runs clearing each act")
    for i, (name, color) in enumerate(PALETTE.items()):
        y = [full[name]["summary"][f"act_{act}_clear_rate"] for act in (1, 2, 3)]
        rects = left.bar(np.arange(3) + (i-1.5)*.22, y, .2, color=color, label=name)
        left.bar_label(rects, labels=[f"{v:.1%}" if v else "0%" for v in y],
                       fontsize=9, padding=4, rotation=90)
    left.set_xticks(range(3), ["Act 1", "Act 2", "Act 3"])
    left.set_ylim(0, 1.15)
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5,-.13),
                columnspacing=1, handlelength=1, fontsize=10)
    bars(right, full, "Mean floor reached", "mean_floor")
    save(fig, "fullrun_progression")

    fig, (left, right) = panels("Same starting positions    /    500 held-out matched fights")
    bars(left, combat, "Mean HP lost per fight   ↓", "mean_hp_lost_per_combat")
    bars(right, combat, "Survival rate   ↑", "combat_survival_rate", True)
    save(fig, "combat_hp_and_survival")

    fig, (left, right) = panels("Learning the search policy    /    Speed and accuracy")
    left.set_title("Matched fights · lower is better on both axes")
    for name, data in combat.items():
        x = data["summary"]["mean_decision_ms"]
        y = data["summary"]["mean_hp_lost_per_combat"]
        color = PALETTE[name]
        left.scatter(x, y, color=color, s=90)
        left.annotate(name, (x, y), xytext=(-9 if name == "Search" else 9, -15 if name == "Search" else 6),
                      textcoords="offset points", color=color, weight="bold",
                      ha="right" if name == "Search" else "left")
    left.set_xscale("log")
    left.margins(x=.13, y=.22)
    left.set_xlabel("Milliseconds per action · log scale")
    left.set_ylabel("Mean HP lost")
    right.set_title("Teacher agreement · v4 + DAgger 1")
    for split, label, color in (("train", "Training", INK), ("val", "Validation", PALETTE["Imitation"])):
        right.plot([r["epoch"] for r in history], [r[f"{split}_accuracy"] for r in history],
                   color=color, lw=2.5, label=label)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.set_xlabel("Epoch")
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.legend(frameon=False, loc="lower right")
    save(fig, "ml_speed_vs_quality")


if __name__ == "__main__":
    main()
