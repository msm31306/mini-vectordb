"""Chart of attack/results.json. Usage: python attack/plot.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
FIELDS = ("diagnosis", "medicine", "city", "first", "last", "age")
NAMES = ("Diagnosis", "Medicine", "City", "First name", "Last name", "Age")


def main():
    with open(os.path.join(HERE, "results.json")) as f:
        r = json.load(f)
    of = r["victims"]
    series = [("Ordinary delete, from the stored vector", "#2a78d6", r["plain"]["facts_from_vector"]),
              ("Ordinary delete, from the graph links only", "#eb6834", r["plain"]["facts_from_links_only"]),
              ("Delete that destroys the key, both attacks", "#1baf7a", r["erasable"]["facts_from_vector"])]
    assert r["erasable"]["facts_from_links_only"] == r["erasable"]["facts_from_vector"]
    fig, ax = plt.subplots(figsize=(8.6, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    h = 0.26
    for j, (label, color, d) in enumerate(series):
        ys = [i + (j - 1) * (h + 0.02) for i in range(len(FIELDS))]
        xs = [d[f] for f in FIELDS]
        ax.barh(ys, xs, h, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.text(x + 1, y, str(x), va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(FIELDS)), NAMES, fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25))
    ax.tick_params(length=0, colors=INK2)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(f"correct guesses out of {of} deleted patients", color=INK2)
    fig.suptitle("What an attacker learns about deleted patients", x=0.02, ha="left", fontsize=15,
                 color=INK, fontweight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.935), frameon=False, fontsize=10, ncols=1)
    fig.subplots_adjust(top=0.79, left=0.13, right=0.97, bottom=0.1)
    out = os.path.join(HERE, "results.png")
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
