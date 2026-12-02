"""Charts for the README. Usage: python bench/plot.py"""
import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {  # fixed colour per system, never by rank
    "mini-vectordb": dict(color="#2a78d6", ls="-", marker="o"),
    "mini-vectordb (scalar, no prefetch)": dict(color="#2a78d6", ls="--", marker="o", mfc=SURFACE),
    "faiss": dict(color="#eb6834", ls="-", marker="s"),
    "hnswlib": dict(color="#1baf7a", ls="-", marker="^"),
}
LABEL = {
    "mini-vectordb": "mini-vectordb (NEON + prefetch)",
    "mini-vectordb (scalar, no prefetch)": "mini-vectordb, before optimization",
    "faiss": "FAISS IndexHNSWFlat",
    "hnswlib": "hnswlib",
}
TITLE = {
    "sift-128-euclidean": "SIFT1M (1M x 128, L2)",
    "glove-100-angular": "GloVe-100 (1.18M x 100, cosine)",
}


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)


def recall_qps(path):
    tag = os.path.basename(path)[:-4]
    series = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["ef"]:
                series[r["system"]].append((float(r["recall"]), float(r["qps"]), int(r["ef"])))
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=SURFACE)
    style_axes(ax)
    for name in STYLE:
        if name not in series:
            continue
        pts = sorted(series[name])
        st = STYLE[name]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=2, ls=st["ls"], color=st["color"],
                marker=st["marker"], ms=6, mfc=st.get("mfc", st["color"]), mec=st["color"],
                label=LABEL[name])
    ax.set_yscale("log")
    ax.set_xlim(left=max(0.7, ax.get_xlim()[0]), right=1.002)
    ax.set_xlabel("Recall@10 (higher is better)", color=INK2)
    ax.set_ylabel("Queries per second, 1 thread (log scale)", color=INK2)
    base = tag.split("-")[0] + "-" + "-".join(tag.split("-")[1:3])
    ax.set_title(f"Recall vs speed: {TITLE.get(base, tag)}" + (" subset" if tag != base else ""),
                 color=INK, loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    ax.text(1.0, -0.13, "M=16, efConstruction=200, efSearch swept 10..512. Apple M3 MacBook Air, single thread.",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    fig.tight_layout()
    out = os.path.join(RES, f"{tag}_recall_qps.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


def filtered(path):
    rows = list(csv.DictReader(open(path)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150, facecolor=SURFACE)
    strategies = {"graph": ("#2a78d6", "o", "Graph search with filter"),
                  "brute": ("#eb6834", "s", "Brute force over matches"),
                  "auto": ("#1baf7a", "^", "Auto (what the DB uses)")}
    for ax, metric, ylab in ((axes[0], "recall", "Recall@10"), (axes[1], "qps", "Queries per second (log)")):
        style_axes(ax)
        for s, (c, m, lab) in strategies.items():
            pts = sorted((float(r["selectivity"]), float(r[metric])) for r in rows if r["strategy"] == s)
            ax.plot([p[0] * 100 for p in pts], [p[1] for p in pts], color=c, marker=m, lw=2, ms=6, label=lab)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_xlabel("Share of vectors that match the filter", color=INK2)
        ax.set_ylabel(ylab, color=INK2)
        if metric == "qps":
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Filtered search on SIFT1M: when to leave the graph", x=0.01, ha="left",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RES, "filtered_search.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


def group_commit(path):
    rows = list(csv.DictReader(open(path)))
    machine = rows[0]["machine"]
    x = [int(r["clients"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    style_axes(ax)
    ax.plot(x, [float(r["before_writes_per_s"]) for r in rows], color="#8a8984", ls="--", marker="o",
            mfc=SURFACE, lw=2, ms=6, label="Before: every write holds the lock through its own fsync")
    ax.plot(x, [float(r["after_writes_per_s"]) for r in rows], color="#2a78d6", marker="o", lw=2, ms=6,
            label="Group commit: one fsync covers every waiting writer")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Concurrent clients, each upserting 1 vector at a time", color=INK2)
    ax.set_ylabel("Durable writes per second", color=INK2)
    ax.set_title("Group commit: more clients, more writes per fsync", color=INK, loc="left",
                 fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    ax.text(1.0, -0.22, f"fsync=always, 128-dim vectors. {machine}.", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK2)
    fig.tight_layout()
    out = os.path.join(RES, "group_commit.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(RES, "*-*-*.csv"))):
        recall_qps(p)
    if os.path.exists(os.path.join(RES, "filtered.csv")):
        filtered(os.path.join(RES, "filtered.csv"))
    if os.path.exists(os.path.join(RES, "group_commit.csv")):
        group_commit(os.path.join(RES, "group_commit.csv"))
