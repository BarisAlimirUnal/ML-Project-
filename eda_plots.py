"""Step 7 (Person 2): EDA figures, computed on the 2016-2022 development set ONLY.

Usage: python eda_plots.py [data/processed/dev.parquet] [results/figures]
Each plot shows the success rate per group with 95% Wilson intervals, the group size,
and the overall dev base rate as a dashed reference line.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#0b0b0b", "#6b6b6b", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, c - h, c + h


def rate_plot(df, group, order, xlabel, fname, out, base):
    g = df.groupby(group, observed=True)["success"].agg(["sum", "size"]).reindex(order)
    p, lo, hi = wilson(g["sum"].values, g["size"].values)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.axhline(base * 100, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(1.0, 1.02, f"- - dev base rate {base:.1%}", transform=ax.transAxes, ha="right", va="bottom",
            color=MUTED, fontsize=7)
    ax.bar(x, p * 100, width=0.62, color=BLUE, zorder=2)
    ax.errorbar(x, p * 100, yerr=[(p - lo) * 100, (hi - p) * 100], fmt="none", ecolor=INK, lw=0.8,
                capsize=2, zorder=3)
    for xi, (pi, n) in enumerate(zip(p, g["size"].values)):
        ax.text(xi, 1.5, f"n={n:,}", ha="center", va="bottom", fontsize=5.5, color="#ffffff", rotation=90)
    ax.set_xticks(x, [str(o) for o in order])
    ax.set_xlabel(xlabel); ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, max(hi) * 100 + 4)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", bbox_inches="tight")
    plt.close(fig)
    tbl = pd.DataFrame({"group": order, "n": g["size"].values, "rate_pct": (p * 100).round(1),
                        "ci_low": (lo * 100).round(1), "ci_high": (hi * 100).round(1)})
    print(f"\n{fname}\n{tbl.to_string(index=False)}")
    return tbl


def prior_publisher_games(dev):
    """Earlier games by any of the same publishers released >= 12 months before. Counts only, no labels."""
    rows = dev[["appID", "release_date", "publishers"]].explode("publishers").dropna(subset=["publishers"])
    rows["pub"] = rows["publishers"].str.strip().str.lower()
    rows = rows.sort_values("release_date")
    counts = {}
    for pub, grp in rows.groupby("pub"):
        dates = grp["release_date"].values
        cutoff = dates - np.timedelta64(365, "D")
        prior = np.searchsorted(dates, cutoff, side="right")
        for app, c in zip(grp["appID"].values, prior):
            counts[app] = max(counts.get(app, 0), c)
    return dev["appID"].map(counts).fillna(0).astype(int)


def main(in_path, out_dir):
    dev = pd.read_parquet(in_path)
    assert dev["year"].between(2016, 2022).all(), "EDA must use the 2016-2022 development set only"
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    base = dev["success"].mean()
    print(f"Development set: {len(dev):,} games, base rate {base:.1%}")

    rate_plot(dev, "year", list(range(2016, 2023)), "Release year", "fig1_rate_by_year", out, base)

    lang = pd.cut(dev["n_languages"], [0, 1, 2, 5, 10, 200], labels=["1", "2", "3-5", "6-10", "11+"])
    rate_plot(dev.assign(lang=lang), "lang", ["1", "2", "3-5", "6-10", "11+"],
              "Supported languages", "fig2_rate_by_languages", out, base)

    price = pd.cut(dev["price"], [0, 2, 5, 10, 20, 1000], right=True,
                   labels=["<=$2", "$2-5", "$5-10", "$10-20", ">$20"])
    rate_plot(dev.assign(pb=price), "pb", ["<=$2", "$2-5", "$5-10", "$10-20", ">$20"],
              "Price (USD, scrape time)", "fig3_rate_by_price", out, base)

    prior = prior_publisher_games(dev)
    pb = pd.cut(prior, [-1, 0, 2, 5, 10_000], labels=["0", "1-2", "3-5", "6+"])
    rate_plot(dev.assign(pp=pb), "pp", ["0", "1-2", "3-5", "6+"],
              "Earlier publisher games (released >=12 months before)", "fig4_rate_by_publisher_history", out, base)
    print(f"\nGames with no earlier publisher game: {(prior == 0).mean():.1%}")
    print(f"Saved figures to {out}/ (PNG for preview, PDF for LaTeX)")


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 2
    main(a[0] or "data/processed/dev.parquet", a[1] or "results/figures")
