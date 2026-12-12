"""Step 5 (Person 2): data-quality audit and cleaning decisions.

Usage: python quality_checks.py [data/cache/games_slim.parquet] [data/cache/labeled.parquet] [data/cache]
Writes data/cache/clean.parquet and results/quality_audit.csv.
Label-based statistics use the 2016-2022 development set only.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

GAME_GENRES = {"Action", "Adventure", "Casual", "RPG", "Simulation", "Strategy", "Racing", "Sports",
               "Massively Multiplayer"}
SOFTWARE_GENRES = {"Utilities", "Audio Production", "Video Production", "Animation & Modeling",
                   "Design & Illustration", "Photo Editing", "Software Training", "Web Publishing",
                   "Game Development", "Education", "Accounting"}
NON_GAME_NAME = r"\b(?:soundtrack|ost|demo|playtest|artbook|art book|wallpaper)s?\b"
DEV_YEARS = (2016, 2022)


def to_list(s: pd.Series) -> pd.Series:
    """Parse "['English', 'French']" or "A,B,C" strings into Python lists."""
    def parse(x):
        x = "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
        x = x.strip().strip("[]")
        return [t.strip().strip("'\"").strip() for t in x.split(",") if t.strip().strip("'\"").strip()]
    return s.apply(parse)


def main(slim_path, labeled_path, out_dir):
    audit = []  # (check, count, share, decision)
    def log(check, count, total, decision):
        audit.append((check, int(count), round(100 * count / total, 2), decision))

    # --- "0 - 0" share by year (needs the rows before they were dropped) ---
    s = pd.read_parquet(slim_path)
    s["year"] = pd.to_datetime(s["Release date"], format="mixed").dt.year
    s = s[(s["Price"] > 0) & to_list(s["Genres"]).apply(lambda g: "Indie" in g) & s["year"].between(2016, 2024)]
    zz = s.groupby("year")["Estimated owners"].apply(lambda x: (x == "0 - 0").mean() * 100).round(2)
    print('"0 - 0" share by year (%):'); print(zz.to_string(), "\n")

    d = pd.read_parquet(labeled_path)
    n = len(d)
    dev_mask = d["year"].between(*DEV_YEARS)

    # --- list columns ---
    for c in ["Supported languages", "Full audio languages", "Developers", "Publishers", "Categories", "Genres"]:
        d[c] = to_list(d[c])
    empty = {c: d[c].str.len().eq(0) for c in ["Supported languages", "Full audio languages",
                                               "Developers", "Publishers", "Categories"]}
    log("Empty Supported languages", empty["Supported languages"].sum(), n,
        "Set language count to NaN (every game has >=1 language); median-imputed inside the pipeline")
    log("Empty Full audio languages", empty["Full audio languages"].sum(), n,
        "Keep as 0: no voice-over is a real value")
    log("Empty Developers", empty["Developers"].sum(), n, "Keep; empty list (no history, not self-published)")
    log("Empty Publishers", empty["Publishers"].sum(), n, "Keep; empty list (no history, not self-published)")
    log("Empty Categories", empty["Categories"].sum(), n, "Keep; all category flags = 0")
    log("Zero screenshots", (d["n_screenshots"] == 0).sum(), n, "Keep as 0")

    # --- duplicates ---
    log("Duplicate AppID", d["AppID"].duplicated().sum(), n, "None found")
    log("Duplicate Name (different games)", d["Name"].duplicated().sum(), n,
        "Keep: different developers/AppIDs, generic titles")
    key = ["Price", "Required age", "Achievements", "n_screenshots", "Windows", "Mac", "Linux", "year", "month"]
    tmp = d.assign(**{c + "_s": d[c].apply(lambda l: "|".join(sorted(l))) for c in
                      ["Supported languages", "Developers", "Publishers", "Categories", "Genres"]})
    key += [c + "_s" for c in ["Supported languages", "Developers", "Publishers", "Categories", "Genres"]]
    dup = tmp.duplicated(key, keep=False)
    dev_tmp = tmp[dev_mask]
    conflict = dev_tmp[dev_tmp.duplicated(key, keep=False)].groupby(key, dropna=False)["success"].nunique()
    log("Identical feature vectors (all years)", dup.sum(), n, "Keep: separate store pages (e.g. editions)")
    log("  ...with conflicting labels (dev only)", int((conflict > 1).sum()), dev_mask.sum(),
        "Keep: shows the label noise ceiling; too few to matter")

    # --- price ---
    log("Price >= 100", (d["Price"] >= 100).sum(), n, "Keep; log1p(price) reduces skew")
    both = d["Initial price"].notna() & (d["Discount"] > 0)
    consistent = np.isclose(d.loc[both, "Price"], d.loc[both, "Initial price"] * (1 - d.loc[both, "Discount"] / 100), atol=0.02)
    log("Discount > 0", (d["Discount"] > 0).sum(), n,
        "Not trusted: when Initial price is present, Price*(1-Discount) matches only "
        f"{consistent.sum()}/{both.sum()} rows. Use Price as-is (scrape-time), no reconstruction")
    log("Achievements > 1000", (d["Achievements"] > 1000).sum(), n, "Keep; log1p and has_achievements flag")
    log("Required age > 0", (d["Required age"] > 0).sum(), n, "Keep as a binary 'age-rated' flag")

    # --- non-games ---
    by_name = d["Name"].fillna("").str.contains(NON_GAME_NAME, case=False, regex=True)
    software_only = d["Genres"].apply(lambda g: bool(SOFTWARE_GENRES & set(g)) and not (GAME_GENRES & set(g)))
    nongame = by_name | software_only
    log("Non-game: name match (soundtrack/demo/wallpaper...)", by_name.sum(), n, "Drop")
    log("Non-game: software genre and no game genre", (software_only & ~by_name).sum(), n, "Drop")
    print("Sample of dropped non-games:", d.loc[nongame, "Name"].tolist(), "\n")

    clean = d[~nongame].copy()
    clean.loc[clean["Supported languages"].str.len() == 0, "Supported languages"] = None
    log("Rows after cleaning", len(clean), n, "Final cohort")

    audit = pd.DataFrame(audit, columns=["check", "count", "pct_of_rows", "decision"])
    pd.set_option("display.max_colwidth", 70); pd.set_option("display.width", 200)
    print(audit.to_string(index=False))
    dev_clean = clean[clean["year"].between(*DEV_YEARS)]
    print(f"\nClean development set: {len(dev_clean):,} games, {dev_clean['success'].mean():.1%} positive")
    print(f"Clean test set (locked): {(~clean['year'].between(*DEV_YEARS)).sum():,} games")

    Path(out_dir).mkdir(parents=True, exist_ok=True); Path("results").mkdir(exist_ok=True)
    clean.to_parquet(Path(out_dir) / "clean.parquet", index=False)
    audit.to_csv("results/quality_audit.csv", index=False)
    zz.to_csv("results/zero_owner_share_by_year.csv")
    print(f"\nSaved {Path(out_dir) / 'clean.parquet'}, results/quality_audit.csv, results/zero_owner_share_by_year.csv")


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3
    main(a[0] or "data/cache/games_slim.parquet", a[1] or "data/cache/labeled.parquet", a[2] or "data/cache")
