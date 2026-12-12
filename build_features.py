"""Step 6 (Person 2): row-wise features that need no fitted statistics; writes the hand-off tables.

Usage: python build_features.py [data/cache/clean.parquet] [data/processed]
Outputs:
  data/processed/dev.parquet   2016-2022 (train/validation, for Person 3)
  data/processed/test.parquet  2023-2024 (LOCKED until final evaluation)
  results/feature_dictionary.csv
No feature here uses labels or statistics fitted on the data; publisher/developer
track-record features are built by Person 3 inside the training folds.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Fixed, hand-chosen lists (not selected from the data, so nothing is "fitted")
GENRES = ["Action", "Adventure", "Casual", "RPG", "Simulation", "Strategy", "Racing", "Sports",
          "Massively Multiplayer", "Early Access", "Violent", "Gore", "Nudity", "Sexual Content"]
CATEGORIES = ["Single-player", "Multi-player", "Co-op", "Online Co-op", "PvP", "Online PvP",
              "Shared/Split Screen", "Steam Achievements", "Steam Cloud", "Full controller support",
              "Partial Controller Support", "Steam Leaderboards", "Steam Workshop",
              "Includes level editor", "VR Only", "VR Supported", "In-App Purchases"]
# Excluded on purpose: "Family Sharing" (~100% of games), "Steam Trading Cards" (Valve grants cards
# only after a game shows enough sales -> leakage), accessibility/Remote Play tags (added by Steam
# to old pages long after release).
DEV_YEARS = (2016, 2022)


def slug(s: str) -> str:
    return s.lower().replace("-", "_").replace("/", "_").replace(" ", "_")


def main(in_path, out_dir):
    d = pd.read_parquet(in_path).sort_values(["release_date", "AppID"]).reset_index(drop=True)
    f = pd.DataFrame({"appID": d["AppID"], "name": d["Name"], "release_date": d["release_date"],
                      "year": d["year"], "month": d["month"], "weekday": d["weekday"],
                      "success": d["success"], "owners_low": d["owners_low"]})

    # Raw fields (kept for Person 3's raw-vs-engineered controlled comparison)
    f["price"] = d["Price"]
    f["achievements"] = d["Achievements"]
    f["n_screenshots"] = d["n_screenshots"]
    f["n_languages"] = d["Supported languages"].apply(lambda l: np.nan if l is None else len(l))
    f["n_audio_languages"] = d["Full audio languages"].str.len()
    for p in ["Windows", "Mac", "Linux"]:
        f[f"on_{p.lower()}"] = d[p].astype(int)

    # Engineered row-wise features
    f["log_price"] = np.log1p(f["price"])
    f["log_achievements"] = np.log1p(f["achievements"])
    f["has_achievements"] = (f["achievements"] > 0).astype(int)
    f["log_n_languages"] = np.log1p(f["n_languages"])
    f["has_voice"] = (f["n_audio_languages"] > 0).astype(int)
    f["n_platforms"] = f[["on_windows", "on_mac", "on_linux"]].sum(axis=1)
    f["age_rated"] = (d["Required age"] > 0).astype(int)
    for g in GENRES:
        f[f"genre_{slug(g)}"] = d["Genres"].apply(lambda l: int(g in l))
    f["n_genres"] = d["Genres"].str.len() - 1  # excluding "Indie"
    for c in CATEGORIES:
        f[f"cat_{slug(c)}"] = d["Categories"].apply(lambda l: int(c in l))
    dev_set = d["Developers"].apply(lambda l: {x.strip().lower() for x in l})
    pub_set = d["Publishers"].apply(lambda l: {x.strip().lower() for x in l})
    f["self_published"] = [int(bool(a & b)) for a, b in zip(dev_set, pub_set)]

    # Market crowding: cohort releases in the 30 days before this game (dates only, no labels)
    dates = f["release_date"].values.astype("datetime64[D]")
    f["releases_prev_30d"] = (np.searchsorted(dates, dates, side="left")
                              - np.searchsorted(dates, dates - np.timedelta64(30, "D"), side="left"))

    # Lists for Person 3's fold-safe track-record transformer
    f["developers"] = d["Developers"]
    f["publishers"] = d["Publishers"]

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    is_dev = f["year"].between(*DEV_YEARS)
    f[is_dev].to_parquet(out / "dev.parquet", index=False)
    f[~is_dev].drop(columns=["success", "owners_low"]).to_parquet(out / "test_features.parquet", index=False)
    f.loc[~is_dev, ["appID", "success"]].to_parquet(out / "test_labels_LOCKED.parquet", index=False)

    feat_cols = [c for c in f.columns if c not in ["appID", "name", "release_date", "success", "owners_low",
                                                    "developers", "publishers"]]
    dev = f[is_dev]
    dic = pd.DataFrame({"feature": feat_cols, "dtype": [str(f[c].dtype) for c in feat_cols],
                        "missing_dev": [int(dev[c].isna().sum()) for c in feat_cols],
                        "mean_dev": [round(float(dev[c].mean()), 3) for c in feat_cols]})
    Path("results").mkdir(exist_ok=True)
    dic.to_csv("results/feature_dictionary.csv", index=False)
    pd.set_option("display.width", 200)
    print(dic.to_string(index=False))
    print(f"\ndev.parquet: {is_dev.sum():,} rows x {f.shape[1]} cols | "
          f"test_features.parquet: {(~is_dev).sum():,} rows (labels stored separately, LOCKED)")
    print(f"Feature columns: {len(feat_cols)}")


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 2
    main(a[0] or "data/cache/clean.parquet", a[1] or "data/processed")
