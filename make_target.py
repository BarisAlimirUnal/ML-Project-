"""Step 4 (Person 2): parse the release date, derive time fields, define the target.

Usage: python make_target.py [data/cache/cohort.parquet] [data/cache]
success = 1 if the lower bound of "Estimated owners" >= 20,000, else 0.
Test labels (2023-2024) are NOT summarised here: the test set stays locked.
"""
import sys
from pathlib import Path
import pandas as pd

THRESHOLD = 20_000
DEV_YEARS, TEST_YEARS = (2016, 2022), (2023, 2024)


def main(in_path: str, out_dir: str) -> None:
    d = pd.read_parquet(in_path)
    d["release_date"] = pd.to_datetime(d["Release date"], format="mixed", errors="coerce")
    assert d["release_date"].notna().all(), "Unparsed release dates"
    d["year"] = d["release_date"].dt.year
    d["month"] = d["release_date"].dt.month
    d["weekday"] = d["release_date"].dt.dayofweek  # 0 = Monday

    bounds = d["Estimated owners"].str.extract(r"^\s*(\d+)\s*-\s*(\d+)\s*$").astype("Int64")
    assert bounds.notna().all().all(), "Unparseable owner brackets"
    d["owners_low"], d["owners_high"] = bounds[0], bounds[1]
    d["success"] = (d["owners_low"] >= THRESHOLD).astype(int)

    dev = d[d["year"].between(*DEV_YEARS)]
    test = d[d["year"].between(*TEST_YEARS)]
    print("Owner brackets, development set only:")
    print(dev["Estimated owners"].value_counts().to_string(), "\n")
    print("Development set (2016-2022) class balance by year:")
    per_year = dev.groupby("year")["success"].agg(n="size", positives="sum", rate="mean")
    per_year["rate"] = (per_year["rate"] * 100).round(1)
    print(per_year.to_string())
    print(f"\nDevelopment: {len(dev):,} games, {dev['success'].sum():,} positive "
          f"({dev['success'].mean():.1%})")
    print(f"Test (2023-2024, locked): {len(test):,} games  -- labels not inspected")

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "labeled.parquet", index=False)
    Path("results").mkdir(exist_ok=True)
    per_year.to_csv("results/class_balance_dev.csv")
    print(f"\nSaved {out / 'labeled.parquet'} and results/class_balance_dev.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/cache/cohort.parquet",
         sys.argv[2] if len(sys.argv) > 2 else "data/cache")
