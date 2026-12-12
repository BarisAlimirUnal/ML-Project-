"""Step 2 (Person 2): apply the cohort filters one at a time and print the funnel.

Usage: python funnel.py [data/cache/games_slim.parquet] [data/cache]
Writes data/cache/cohort.parquet (paid Indie games, 2016-2024, owner estimate present)
and results/funnel.csv.
"""
import sys
from pathlib import Path
import pandas as pd

NON_GAME_GENRES = {"Utilities", "Audio Production", "Video Production", "Animation & Modeling",
                   "Design & Illustration", "Photo Editing", "Software Training", "Web Publishing",
                   "Game Development", "Education", "Accounting"}
NON_GAME_NAME = r"\b(?:soundtrack|ost|demo|playtest|artbook|art book|wallpaper)s?\b"


def split_list(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).apply(lambda x: [t.strip() for t in x.split(",") if t.strip()])


def main(in_path: str, out_dir: str) -> None:
    df = pd.read_parquet(in_path)
    df["release_date"] = pd.to_datetime(df["Release date"], format="mixed", errors="coerce")
    df["year"] = df["release_date"].dt.year
    genres = split_list(df["Genres"])

    rows = [("Raw table", len(df))]
    steps = [
        ("Paid (Price > 0)", lambda d: d["Price"] > 0),
        ('"Indie" in Genres', lambda d: genres.loc[d.index].apply(lambda g: "Indie" in g)),
        ("Released 2016-2024", lambda d: d["year"].between(2016, 2024)),
        ('Owner estimate known (drop "0 - 0")', lambda d: d["Estimated owners"] != "0 - 0"),
    ]
    d = df
    for label, cond in steps:
        d = d[cond(d)]
        rows.append((label, len(d)))

    funnel = pd.DataFrame(rows, columns=["step", "rows_remaining"])
    funnel["removed"] = (-funnel["rows_remaining"].diff()).fillna(0).astype(int)
    print(funnel.to_string(index=False))

    # Flag (not drop) likely non-games so the team can decide in step 5
    g = genres.loc[d.index]
    by_genre = g.apply(lambda x: bool(NON_GAME_GENRES & set(x)))
    by_name = d["Name"].fillna("").str.contains(NON_GAME_NAME, case=False, regex=True)
    d = d.assign(nongame_genre=by_genre, nongame_name=by_name)
    print(f"\nPossible non-games in cohort: genre={by_genre.sum()}, name={by_name.sum()}, "
          f"either={(by_genre | by_name).sum()}")
    print("Examples (name match):", d.loc[by_name, "Name"].head(10).tolist())
    print("Examples (genre match):", d.loc[by_genre & ~by_name, "Name"].head(10).tolist())

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "cohort.parquet", index=False)
    Path("results").mkdir(exist_ok=True)
    funnel.to_csv("results/funnel.csv", index=False)
    print(f"\nSaved {out / 'cohort.parquet'} ({len(d):,} rows) and results/funnel.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/cache/games_slim.parquet",
         sys.argv[2] if len(sys.argv) > 2 else "data/cache")
