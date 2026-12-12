import sys
from pathlib import Path
import pandas as pd

KEEP = [
    "AppID", "Name", "Release date", "Estimated owners",
    "Price", "Discount", "Initial price", "Discount percent",
    "Supported languages", "Full audio languages",
    "Windows", "Mac", "Linux", "Required age", "Achievements",
    "Developers", "Publishers", "Categories", "Genres",
    "Tags", "Screenshots", "Movies",
    "Uses AI",
]

def count_urls(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.strip()
    return s.apply(lambda x: 0 if x == "" else len(x.split(",")))

def main(csv_path: str, out_dir: str) -> None:
    raw_header = pd.read_csv(csv_path, nrows=0)
    df = pd.read_csv(csv_path, usecols=KEEP, low_memory=False)
    print(f"Raw table:  {len(df):,} rows x {raw_header.shape[1]} columns")
    print(f"Kept:       {df.shape[1]} columns -> dropped {raw_header.shape[1] - df.shape[1]}")
    print("Dropped columns:", [c for c in raw_header.columns if c not in KEEP])

    df["n_screenshots"] = count_urls(df.pop("Screenshots"))
    df["n_movies"] = count_urls(df.pop("Movies"))

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "games_slim.parquet", index=False)
    print(f"Cached:     {out / 'games_slim.parquet'}  ({len(df):,} rows x {df.shape[1]} cols)")

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/games.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/cache"
    main(csv_path, out_dir)
