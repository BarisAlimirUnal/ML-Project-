"""Step 3 (Person 2): leakage and privacy audit of every raw column.

Usage: python column_audit.py [data/games.csv] [data/cache/cohort.parquet]
Writes results/column_audit.csv. Every raw column must have a decision, or the script fails.
"""
import sys
from pathlib import Path
import pandas as pd

POST = "Post-release outcome: only known after launch (leakage)"
AUDIT = {
    # column: (decision, category, reason)
    "AppID": ("keep", "identifier", "Row key only; never a model input"),
    "Name": ("keep", "identifier", "Used for non-game flagging/inspection only; never a model input"),
    "Release date": ("keep", "launch-day", "Source of year/month/weekday and the temporal split"),
    "Estimated owners": ("keep", "target", "SteamSpy bracket; defines the target, then removed from features"),
    "Peak CCU": ("drop", "leakage", POST),
    "Required age": ("keep", "launch-day", "Store age rating set by the developer"),
    "Price": ("keep", "launch-day*", "Current price at scrape time (may include an active sale)"),
    "Discount": ("drop-as-feature", "leakage", "Active sale at scrape time; used only to check base price"),
    "Initial price": ("drop-as-feature", "launch-day*", "Only filled for ~7% of rows; used only to check base price"),
    "Discount percent": ("drop-as-feature", "leakage", "Active sale at scrape time; only filled for ~7% of rows"),
    "DLC count": ("drop", "leakage", "DLC is released after the base game"),
    "About the game": ("drop", "free text", "Free text, outside course scope (no NLP)"),
    "Supported languages": ("keep", "launch-day*", "Localization scope -> language count"),
    "Full audio languages": ("keep", "launch-day*", "Voiced localization -> audio language count"),
    "Reviews": ("drop", "leakage", "Press quotes added after release; free text"),
    "Header image": ("drop", "URL", "Image URL, no signal without image models"),
    "Website": ("drop", "privacy/contact", "Contact field, not published"),
    "Support url": ("drop", "privacy/contact", "Contact field, not published"),
    "Support email": ("drop", "privacy/contact", "Contact field (can be a personal e-mail)"),
    "Windows": ("keep", "launch-day*", "Platform flag"),
    "Mac": ("keep", "launch-day*", "Platform flag"),
    "Linux": ("keep", "launch-day*", "Platform flag"),
    "Metacritic score": ("drop", "leakage", POST),
    "Metacritic url": ("drop", "leakage", "Exists only if reviewed after launch"),
    "User score": ("drop", "leakage", POST),
    "Positive": ("drop", "leakage", POST + "; review count is a direct proxy for owners"),
    "Negative": ("drop", "leakage", POST + "; review count is a direct proxy for owners"),
    "Score rank": ("drop", "leakage", POST),
    "Achievements": ("keep", "launch-day*", "Achievement count; can be added after launch (scrape-time caveat)"),
    "Recommendations": ("drop", "leakage", POST + "; direct proxy for owners"),
    "Notes": ("drop", "free text", "Content notes, free text"),
    "Average playtime forever": ("drop", "leakage", POST),
    "Average playtime two weeks": ("drop", "leakage", POST),
    "Median playtime forever": ("drop", "leakage", POST),
    "Median playtime two weeks": ("drop", "leakage", POST),
    "Developers": ("keep", "launch-day", "Studio entities; used for self-published flag and fold-safe history (Person 3)"),
    "Publishers": ("keep", "launch-day", "Studio entities; used for self-published flag and fold-safe history (Person 3)"),
    "Categories": ("keep", "launch-day*", "Store features (single-player, co-op, ...) -> flags"),
    "Genres": ("keep", "launch-day*", "Developer-chosen genres -> flags"),
    "Tags": ("drop", "leakage", "Community-voted after release; tag volume grows with player count"),
    "Screenshots": ("keep", "launch-day*", "Reduced to a count; URLs not stored"),
    "Movies": ("drop", "sparse", "Checked below: mostly empty in this scrape"),
    "Content descriptors": ("drop", "free text", "Free text content warnings"),
    "Last updated": ("drop", "scrape metadata", "Scrape timestamp, not a game property"),
    "Uses AI": ("drop", "launch-day*", "Steam AI disclosure only exists since Jan 2024; meaningless for 2016-2023 games"),
    "AI disclosure": ("drop", "free text", "Free text, same time problem as Uses AI"),
}


def main(csv_path: str, cohort_path: str) -> None:
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    missing = [c for c in header if c not in AUDIT]
    assert not missing, f"Columns without an audit decision: {missing}"

    audit = pd.DataFrame([(c, *AUDIT[c]) for c in header], columns=["column", "decision", "category", "reason"])
    print(audit.groupby(["decision", "category"]).size().to_string(), "\n")

    # Emptiness checks on the cohort (from step 2)
    d = pd.read_parquet(cohort_path)
    tags_filled = d["Tags"].fillna("").astype(str).str.strip().ne("").mean()
    movies_filled = (d["n_movies"] > 0).mean()
    print(f"Cohort rows: {len(d):,}")
    print(f"Tags filled:   {tags_filled:.1%} of cohort")
    print(f"Movies filled: {movies_filled:.1%} of cohort")
    for c in ["Developers", "Publishers"]:
        print(f"{c} empty: {d[c].fillna('').astype(str).str.strip().eq('').sum():,}")

    Path("results").mkdir(exist_ok=True)
    audit.to_csv("results/column_audit.csv", index=False)
    print("\nSaved results/column_audit.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/games.csv",
         sys.argv[2] if len(sys.argv) > 2 else "data/cache/cohort.parquet")
