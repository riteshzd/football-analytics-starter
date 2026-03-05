"""
StatsBomb open data exploration for xG modeling.
Fetches shot events across all available La Liga seasons and inspects the data structure.
Run: ../.venv/bin/python 01_explore_data.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from statsbombpy import sb

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

# ── 1. Available competitions ─────────────────────────────────────────────────
comps = sb.competitions()
print("=== Competitions (sample) ===")
print(comps[["competition_id", "competition_name", "season_id", "season_name"]].head(20))

# ── 2. Pick a competition: La Liga (all seasons available) ────────────────────
LA_LIGA_ID = 11
la_liga_seasons = comps[comps["competition_id"] == LA_LIGA_ID][["season_id", "season_name"]]
print(f"\n=== La Liga seasons ({len(la_liga_seasons)} available) ===")
print(la_liga_seasons.to_string(index=False))

# ── 3. Fetch matches for one season as a sanity check ────────────────────────
SAMPLE_SEASON_ID = 27  # 2015/2016
matches = sb.matches(competition_id=LA_LIGA_ID, season_id=SAMPLE_SEASON_ID)
print(f"\n=== Matches — La Liga 2015/16: {len(matches)} matches ===")
print(matches[["match_id", "match_date", "home_team", "away_team", "home_score", "away_score"]].head(10))

# ── 4. Fetch events for one match and extract shots ──────────────────────────
sample_match_id = int(matches["match_id"].iloc[0])
print(f"\n=== Events for match {sample_match_id} ===")
events = sb.events(match_id=sample_match_id)
print(f"Total events: {len(events)}")
print(f"Event types: {sorted(events['type'].unique())}\n")

shots = events[events["type"] == "Shot"].copy()
print(f"Shots in this match: {len(shots)}")

# ── 5. Inspect shot columns relevant to xG ───────────────────────────────────
shot_cols = [
    "id", "minute", "second", "team", "player",
    "location", "under_pressure",
    "shot_statsbomb_xg", "shot_outcome", "shot_technique",
    "shot_body_part", "shot_type",
]
available = [c for c in shot_cols if c in shots.columns]
print(f"\n=== Shot data (key columns) ===")
print(shots[available].head(10))

# ── 6. Quick summary ─────────────────────────────────────────────────────────
print("\n=== Shot outcomes distribution ===")
print(shots["shot_outcome"].value_counts())

print("\n=== StatsBomb xG summary ===")
print(shots["shot_statsbomb_xg"].describe())
