"""
Team Shot Map — Week 1 deliverable.

Visualises WHERE a team took shots, HOW dangerous each was (StatsBomb xG),
and WHAT the outcome was, for a full season of data.

Usage:
    python 02_team_shot_map.py                           # interactive prompts
    python 02_team_shot_map.py "Barcelona" 11 27         # team / competition_id / season_id
    python 02_team_shot_map.py "Barcelona" 11 2015/2016  # season by name also accepted

Run: ../.venv/bin/python 02_team_shot_map.py "Barcelona" 11 27
"""

import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mplsoccer import Pitch
from statsbombpy import sb

# ── Colour scheme ─────────────────────────────────────────────────────────────
OUTCOME_COLORS = {
    "Goal":    "#e41a1c",   # red
    "Saved":   "#3a86ff",   # blue
    "Blocked": "#ff9f1c",   # orange
    "Off T":   "#adb5bd",   # grey
    "Wayward": "#ced4da",   # light grey
    "Post":    "#9b5de5",   # purple
}
DEFAULT_COLOR = "#adb5bd"


# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch_competitions() -> pd.DataFrame:
    comps = sb.competitions()
    return comps[["competition_id", "competition_name", "season_id", "season_name"]].copy()


def resolve_season_id(comps: pd.DataFrame, competition_id: int, season_arg: str) -> int:
    """Accept season_id as integer string or season_name (e.g. '2015/2016')."""
    try:
        return int(season_arg)
    except ValueError:
        pass
    # Try matching by season_name
    mask = (
        (comps["competition_id"] == competition_id) &
        (comps["season_name"].str.strip() == season_arg.strip())
    )
    matches = comps[mask]
    if matches.empty:
        print(f"ERROR: Could not find season '{season_arg}' for competition {competition_id}.")
        print("Available seasons:")
        avail = comps[comps["competition_id"] == competition_id][["season_id", "season_name"]]
        print(avail.to_string(index=False))
        sys.exit(1)
    return int(matches["season_id"].iloc[0])


def interactive_select(comps: pd.DataFrame) -> tuple[str, int, int]:
    """Prompt user to pick competition, season, and team name."""
    print("\n=== Available competitions ===")
    unique_comps = (
        comps[["competition_id", "competition_name"]]
        .drop_duplicates()
        .sort_values("competition_id")
    )
    print(unique_comps.to_string(index=False))

    competition_id = int(input("\nEnter competition_id: ").strip())

    seasons = comps[comps["competition_id"] == competition_id][["season_id", "season_name"]]
    if seasons.empty:
        print(f"No seasons found for competition_id={competition_id}.")
        sys.exit(1)
    print(f"\n=== Available seasons ===")
    print(seasons.to_string(index=False))

    season_id = int(input("Enter season_id: ").strip())
    team_name = input("Enter team name (case-insensitive): ").strip()

    return team_name, competition_id, season_id


def fetch_shots(competition_id: int, season_id: int, team_name: str) -> pd.DataFrame:
    """Load all match events for the season and return shots for team_name."""
    print(f"\nFetching matches for competition={competition_id}, season={season_id}...")
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    if matches is None or matches.empty:
        print("ERROR: No matches returned. Check competition_id / season_id.")
        sys.exit(1)

    # Quick team name validation against match data
    all_teams = set(matches["home_team"].tolist() + matches["away_team"].tolist())
    matched_team = next(
        (t for t in all_teams if t.lower() == team_name.lower()), None
    )
    if matched_team is None:
        print(f"\nTeam '{team_name}' not found. Teams in this competition/season:")
        for t in sorted(all_teams):
            print(f"  {t}")
        sys.exit(1)
    team_name_exact = matched_team  # use the exact casing from the data

    # Filter to only this team's matches to reduce API calls
    team_matches = matches[
        (matches["home_team"] == team_name_exact) |
        (matches["away_team"] == team_name_exact)
    ]
    match_ids = team_matches["match_id"].tolist()
    print(f"Found {len(match_ids)} matches for '{team_name_exact}'. Loading events...")

    all_shots = []
    for i, match_id in enumerate(match_ids, 1):
        if i % 10 == 0 or i == len(match_ids):
            print(f"  {i}/{len(match_ids)} matches loaded...", end="\r")
        events = sb.events(match_id=int(match_id))
        shots = events[
            (events["type"] == "Shot") &
            (events["team"] == team_name_exact)
        ]
        if not shots.empty:
            all_shots.append(shots)

    print()  # newline after progress
    if not all_shots:
        print(f"No shots found for '{team_name_exact}'.")
        sys.exit(1)

    return pd.concat(all_shots, ignore_index=True)


def parse_locations(shots: pd.DataFrame) -> pd.DataFrame:
    """Expand location list [x, y] into float columns."""
    shots = shots.copy()
    shots["x"] = shots["location"].apply(
        lambda loc: float(loc[0]) if isinstance(loc, (list, tuple)) and len(loc) >= 2 else float("nan")
    )
    shots["y"] = shots["location"].apply(
        lambda loc: float(loc[1]) if isinstance(loc, (list, tuple)) and len(loc) >= 2 else float("nan")
    )
    return shots.dropna(subset=["x", "y"])


def build_shot_map(shots: pd.DataFrame, team_name: str, season_label: str, output_path: str) -> None:
    """Render and save the shot map."""
    pitch = Pitch(pitch_type="statsbomb", half=True, pitch_color="#1a1a2e", line_color="#ffffff")
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor("#1a1a2e")

    # Map outcome → colour; normalise StatsBomb outcome names
    def outcome_color(outcome: str) -> str:
        for key in OUTCOME_COLORS:
            if outcome and key.lower() in outcome.lower():
                return OUTCOME_COLORS[key]
        return DEFAULT_COLOR

    shots["color"] = shots["shot_outcome"].apply(outcome_color)
    # Marker size proportional to xG (min visible size = 50)
    shots["size"] = shots["shot_statsbomb_xg"].fillna(0.05).clip(lower=0.01) * 900 + 50

    # Non-goal shots first (lower z-order)
    non_goals = shots[shots["shot_outcome"] != "Goal"]
    goals = shots[shots["shot_outcome"] == "Goal"]

    pitch.scatter(
        non_goals["x"], non_goals["y"],
        s=non_goals["size"],
        c=non_goals["color"],
        alpha=0.7,
        edgecolors="white", linewidths=0.4,
        ax=ax, zorder=3,
    )
    # Goals on top
    pitch.scatter(
        goals["x"], goals["y"],
        s=goals["size"] * 1.4,
        c=goals["color"],
        alpha=1.0,
        edgecolors="white", linewidths=0.8,
        marker="*",
        ax=ax, zorder=4,
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=color, label=outcome)
        for outcome, color in OUTCOME_COLORS.items()
    ]
    # Size legend
    for xg_val, label in [(0.05, "xG 0.05"), (0.15, "xG 0.15"), (0.40, "xG 0.40")]:
        size = xg_val * 900 + 50
        legend_handles.append(
            plt.scatter([], [], s=size, c="white", alpha=0.7,
                        edgecolors="grey", linewidths=0.4, label=label)
        )

    ax.legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=9,
        framealpha=0.3,
        facecolor="#1a1a2e",
        edgecolor="white",
        labelcolor="white",
        ncol=2,
    )

    # ── Title ─────────────────────────────────────────────────────────────────
    total = len(shots)
    n_goals = len(goals)
    total_xg = shots["shot_statsbomb_xg"].sum()
    xg_per_shot = total_xg / total if total else 0
    conversion = n_goals / total * 100 if total else 0

    title = (
        f"{team_name}  —  Shot Map  {season_label}\n"
        f"Shots: {total}  |  xG: {total_xg:.2f}  |  Goals: {n_goals}  "
        f"|  Conversion: {conversion:.1f}%  |  xG/Shot: {xg_per_shot:.3f}"
    )
    ax.set_title(title, color="white", fontsize=13, pad=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nShot map saved → {output_path}")
    plt.close(fig)


def print_summary(shots: pd.DataFrame, team_name: str, season_label: str) -> None:
    """Print summary statistics to console."""
    total = len(shots)
    n_goals = int((shots["shot_outcome"] == "Goal").sum())
    total_xg = shots["shot_statsbomb_xg"].sum()
    xg_conversion = total_xg / n_goals if n_goals else float("inf")
    conversion_pct = n_goals / total * 100 if total else 0

    print("\n" + "=" * 60)
    print(f"  Team: {team_name}  |  Season: {season_label}")
    print("=" * 60)
    print(f"  Total shots  : {total}")
    print(f"  Goals        : {n_goals}  ({conversion_pct:.1f}% conversion)")
    print(f"  Total xG     : {total_xg:.2f}")
    print(f"  xG per shot  : {total_xg / total:.3f}" if total else "  xG per shot  : —")
    print(f"  xG/Goals     : {total_xg:.2f}/{n_goals} = {xg_conversion:.2f}" if n_goals else f"  xG/Goals     : {total_xg:.2f}/0")
    print()

    # Outcome breakdown
    print("  Outcome breakdown:")
    for outcome, count in shots["shot_outcome"].value_counts().items():
        print(f"    {outcome:<12} {count:>4}  ({count/total*100:.1f}%)")
    print()

    # Top shooters
    top = shots["player"].value_counts().head(5)
    top_str = ", ".join(f"{p} ({n})" for p, n in top.items())
    print(f"  Top shooters : {top_str}")
    print("=" * 60)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    comps = fetch_competitions()

    if len(sys.argv) >= 4:
        team_name = sys.argv[1]
        competition_id = int(sys.argv[2])
        season_id = resolve_season_id(comps, competition_id, sys.argv[3])
    elif len(sys.argv) == 1:
        team_name, competition_id, season_id = interactive_select(comps)
    else:
        print("Usage:")
        print("  python 02_team_shot_map.py")
        print('  python 02_team_shot_map.py "Barcelona" 11 27')
        print('  python 02_team_shot_map.py "Barcelona" 11 "2015/2016"')
        sys.exit(1)

    # Resolve season label for display
    season_row = comps[
        (comps["competition_id"] == competition_id) &
        (comps["season_id"] == season_id)
    ]
    season_label = season_row["season_name"].iloc[0] if not season_row.empty else str(season_id)

    shots_raw = fetch_shots(competition_id, season_id, team_name)

    keep_cols = [
        c for c in [
            "location", "shot_statsbomb_xg", "shot_outcome", "shot_body_part",
            "shot_type", "player", "minute", "match_id",
        ] if c in shots_raw.columns
    ]
    shots = parse_locations(shots_raw[keep_cols])

    print_summary(shots, team_name, season_label)

    safe_team = team_name.replace(" ", "_")
    output_path = f"xG-prediction/{safe_team}_shot_map_{season_id}.png"
    build_shot_map(shots, team_name, season_label, output_path)


if __name__ == "__main__":
    main()
