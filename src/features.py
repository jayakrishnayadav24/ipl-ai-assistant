"""
features.py
All feature engineering logic lives here.
Imported by both train.py and app.py — single source of truth.
"""
import pandas as pd
import numpy as np

TEAM_NAME_MAP = {
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
    "Delhi Daredevils":            "Delhi Capitals",
    "Kings XI Punjab":             "Punjab Kings",
    "Rising Pune Supergiant":      "Rising Pune Supergiants",
}


def normalize_teams(df: pd.DataFrame) -> pd.DataFrame:
    team_cols = [c for c in df.columns if "team" in c.lower() or "winner" in c.lower()]
    for col in team_cols:
        df[col] = df[col].replace(TEAM_NAME_MAP)
    return df


def normalize_team_name(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


# ── Per-match rate functions (vectorized) ─────────────────────────────────────

def _h2h_win_rate(matches: pd.DataFrame, team1: str, team2: str, before_date) -> float:
    past = matches[
        (matches["date"] < before_date) &
        (
            ((matches["batting_team"] == team1) & (matches["bowling_team"] == team2)) |
            ((matches["batting_team"] == team2) & (matches["bowling_team"] == team1))
        )
    ]
    if past.empty:
        return 0.5
    return (past["winner"] == team1).sum() / len(past)


def _overall_win_rate(matches: pd.DataFrame, team: str, before_date) -> float:
    past = matches[
        (matches["date"] < before_date) &
        ((matches["batting_team"] == team) | (matches["bowling_team"] == team))
    ]
    if past.empty:
        return 0.5
    return (past["winner"] == team).sum() / len(past)


def _venue_win_rate(matches: pd.DataFrame, team: str, venue: str, before_date) -> float:
    past = matches[
        (matches["date"] < before_date) &
        (matches["venue"] == venue) &
        ((matches["batting_team"] == team) | (matches["bowling_team"] == team))
    ]
    if past.empty:
        return 0.5
    return (past["winner"] == team).sum() / len(past)


def _rolling_win_rate(matches: pd.DataFrame, team: str, before_date, n: int = 5) -> float:
    past = matches[
        (matches["date"] < before_date) &
        ((matches["batting_team"] == team) | (matches["bowling_team"] == team))
    ].tail(n)
    if past.empty:
        return 0.5
    return (past["winner"] == team).sum() / len(past)


# ── Main feature engineering ──────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build pre-match features from raw IPL dataframe.
    Uses innings=1 rows (one per match), sorted by date.
    All rates are computed using only past matches (no leakage).
    """
    matches = df[df["innings"] == 1].copy().reset_index(drop=True)
    matches = matches.sort_values("date").reset_index(drop=True)

    print("  Engineering features (this takes a moment)...")

    # Pre-group by team for faster repeated lookups
    rows = []
    for _, row in matches.iterrows():
        t1     = row["batting_team"]
        t2     = row["bowling_team"]
        date   = row["date"]
        venue  = row["venue"]
        season = row["season"]
        toss_w = row.get("toss_winner", np.nan)
        toss_d = row.get("toss_decision", np.nan)
        winner = row["winner"]

        if pd.isna(winner):
            continue

        rows.append({
            "match_id":            int(row["match_id"]) if "match_id" in row.index else None,
            "team1":               t1,
            "team2":               t2,
            "venue":               venue,
            "season":              season,
            "toss_winner_is_team1": 1 if toss_w == t1 else 0,
            "toss_decision":       toss_d if pd.notna(toss_d) else "unknown",
            "h2h_win_rate_t1":     _h2h_win_rate(matches, t1, t2, date),
            "overall_win_rate_t1": _overall_win_rate(matches, t1, date),
            "overall_win_rate_t2": _overall_win_rate(matches, t2, date),
            "venue_win_rate_t1":   _venue_win_rate(matches, t1, venue, date),
            "venue_win_rate_t2":   _venue_win_rate(matches, t2, venue, date),
            "rolling_win_rate_t1": _rolling_win_rate(matches, t1, date),
            "rolling_win_rate_t2": _rolling_win_rate(matches, t2, date),
            "winner":              winner,
            "date":                date,
        })

    return pd.DataFrame(rows)


# ── Runtime feature lookup (used by app.py at prediction time) ────────────────

HISTORY_COLS = [
    "match_id", "team1", "team2", "venue", "date", "winner",
    "h2h_win_rate_t1", "overall_win_rate_t1", "overall_win_rate_t2",
    "venue_win_rate_t1", "venue_win_rate_t2",
    "rolling_win_rate_t1", "rolling_win_rate_t2",
]


def compute_prediction_features(batting: str, bowling: str, history_df: pd.DataFrame) -> dict:
    """
    Look up real historical win rates for a batting vs bowling matchup.
    Falls back to 0.5 if no history exists.
    Used by app.py predict_winner() instead of hardcoded 0.5 defaults.
    """
    batting = normalize_team_name(batting)
    bowling = normalize_team_name(bowling)

    mask = (
        ((history_df["team1"] == batting) & (history_df["team2"] == bowling)) |
        ((history_df["team1"] == bowling) & (history_df["team2"] == batting))
    )
    past = history_df[mask]

    if past.empty:
        return {
            "h2h_win_rate_t1":     0.5,
            "overall_win_rate_t1": 0.5,
            "overall_win_rate_t2": 0.5,
            "venue_win_rate_t1":   0.5,
            "venue_win_rate_t2":   0.5,
            "rolling_win_rate_t1": 0.5,
            "rolling_win_rate_t2": 0.5,
        }

    last = past.iloc[-1]
    if last["team1"] == batting:
        return {
            "h2h_win_rate_t1":     last["h2h_win_rate_t1"],
            "overall_win_rate_t1": last["overall_win_rate_t1"],
            "overall_win_rate_t2": last["overall_win_rate_t2"],
            "venue_win_rate_t1":   last["venue_win_rate_t1"],
            "venue_win_rate_t2":   last["venue_win_rate_t2"],
            "rolling_win_rate_t1": last["rolling_win_rate_t1"],
            "rolling_win_rate_t2": last["rolling_win_rate_t2"],
        }
    # teams are swapped in the stored row — flip t1/t2 rates
    return {
        "h2h_win_rate_t1":     1.0 - last["h2h_win_rate_t1"],
        "overall_win_rate_t1": last["overall_win_rate_t2"],
        "overall_win_rate_t2": last["overall_win_rate_t1"],
        "venue_win_rate_t1":   last["venue_win_rate_t2"],
        "venue_win_rate_t2":   last["venue_win_rate_t1"],
        "rolling_win_rate_t1": last["rolling_win_rate_t2"],
        "rolling_win_rate_t2": last["rolling_win_rate_t1"],
    }
