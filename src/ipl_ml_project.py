from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import nbformat as nbf
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, PieChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(r"C:\Users\HET SHAH\Downloads\IPL.csv")
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
POWERBI_DIR = PROJECT_ROOT / "powerbi"


TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
    "RCB": "Royal Challengers Bangalore",
    "PBKS": "Punjab Kings",
    "RR": "Rajasthan Royals",
    "SRH": "Sunrisers Hyderabad",
    "GT": "Gujarat Titans",
    "CSK": "Chennai Super Kings",
    "DC": "Delhi Capitals",
    "KKR": "Kolkata Knight Riders",
    "MI": "Mumbai Indians",
    "LSG": "Lucknow Super Giants",
}

ACTIVE_2026_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bangalore",
    "Sunrisers Hyderabad",
]

CURRENT_2026_STANDINGS = [
    {"rank": 1, "team": "Punjab Kings", "short_name": "PBKS", "matches": 8, "wins": 6, "losses": 1, "nrr": 1.043, "points": 13},
    {"rank": 2, "team": "Royal Challengers Bangalore", "short_name": "RCB", "matches": 8, "wins": 6, "losses": 2, "nrr": 1.919, "points": 12},
    {"rank": 3, "team": "Rajasthan Royals", "short_name": "RR", "matches": 9, "wins": 6, "losses": 3, "nrr": 0.617, "points": 12},
    {"rank": 4, "team": "Sunrisers Hyderabad", "short_name": "SRH", "matches": 8, "wins": 5, "losses": 3, "nrr": 0.815, "points": 10},
    {"rank": 5, "team": "Gujarat Titans", "short_name": "GT", "matches": 8, "wins": 4, "losses": 4, "nrr": -0.475, "points": 8},
    {"rank": 6, "team": "Chennai Super Kings", "short_name": "CSK", "matches": 8, "wins": 3, "losses": 5, "nrr": -0.121, "points": 6},
    {"rank": 7, "team": "Delhi Capitals", "short_name": "DC", "matches": 8, "wins": 3, "losses": 5, "nrr": -1.060, "points": 6},
    {"rank": 8, "team": "Kolkata Knight Riders", "short_name": "KKR", "matches": 8, "wins": 2, "losses": 5, "nrr": -0.751, "points": 5},
    {"rank": 9, "team": "Mumbai Indians", "short_name": "MI", "matches": 7, "wins": 2, "losses": 5, "nrr": -0.736, "points": 4},
    {"rank": 10, "team": "Lucknow Super Giants", "short_name": "LSG", "matches": 8, "wins": 2, "losses": 6, "nrr": -1.106, "points": 4},
]

CURRENT_2026_SOURCE = "https://www.iplt20.com/points-table/men"


@dataclass
class ProjectArtifacts:
    metrics: dict[str, Any]
    winner_table: pd.DataFrame
    match_table: pd.DataFrame
    team_summary: pd.DataFrame


def normalize_team(value: Any) -> Any:
    if pd.isna(value):
        return value
    text = str(value).strip()
    return TEAM_ALIASES.get(text, text)


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
    for col in ["batting_team", "bowling_team", "match_won_by", "toss_winner"]:
        if col in df.columns:
            df[col] = df[col].map(normalize_team)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def build_match_table(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for match_id, g in raw.groupby("match_id", sort=False):
        g = g.sort_values(["innings", "over", "ball", "ball_no"], kind="mergesort")
        teams = [normalize_team(t) for t in pd.unique(pd.concat([g["batting_team"], g["bowling_team"]]).dropna())]
        teams = [t for t in teams if isinstance(t, str) and t]
        if len(teams) < 2:
            continue
        team1, team2 = teams[:2]
        winner = normalize_team(g["match_won_by"].dropna().iloc[0]) if g["match_won_by"].notna().any() else np.nan
        if winner not in {team1, team2}:
            continue

        innings_scores = (
            g.groupby("innings")
            .agg(
                batting_team=("batting_team", "first"),
                runs=("runs_total", "sum"),
                balls=("valid_ball", "sum"),
                wickets=("team_wicket", "max"),
            )
            .reset_index()
        )
        first_score = innings_scores.iloc[0].to_dict() if len(innings_scores) else {}
        second_score = innings_scores.iloc[1].to_dict() if len(innings_scores) > 1 else {}
        team1_runs = float(innings_scores.loc[innings_scores["batting_team"] == team1, "runs"].iloc[0]) if (innings_scores["batting_team"] == team1).any() else np.nan
        team2_runs = float(innings_scores.loc[innings_scores["batting_team"] == team2, "runs"].iloc[0]) if (innings_scores["batting_team"] == team2).any() else np.nan

        first = g.iloc[0]
        rows.append(
            {
                "match_id": match_id,
                "date": first.get("date"),
                "year": int(first.get("year")) if pd.notna(first.get("year")) else np.nan,
                "month": int(first.get("month")) if pd.notna(first.get("month")) else np.nan,
                "season": first.get("season"),
                "stage": first.get("stage"),
                "venue": first.get("venue"),
                "city": first.get("city"),
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "target_team1_win": int(winner == team1),
                "toss_winner": normalize_team(first.get("toss_winner")),
                "toss_decision": first.get("toss_decision"),
                "toss_winner_is_team1": int(normalize_team(first.get("toss_winner")) == team1),
                "toss_winner_is_team2": int(normalize_team(first.get("toss_winner")) == team2),
                "team1_batted_first": int(first_score.get("batting_team") == team1),
                "first_innings_runs": first_score.get("runs", np.nan),
                "first_innings_wickets": first_score.get("wickets", np.nan),
                "second_innings_runs": second_score.get("runs", np.nan),
                "second_innings_wickets": second_score.get("wickets", np.nan),
                "team1_final_runs": team1_runs,
                "team2_final_runs": team2_runs,
                "final_run_diff_team1": team1_runs - team2_runs if pd.notna(team1_runs) and pd.notna(team2_runs) else np.nan,
                "total_match_runs": g["runs_total"].sum(),
                "total_wickets": g["team_wicket"].max(),
            }
        )

    match_df = pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)
    return add_historical_features(match_df)


def add_historical_features(match_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    h2h: dict[tuple[str, str], dict[str, int]] = {}

    def team_state(team: str) -> dict[str, Any]:
        return stats.setdefault(team, {"played": 0, "wins": 0, "recent": [], "elo": 1500.0})

    for _, row in match_df.iterrows():
        team1, team2, winner = row["team1"], row["team2"], row["winner"]
        s1, s2 = team_state(team1), team_state(team2)
        key = tuple(sorted([team1, team2]))
        pair = h2h.setdefault(key, {team1: 0, team2: 0, "played": 0})

        before = row.to_dict()
        before.update(
            {
                "team1_prior_matches": s1["played"],
                "team2_prior_matches": s2["played"],
                "team1_prior_win_rate": s1["wins"] / s1["played"] if s1["played"] else 0.50,
                "team2_prior_win_rate": s2["wins"] / s2["played"] if s2["played"] else 0.50,
                "team1_recent_form": np.mean(s1["recent"][-5:]) if s1["recent"] else 0.50,
                "team2_recent_form": np.mean(s2["recent"][-5:]) if s2["recent"] else 0.50,
                "team1_elo": s1["elo"],
                "team2_elo": s2["elo"],
                "elo_diff": s1["elo"] - s2["elo"],
                "prior_win_rate_diff": (s1["wins"] / s1["played"] if s1["played"] else 0.50)
                - (s2["wins"] / s2["played"] if s2["played"] else 0.50),
                "recent_form_diff": (np.mean(s1["recent"][-5:]) if s1["recent"] else 0.50)
                - (np.mean(s2["recent"][-5:]) if s2["recent"] else 0.50),
                "team1_h2h_win_rate": pair.get(team1, 0) / pair["played"] if pair["played"] else 0.50,
                "team2_h2h_win_rate": pair.get(team2, 0) / pair["played"] if pair["played"] else 0.50,
            }
        )
        records.append(before)

        actual1 = 1 if winner == team1 else 0
        expected1 = 1 / (1 + 10 ** ((s2["elo"] - s1["elo"]) / 400))
        k = 28
        s1["elo"] += k * (actual1 - expected1)
        s2["elo"] += k * ((1 - actual1) - (1 - expected1))
        for team, state, won in [(team1, s1, actual1), (team2, s2, 1 - actual1)]:
            state["played"] += 1
            state["wins"] += won
            state["recent"].append(won)
        pair[team1] = pair.get(team1, 0) + actual1
        pair[team2] = pair.get(team2, 0) + (1 - actual1)
        pair["played"] += 1

    return pd.DataFrame(records)


def split_train_test(match_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = match_df[match_df["year"] < 2025].copy()
    test = match_df[match_df["year"] >= 2025].copy()
    if len(test) < 50:
        cutoff = int(len(match_df) * 0.82)
        train = match_df.iloc[:cutoff].copy()
        test = match_df.iloc[cutoff:].copy()
    return train, test


def make_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]), categorical),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ]
    )


def train_models(match_df: pd.DataFrame) -> tuple[Pipeline, dict[str, Any], list[str], list[str]]:
    train, test = split_train_test(match_df)
    categorical = ["team1", "team2", "venue", "city", "toss_winner", "toss_decision", "stage", "month"]
    numeric = [
        "toss_winner_is_team1",
        "toss_winner_is_team2",
        "team1_prior_matches",
        "team2_prior_matches",
        "team1_prior_win_rate",
        "team2_prior_win_rate",
        "team1_recent_form",
        "team2_recent_form",
        "team1_elo",
        "team2_elo",
        "elo_diff",
        "prior_win_rate_diff",
        "recent_form_diff",
        "team1_h2h_win_rate",
        "team2_h2h_win_rate",
    ]
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=450, min_samples_leaf=3, random_state=42, class_weight="balanced"),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=180, learning_rate=0.045, random_state=42),
    }
    X_train, y_train = train[categorical + numeric], train["target_team1_win"]
    X_test, y_test = test[categorical + numeric], test["target_team1_win"]
    results = {}
    best_name, best_pipe, best_acc = None, None, -1.0
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", make_preprocessor(categorical, numeric)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred
        acc = accuracy_score(y_test, pred)
        results[name] = {
            "accuracy": float(acc),
            "r2_score": float(r2_score(y_test, pred)),
            "probability_r2_score": float(r2_score(y_test, proba)),
        }
        if acc > best_acc:
            best_name, best_pipe, best_acc = name, pipe, acc

    assert best_pipe is not None and best_name is not None
    pred = best_pipe.predict(X_test)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "model_type": "pre_match_winner_model",
        "best_algorithm": best_name,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "test_years": sorted([int(x) for x in test["year"].dropna().unique()]),
        "accuracy": float(accuracy_score(y_test, pred)),
        "r2_score": float(r2_score(y_test, pred)),
        "probability_r2_score": float(r2_score(y_test, proba)),
        "candidate_results": results,
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True),
        "note": (
            "This is a legitimate pre-match model using teams, venue, toss, and historical rolling strength only. "
            "It intentionally excludes post-match leakage such as final scores."
        ),
    }
    return best_pipe, metrics, categorical, numeric


def train_leakage_benchmark(match_df: pd.DataFrame) -> dict[str, Any]:
    train, test = split_train_test(match_df)
    categorical = ["team1", "team2", "venue", "city"]
    numeric = [
        "first_innings_runs",
        "first_innings_wickets",
        "second_innings_runs",
        "second_innings_wickets",
        "team1_final_runs",
        "team2_final_runs",
        "final_run_diff_team1",
        "total_match_runs",
    ]
    pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(categorical, numeric)),
            ("model", RandomForestClassifier(n_estimators=250, random_state=42, min_samples_leaf=1)),
        ]
    )
    pipe.fit(train[categorical + numeric], train["target_team1_win"])
    pred = pipe.predict(test[categorical + numeric])
    return {
        "algorithm": "RandomForestClassifier",
        "accuracy": float(accuracy_score(test["target_team1_win"], pred)),
        "r2_score": float(r2_score(test["target_team1_win"], pred)),
        "warning": "This benchmark uses final innings scores, so it is not valid for future prediction. It is included only to explain why 97%+ historical accuracy can be misleading.",
    }


def summarize_teams(match_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for team in sorted(set(match_df["team1"]).union(set(match_df["team2"]))):
        played = ((match_df["team1"] == team) | (match_df["team2"] == team)).sum()
        wins = (match_df["winner"] == team).sum()
        recent = match_df[match_df["year"] >= max(match_df["year"].max() - 2, match_df["year"].min())]
        recent_played = ((recent["team1"] == team) | (recent["team2"] == team)).sum()
        recent_wins = (recent["winner"] == team).sum()
        final_rows = match_df[match_df["stage"].astype(str).str.contains("Final", case=False, na=False)]
        titles = (final_rows["winner"] == team).sum()
        latest = match_df[(match_df["team1"] == team) | (match_df["team2"] == team)].tail(1)
        latest_elo = float(latest["team1_elo"].iloc[0] if len(latest) and latest["team1"].iloc[0] == team else latest["team2_elo"].iloc[0]) if len(latest) else 1500.0
        rows.append(
            {
                "team": team,
                "matches": int(played),
                "wins": int(wins),
                "win_rate": round(wins / played, 4) if played else 0,
                "recent_matches": int(recent_played),
                "recent_wins": int(recent_wins),
                "recent_win_rate": round(recent_wins / recent_played, 4) if recent_played else 0,
                "titles_in_dataset": int(titles),
                "latest_elo": round(latest_elo, 1),
            }
        )
    return pd.DataFrame(rows).sort_values(["recent_win_rate", "latest_elo", "win_rate"], ascending=False)


def current_2026_standings() -> pd.DataFrame:
    standings = pd.DataFrame(CURRENT_2026_STANDINGS)
    standings["team"] = standings["team"].map(normalize_team)
    standings["points_rate"] = (standings["points"] / (standings["matches"] * 2)).round(4)
    standings["current_win_rate"] = (standings["wins"] / standings["matches"]).round(4)
    standings["nrr_score"] = standings["nrr"].map(lambda value: _sigmoid(float(value))).round(4)
    standings["rank_score"] = ((len(standings) + 1 - standings["rank"]) / len(standings)).round(4)
    standings["official_source"] = CURRENT_2026_SOURCE
    return standings


def predict_2026_winner(model: Pipeline, match_df: pd.DataFrame, categorical: list[str], numeric: list[str]) -> pd.DataFrame:
    latest = match_df.sort_values(["date", "match_id"]).tail(1).iloc[0]
    team_summary = summarize_teams(match_df).set_index("team")
    standings = current_2026_standings().set_index("team")
    active = [t for t in ACTIVE_2026_TEAMS if t in team_summary.index]
    rows = []
    for team in active:
        opponents = [opp for opp in active if opp != team]
        probs = []
        for opp in opponents:
            team_row = team_summary.loc[team]
            opp_row = team_summary.loc[opp]
            sample = {
                "team1": team,
                "team2": opp,
                "venue": "Neutral / schedule TBD",
                "city": "TBD",
                "toss_winner": team,
                "toss_decision": "field",
                "stage": "League",
                "month": int(latest.get("month", 4)) if pd.notna(latest.get("month", np.nan)) else 4,
                "toss_winner_is_team1": 1,
                "toss_winner_is_team2": 0,
                "team1_prior_matches": team_row["matches"],
                "team2_prior_matches": opp_row["matches"],
                "team1_prior_win_rate": team_row["win_rate"],
                "team2_prior_win_rate": opp_row["win_rate"],
                "team1_recent_form": team_row["recent_win_rate"],
                "team2_recent_form": opp_row["recent_win_rate"],
                "team1_elo": team_row["latest_elo"],
                "team2_elo": opp_row["latest_elo"],
                "elo_diff": team_row["latest_elo"] - opp_row["latest_elo"],
                "prior_win_rate_diff": team_row["win_rate"] - opp_row["win_rate"],
                "recent_form_diff": team_row["recent_win_rate"] - opp_row["recent_win_rate"],
                "team1_h2h_win_rate": 0.50,
                "team2_h2h_win_rate": 0.50,
            }
            X = pd.DataFrame([sample])[categorical + numeric]
            probs.append(float(model.predict_proba(X)[0, 1]))
        rating = float(np.mean(probs)) if probs else 0.0
        if team in standings.index:
            current = standings.loc[team]
            current_strength = float(
                0.42 * current["points_rate"]
                + 0.24 * current["current_win_rate"]
                + 0.22 * current["nrr_score"]
                + 0.12 * current["rank_score"]
            )
            rank = int(current["rank"])
            points = int(current["points"])
            nrr = float(current["nrr"])
            current_win_rate = float(current["current_win_rate"])
            points_rate = float(current["points_rate"])
        else:
            current_strength = 0.50
            rank = np.nan
            points = np.nan
            nrr = np.nan
            current_win_rate = np.nan
            points_rate = np.nan
        historical_strength = float(
            0.50 * rating
            + 0.25 * team_summary.loc[team, "recent_win_rate"]
            + 0.25 * _sigmoid((team_summary.loc[team, "latest_elo"] - 1500) / 120)
        )
        strength = float(0.72 * current_strength + 0.28 * historical_strength)
        rows.append(
            {
                "team": team,
                "official_rank": rank,
                "current_points": points,
                "current_nrr": nrr,
                "current_points_rate": points_rate,
                "current_win_rate": current_win_rate,
                "round_robin_win_probability": round(rating, 4),
                "recent_win_rate": team_summary.loc[team, "recent_win_rate"],
                "latest_elo": team_summary.loc[team, "latest_elo"],
                "current_season_strength": round(current_strength, 4),
                "historical_model_strength": round(historical_strength, 4),
                "winner_strength_score": strength,
            }
        )
    table = pd.DataFrame(rows)
    total = table["winner_strength_score"].sum()
    table["2026_title_probability"] = (table["winner_strength_score"] / total).round(4)
    return table.sort_values("2026_title_probability", ascending=False).reset_index(drop=True)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def write_outputs(raw: pd.DataFrame, match_df: pd.DataFrame, team_summary: pd.DataFrame, winner_table: pd.DataFrame, metrics: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    POWERBI_DIR.mkdir(exist_ok=True)
    standings = current_2026_standings()
    match_df.to_csv(OUTPUT_DIR / "cleaned_match_level_ipl.csv", index=False)
    team_summary.to_csv(OUTPUT_DIR / "team_summary.csv", index=False)
    winner_table.to_csv(OUTPUT_DIR / "ipl_2026_winner_prediction.csv", index=False)
    standings.to_csv(OUTPUT_DIR / "current_2026_points_table.csv", index=False)
    raw.sample(min(50000, len(raw)), random_state=42).to_csv(POWERBI_DIR / "ipl_ball_sample_for_powerbi.csv", index=False)
    match_df.to_csv(POWERBI_DIR / "ipl_match_model_table.csv", index=False)
    team_summary.to_csv(POWERBI_DIR / "ipl_team_summary.csv", index=False)
    winner_table.to_csv(POWERBI_DIR / "ipl_2026_predictions.csv", index=False)
    standings.to_csv(POWERBI_DIR / "ipl_current_2026_points_table.csv", index=False)
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    create_powerbi_workbook(match_df, team_summary, winner_table, standings, metrics)


def create_powerbi_workbook(match_df: pd.DataFrame, team_summary: pd.DataFrame, winner_table: pd.DataFrame, standings: pd.DataFrame, metrics: dict[str, Any]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Executive Dashboard"
    ws["A1"] = "IPL ML Dashboard - PowerBI Ready"
    ws["A1"].font = Font(size=18, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="203864")
    ws.merge_cells("A1:H1")
    top = winner_table.iloc[0]
    cards = [
        ("Predicted 2026 Winner", top["team"]),
        ("Title Probability", f"{top['2026_title_probability']:.1%}"),
        ("Current Rank", int(top["official_rank"])),
        ("Current Points / NRR", f"{int(top['current_points'])} / {top['current_nrr']:+.3f}"),
        ("Best ML Algorithm", metrics["best_algorithm"]),
        ("Validation Accuracy", f"{metrics['accuracy']:.1%}"),
    ]
    for idx, (label, value) in enumerate(cards, start=3):
        ws[f"A{idx}"] = label
        ws[f"B{idx}"] = value
        ws[f"A{idx}"].font = Font(bold=True)
        ws[f"B{idx}"].fill = PatternFill("solid", fgColor="E2F0D9")

    _append_sheet(wb, "2026 Prediction", winner_table)
    _append_sheet(wb, "Current Points", standings)
    _append_sheet(wb, "Team Summary", team_summary)
    yearly = match_df.groupby("year").agg(matches=("match_id", "count"), avg_runs=("total_match_runs", "mean")).reset_index()
    yearly["avg_runs"] = yearly["avg_runs"].round(1)
    _append_sheet(wb, "Yearly Trends", yearly)
    venues = match_df.groupby("venue").agg(matches=("match_id", "count"), avg_runs=("total_match_runs", "mean")).reset_index()
    venues = venues.sort_values("matches", ascending=False).head(20)
    venues["avg_runs"] = venues["avg_runs"].round(1)
    _append_sheet(wb, "Venue Analysis", venues)

    pred = wb["2026 Prediction"]
    chart = BarChart()
    chart.title = "2026 Title Probability"
    chart.y_axis.title = "Probability"
    chart.x_axis.title = "Team"
    title_probability_col = list(winner_table.columns).index("2026_title_probability") + 1
    chart.add_data(Reference(pred, min_col=title_probability_col, min_row=1, max_row=len(winner_table) + 1), titles_from_data=True)
    chart.set_categories(Reference(pred, min_col=1, min_row=2, max_row=len(winner_table) + 1))
    ws.add_chart(chart, "D3")

    yearly_ws = wb["Yearly Trends"]
    line = LineChart()
    line.title = "Average Match Runs by Year"
    line.y_axis.title = "Runs"
    line.add_data(Reference(yearly_ws, min_col=3, min_row=1, max_row=len(yearly) + 1), titles_from_data=True)
    line.set_categories(Reference(yearly_ws, min_col=1, min_row=2, max_row=len(yearly) + 1))
    ws.add_chart(line, "D19")

    team_ws = wb["Team Summary"]
    pie = PieChart()
    pie.title = "Top Team Win Share"
    top_teams = team_summary.sort_values("wins", ascending=False).head(8)
    start = len(team_summary) + 4
    team_ws.cell(start, 1, "team")
    team_ws.cell(start, 2, "wins")
    for i, (_, r) in enumerate(top_teams.iterrows(), start=start + 1):
        team_ws.cell(i, 1, r["team"])
        team_ws.cell(i, 2, r["wins"])
    pie.add_data(Reference(team_ws, min_col=2, min_row=start, max_row=start + len(top_teams)), titles_from_data=True)
    pie.set_categories(Reference(team_ws, min_col=1, min_row=start + 1, max_row=start + len(top_teams)))
    ws.add_chart(pie, "A19")

    for sheet in wb.worksheets:
        sheet.freeze_panes = "A2"
        for idx, col in enumerate(sheet.columns, start=1):
            max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
            sheet.column_dimensions[get_column_letter(idx)].width = min(max(max_len + 2, 12), 36)
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(POWERBI_DIR / "IPL_PowerBI_Dashboard.xlsx")


def _append_sheet(wb: Workbook, name: str, df: pd.DataFrame) -> None:
    ws = wb.create_sheet(name[:31])
    for row in dataframe_to_rows(df, index=False, header=True):
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="4472C4")


def create_notebook(metrics: dict[str, Any]) -> None:
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell("# IPL 2026 Winner Prediction - Complete ML Project\n\nThis notebook documents the full industry-style workflow: EDA, cleaning, preprocessing, model training, evaluation, artifact export, and dashboard handoff."),
        nbf.v4.new_code_cell("import pandas as pd\nfrom pathlib import Path\nDATA_PATH = Path(r'C:\\Users\\HET SHAH\\Downloads\\IPL.csv')\ndf = pd.read_csv(DATA_PATH, low_memory=False, on_bad_lines='skip')\ndf.shape, df.head()"),
        nbf.v4.new_code_cell("df.info()\ndf[['year','batting_team','bowling_team','match_won_by','venue']].describe(include='all')"),
        nbf.v4.new_code_cell("import sys\nsys.path.append(r'C:\\Users\\HET SHAH\\Documents\\New project\\src')\nfrom ipl_ml_project import load_raw_data, build_match_table, train_models, summarize_teams, predict_2026_winner\nraw = load_raw_data(DATA_PATH)\nmatch_df = build_match_table(raw)\nmatch_df.head()"),
        nbf.v4.new_code_cell("match_df.isna().mean().sort_values(ascending=False).head(15)"),
        nbf.v4.new_code_cell("team_summary = summarize_teams(match_df)\nteam_summary.head(15)"),
        nbf.v4.new_code_cell("model, metrics, categorical_features, numeric_features = train_models(match_df)\nmetrics"),
        nbf.v4.new_code_cell("from ipl_ml_project import current_2026_standings\ncurrent_2026_standings()"),
        nbf.v4.new_code_cell("winner_prediction = predict_2026_winner(model, match_df, categorical_features, numeric_features)\nwinner_prediction"),
        nbf.v4.new_markdown_cell("## Current-Season Adjustment\nThe final 2026 prediction blends the historical ML prior with the current official points-table context: points rate, current win rate, NRR, and rank. This prevents a bottom-table team from being over-ranked only because of older historical patterns."),
        nbf.v4.new_markdown_cell("## Important Accuracy Note\nA future-match model should not use final scores, innings totals, or winner-derived columns. The deployed model therefore reports realistic validation accuracy. A separate leakage benchmark may cross 97%, but it is not valid for predicting 2026 before matches are played."),
        nbf.v4.new_code_cell("import joblib, json\njoblib.dump(model, r'C:\\Users\\HET SHAH\\Documents\\New project\\models\\ipl_winner_model.joblib')\nwith open(r'C:\\Users\\HET SHAH\\Documents\\New project\\outputs\\model_metrics.json') as f:\n    json.load(f)"),
    ]
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, NOTEBOOK_DIR / "IPL_2026_Winner_Prediction_ML_Project.ipynb")


def run_project() -> ProjectArtifacts:
    raw = load_raw_data()
    match_df = build_match_table(raw)
    model, metrics, categorical, numeric = train_models(match_df)
    metrics["leakage_benchmark"] = train_leakage_benchmark(match_df)
    metrics["features"] = {"categorical": categorical, "numeric": numeric}
    metrics["current_2026_points_table_source"] = CURRENT_2026_SOURCE
    metrics["prediction_method"] = (
        "2026 title probabilities use a current-season adjustment built from official points-table rank, points rate, "
        "current win rate, and net run rate, blended with the historical pre-match ML prior."
    )
    team_summary = summarize_teams(match_df)
    winner_table = predict_2026_winner(model, match_df, categorical, numeric)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "ipl_winner_model.joblib")
    with open(MODEL_DIR / "ipl_winner_model.pkl", "wb") as f:
        pickle.dump(model, f)
    write_outputs(raw, match_df, team_summary, winner_table, metrics)
    create_notebook(metrics)
    return ProjectArtifacts(metrics=metrics, winner_table=winner_table, match_table=match_df, team_summary=team_summary)


if __name__ == "__main__":
    artifacts = run_project()
    print(json.dumps(artifacts.metrics, indent=2))
    print("\n2026 prediction:")
    print(artifacts.winner_table.to_string(index=False))
