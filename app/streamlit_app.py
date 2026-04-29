from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = PROJECT_ROOT / "models" / "ipl_winner_model.joblib"


st.set_page_config(page_title="IPL 2026 Winner Prediction", page_icon="IP", layout="wide")


@st.cache_data
def load_outputs():
    prediction = pd.read_csv(OUTPUT_DIR / "ipl_2026_winner_prediction.csv")
    matches = pd.read_csv(OUTPUT_DIR / "cleaned_match_level_ipl.csv", parse_dates=["date"])
    teams = pd.read_csv(OUTPUT_DIR / "team_summary.csv")
    standings = pd.read_csv(OUTPUT_DIR / "current_2026_points_table.csv")
    metrics = json.loads((OUTPUT_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    return prediction, matches, teams, standings, metrics


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


prediction, matches, teams, standings, metrics = load_outputs()
model = load_model()
top = prediction.iloc[0]

st.title("IPL 2026 Winner Prediction Dashboard")
st.caption("Built from ball-by-ball IPL data aggregated into match-level features. Prediction is based on dataset history available in the supplied CSV.")

left, mid, right, extra = st.columns(4)
left.metric("Predicted 2026 Winner", top["team"])
mid.metric("Title Probability", f"{top['2026_title_probability']:.1%}")
right.metric("Current Rank", f"#{int(top['official_rank'])}")
extra.metric("Points / NRR", f"{int(top['current_points'])} / {top['current_nrr']:+.3f}")

st.info(
    "The 2026 title table now blends the ML historical prior with the current official points-table context: points rate, current win rate, rank, and NRR. "
    "This is why LSG is no longer projected near the top despite the earlier history-only run."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["2026 Prediction", "Current Table", "Model Quality", "Team Trends", "Manual Match Predictor"])

with tab1:
    st.subheader("2026 title probabilities")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig = px.bar(
            prediction,
            x="team",
            y="2026_title_probability",
            color="current_nrr",
            color_continuous_scale="RdYlGn",
            text=prediction["2026_title_probability"].map(lambda x: f"{x:.1%}"),
        )
        fig.update_layout(xaxis_title="", yaxis_title="Title probability", coloraxis_colorbar_title="NRR")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(
            prediction[
                [
                    "team",
                    "official_rank",
                    "current_points",
                    "current_nrr",
                    "2026_title_probability",
                    "current_season_strength",
                    "historical_model_strength",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.markdown(
            f"**Why {top['team']} leads:** it has the strongest blended score after adding current 2026 table position, points rate, wins, and NRR to the historical ML prior. "
            f"LSG is heavily penalized because it sits 10th with 4 points and a negative NRR in the current standings."
        )

with tab2:
    st.subheader("Official 2026 points table input")
    st.caption("Source: https://www.iplt20.com/points-table/men, with row values captured from the current table screenshot supplied in this task.")
    st.dataframe(
        standings[["rank", "short_name", "team", "matches", "wins", "losses", "nrr", "points", "points_rate", "current_win_rate"]],
        use_container_width=True,
        hide_index=True,
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(standings, x="short_name", y="points", color="nrr", color_continuous_scale="RdYlGn", title="Current points and NRR"), use_container_width=True)
    c2.plotly_chart(px.scatter(standings, x="points_rate", y="nrr", size="wins", hover_name="team", title="Playoff position strength"), use_container_width=True)

with tab3:
    st.subheader("Model evaluation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("R2 Score", f"{metrics['r2_score']:.3f}")
    c3.metric("Probability R2", f"{metrics['probability_r2_score']:.3f}")
    result_df = pd.DataFrame(metrics["candidate_results"]).T.reset_index().rename(columns={"index": "algorithm"})
    st.plotly_chart(px.bar(result_df, x="algorithm", y="accuracy", text="accuracy", title="Algorithm comparison"), use_container_width=True)
    leak = metrics.get("leakage_benchmark", {})
    st.warning(
        f"Leakage benchmark accuracy: {leak.get('accuracy', 0):.2%}. "
        "This uses post-match innings scores and is included only as an audit, not as the deployed prediction model."
    )
    st.json({"confusion_matrix": metrics["confusion_matrix"], "test_years": metrics["test_years"], "test_matches": metrics["test_matches"]})

with tab4:
    st.subheader("Historical IPL trends")
    yearly = matches.groupby("year").agg(matches=("match_id", "count"), avg_runs=("total_match_runs", "mean")).reset_index()
    yearly["avg_runs"] = yearly["avg_runs"].round(1)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(yearly, x="year", y="avg_runs", markers=True, title="Average match runs by year"), use_container_width=True)
    c2.plotly_chart(
        px.bar(teams.sort_values("wins", ascending=False).head(12), x="team", y="wins", title="Most wins in supplied dataset"),
        use_container_width=True,
    )
    venue = matches.groupby("venue").agg(matches=("match_id", "count"), avg_runs=("total_match_runs", "mean")).reset_index()
    venue = venue.sort_values("matches", ascending=False).head(20)
    st.plotly_chart(px.scatter(venue, x="matches", y="avg_runs", size="matches", hover_name="venue", title="Venue workload and scoring profile"), use_container_width=True)

with tab5:
    st.subheader("Predict a custom IPL match-up")
    active_teams = prediction["team"].tolist()
    c1, c2, c3 = st.columns(3)
    team1 = c1.selectbox("Team 1", active_teams, index=0)
    team2 = c2.selectbox("Team 2", [t for t in active_teams if t != team1], index=0)
    toss_winner = c3.selectbox("Toss winner", [team1, team2])
    toss_decision = st.radio("Toss decision", ["field", "bat"], horizontal=True)
    team_lookup = teams.set_index("team")
    r1, r2 = team_lookup.loc[team1], team_lookup.loc[team2]
    sample = pd.DataFrame(
        [
            {
                "team1": team1,
                "team2": team2,
                "venue": "Neutral / schedule TBD",
                "city": "TBD",
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "stage": "League",
                "month": 4,
                "toss_winner_is_team1": int(toss_winner == team1),
                "toss_winner_is_team2": int(toss_winner == team2),
                "team1_prior_matches": r1["matches"],
                "team2_prior_matches": r2["matches"],
                "team1_prior_win_rate": r1["win_rate"],
                "team2_prior_win_rate": r2["win_rate"],
                "team1_recent_form": r1["recent_win_rate"],
                "team2_recent_form": r2["recent_win_rate"],
                "team1_elo": r1["latest_elo"],
                "team2_elo": r2["latest_elo"],
                "elo_diff": r1["latest_elo"] - r2["latest_elo"],
                "prior_win_rate_diff": r1["win_rate"] - r2["win_rate"],
                "recent_form_diff": r1["recent_win_rate"] - r2["recent_win_rate"],
                "team1_h2h_win_rate": 0.50,
                "team2_h2h_win_rate": 0.50,
            }
        ]
    )
    cols = metrics["features"]["categorical"] + metrics["features"]["numeric"]
    prob = model.predict_proba(sample[cols])[0, 1]
    winner = team1 if prob >= 0.5 else team2
    st.metric("Predicted match winner", winner, f"{max(prob, 1 - prob):.1%} confidence")
    st.dataframe(sample[["team1", "team2", "toss_winner", "toss_decision", "team1_recent_form", "team2_recent_form", "elo_diff"]], hide_index=True)
