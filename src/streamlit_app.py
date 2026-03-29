import streamlit as st
import requests
import pandas as pd

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="IPL Match Assistant", page_icon="🏏", layout="wide")


@st.cache_data(ttl=60)
def fetch_info():
    try:
        return requests.get(f"{API}/model-info", timeout=5).json()
    except Exception as e:
        st.error(f"Cannot reach API at {API} — {e}")
        st.stop()


info = fetch_info()
metrics = info.get("metrics", {})
teams = sorted(info.get("teams", []))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏏 IPL Model")
    st.caption(f"Target: **{info.get('target')}** | Task: **{info.get('task')}**")
    st.divider()

    if info.get("task") == "classification":
        acc = metrics.get("accuracy", 0)
        cv_mean = metrics.get("cv_mean", 0)
        cv_std = metrics.get("cv_std", 0)
        st.metric("Test Accuracy", f"{acc*100:.1f}%")
        st.metric("CV Mean (5-fold)", f"{cv_mean*100:.1f}%", delta=f"±{cv_std*100:.1f}%")
    else:
        st.metric("R²", f"{metrics.get('r2', 0):.4f}")
        st.metric("MAE", f"{metrics.get('mae', 0):.2f}")

    st.metric("Features", info.get("num_features", 0))
    st.metric("Training matches", metrics.get("train_size", "?"))

    st.divider()
    top10 = metrics.get("top10_features", {})
    if top10:
        st.subheader("Top 10 Features")
        fi_df = pd.DataFrame({"importance": top10}).sort_values("importance")
        st.bar_chart(fi_df)

    cv_scores = metrics.get("cv_scores", [])
    if cv_scores:
        st.divider()
        st.subheader("CV Fold Scores")
        cv_df = pd.DataFrame({
            "accuracy %": [s * 100 for s in cv_scores]
        }, index=[f"Fold {i+1}" for i in range(len(cv_scores))])
        st.bar_chart(cv_df)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_predict, tab_metrics = st.tabs(["💬 Chat", "🔮 Predict", "📊 Metrics"])

# ── Chat ──────────────────────────────────────────────────────────────────────
with tab_chat:
    st.header("IPL Match Assistant")
    st.caption("Ask me anything about the model or IPL predictions.")

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "Hey! 👋 I'm your IPL match assistant.\n\n"
                "Try asking:\n"
                "- *What is the model accuracy?*\n"
                "- *Which features matter most?*\n"
                "- *Who will win if Mumbai Indians bat against Chennai Super Kings?*"
            )
        }]

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if prompt := st.chat_input("Ask something..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            resp = requests.post(f"{API}/chat", json={"message": prompt}, timeout=10).json()
            reply = resp.get("reply", "No response from API.")
        except Exception as e:
            reply = f"API error: {e}"

        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ── Predict ───────────────────────────────────────────────────────────────────
with tab_predict:
    st.header("Predict Match Winner")
    st.caption(
        "Select two teams. Sliders are pre-set to neutral (0.5). "
        "Adjust them if you know the recent form."
    )

    col1, col2 = st.columns(2)
    with col1:
        batting_team = st.selectbox("Batting Team (team1)", teams, key="bat")
    with col2:
        bowling_options = [t for t in teams if t != batting_team]
        bowling_team = st.selectbox("Bowling Team (team2)", bowling_options, key="bowl")

    col3, col4 = st.columns(2)
    with col3:
        venue  = st.text_input("Venue (optional)", value="unknown",
                               help="Leave as unknown to use neutral venue rates")
        season = st.number_input("Season", min_value=2008, max_value=2030, value=2024)
    with col4:
        toss_winner_is_team1 = st.selectbox(
            "Toss winner", ["Batting team won toss", "Bowling team won toss"]
        )
        toss_decision = st.selectbox("Toss decision", ["bat", "field"])

    st.divider()
    st.subheader("Historical Win Rates")
    st.caption("Adjust sliders based on recent form. 0.5 = neutral / no history.")

    rc1, rc2 = st.columns(2)
    with rc1:
        h2h        = st.slider("H2H win rate (batting team)",    0.0, 1.0, 0.5, 0.01)
        overall_t1 = st.slider("Overall win rate (batting team)", 0.0, 1.0, 0.5, 0.01)
        venue_t1   = st.slider("Venue win rate (batting team)",   0.0, 1.0, 0.5, 0.01)
        rolling_t1 = st.slider("Last-5 win rate (batting team)",  0.0, 1.0, 0.5, 0.01)
    with rc2:
        overall_t2 = st.slider("Overall win rate (bowling team)", 0.0, 1.0, 0.5, 0.01)
        venue_t2   = st.slider("Venue win rate (bowling team)",   0.0, 1.0, 0.5, 0.01)
        rolling_t2 = st.slider("Last-5 win rate (bowling team)",  0.0, 1.0, 0.5, 0.01)

    if st.button("🔮 Predict Winner", type="primary"):
        record = {
            "team1":                batting_team,
            "team2":                bowling_team,
            "venue":                venue,
            "season":               int(season),
            "toss_winner_is_team1": 1 if toss_winner_is_team1 == "Batting team won toss" else 0,
            "toss_decision":        toss_decision,
            "h2h_win_rate_t1":      h2h,
            "overall_win_rate_t1":  overall_t1,
            "overall_win_rate_t2":  overall_t2,
            "venue_win_rate_t1":    venue_t1,
            "venue_win_rate_t2":    venue_t2,
            "rolling_win_rate_t1":  rolling_t1,
            "rolling_win_rate_t2":  rolling_t2,
        }
        try:
            result = requests.post(f"{API}/predict", json={"records": [record]}, timeout=10).json()
            if "detail" in result:
                st.error(result["detail"])
            else:
                winner = result["predictions"][0]
                st.success(f"🏆 Predicted Winner: **{result}**")
                st.success(f"🏆 Predicted Winner: **{winner}**")
                if "probabilities" in result:
                    proba = result["probabilities"][0]
                    top5  = sorted(proba.items(), key=lambda x: x[1], reverse=True)[:5]
                    prob_df = pd.DataFrame(top5, columns=["Team", "Probability"])
                    prob_df["Win %"] = (prob_df["Probability"] * 100).round(1)
                    st.subheader("Win Probabilities (Top 5)")
                    st.bar_chart(prob_df.set_index("Team")["Win %"])
        except Exception as e:
            st.error(f"API error: {e}")

# ── Metrics ───────────────────────────────────────────────────────────────────
with tab_metrics:
    st.header("Model Metrics")

    col1, col2, col3 = st.columns(3)
    if info.get("task") == "classification":
        col1.metric("Test Accuracy", f"{metrics.get('accuracy', 0)*100:.1f}%")
        col2.metric("CV Mean", f"{metrics.get('cv_mean', 0)*100:.1f}%")
        col3.metric("CV Std", f"±{metrics.get('cv_std', 0)*100:.1f}%")
    else:
        col1.metric("R²", f"{metrics.get('r2', 0):.4f}")
        col2.metric("MAE", f"{metrics.get('mae', 0):.2f}")
        col3.metric("RMSE", f"{metrics.get('rmse', 0):.2f}")

    st.divider()
    clf_report = metrics.get("classification_report")
    if clf_report:
        st.subheader("Classification Report")
        rows = {k: v for k, v in clf_report.items() if isinstance(v, dict)}
        report_df = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]].round(3)
        st.dataframe(report_df, use_container_width=True)

    st.divider()
    cm = metrics.get("confusion_matrix")
    labels = metrics.get("confusion_matrix_labels", [])
    if cm and labels:
        st.subheader("Confusion Matrix")
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        st.dataframe(cm_df, use_container_width=True)
