"""
build_qa_model.py
Builds a retrieval-based Q&A model:
  - Generates Q&A pairs from the IPL dataset
  - Fits a TF-IDF vectorizer on all questions
  - At query time: cosine similarity finds the closest question → returns its answer
No classification, no memory explosion.
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV = "../datasets/ipl_2008_2024_complete.csv"
OUT = "../models/qa_model.joblib"


def generate_qa_pairs(df):
    pairs = []  # list of (question, answer)

    # ── Per-match facts ───────────────────────────────────────────────────────
    # Group by match_id so we emit one answer per match (not per innings)
    for mid, grp in df.groupby("match_id"):
        inn1 = grp[grp["innings"] == 1].iloc[0] if (grp["innings"] == 1).any() else grp.iloc[0]
        inn2 = grp[grp["innings"] == 2].iloc[0] if (grp["innings"] == 2).any() else None

        date   = str(inn1["date"])
        bat1   = inn1["batting_team"]
        bowl1  = inn1["bowling_team"]
        runs1  = int(inn1["total_runs"])
        wkts1  = int(inn1["wickets"])
        rr1    = round(float(inn1["run_rate"]), 2)
        venue  = inn1["venue"]
        city   = inn1["city"]
        winner = inn1["winner"] if pd.notna(inn1["winner"]) else "unknown"
        pom    = inn1["player_of_match"] if pd.notna(inn1.get("player_of_match", float("nan"))) else None
        season = int(inn1["season"]) if pd.notna(inn1["season"]) else "?"
        pp1    = int(inn1["powerplay_runs"])
        fours1 = int(inn1["boundaries_4"])
        sixes1 = int(inn1["boundaries_6"])
        dots1  = int(inn1["dot_balls"])
        toss_w = inn1["toss_winner"] if pd.notna(inn1.get("toss_winner", float("nan"))) else None
        toss_d = inn1["toss_decision"] if pd.notna(inn1.get("toss_decision", float("nan"))) else None

        # innings 2 stats
        inn2_str = ""
        if inn2 is not None:
            runs2  = int(inn2["total_runs"])
            wkts2  = int(inn2["wickets"])
            rr2    = round(float(inn2["run_rate"]), 2)
            bat2   = inn2["batting_team"]
            inn2_str = (
                f" {bat2} replied with {runs2} runs, {wkts2} wickets, RR {rr2}."
            )

        ans = (
            f"Match {mid} | {date} | Season {season} | {venue}, {city}\n"
            f"{bat1} scored {runs1}/{wkts1} (RR {rr1}, PP {pp1}, 4s {fours1}, 6s {sixes1}, dots {dots1})."
            f"{inn2_str}\n"
            f"Winner: {winner}."
        )
        if pom:
            ans += f" Player of the Match: {pom}."
        if toss_w and toss_d:
            ans += f" Toss: {toss_w} won and chose to {toss_d}."

        mid = int(mid)
        bat1_l  = bat1.lower()
        bowl1_l = bowl1.lower()

        for q in [
            f"how many runs did {bat1_l} score in match {mid}",
            f"what was the score in match {mid}",
            f"who won match {mid}",
            f"who was player of the match in match {mid}",
            f"player of the match in match {mid}",
            f"man of the match in match {mid}",
            f"where was match {mid} played",
            f"venue of match {mid}",
            f"which stadium was match {mid}",
            f"tell me about match {mid}",
            f"match {mid} details",
            f"what happened in match {mid}",
            f"how many runs did {bat1_l} score on {date}",
            f"who won on {date}",
            f"result on {date}",
            f"which stadium was the match on {date}",
            f"who was man of the match on {date}",
            f"player of the match on {date}",
            f"what was the result of {bat1_l} vs {bowl1_l} on {date}",
            f"how many sixes in match {mid}",
            f"how many fours in match {mid}",
            f"powerplay score in match {mid}",
            f"run rate in match {mid}",
            f"who won the toss in match {mid}",
            f"toss winner in match {mid}",
            f"what was the toss decision in match {mid}",
            f"who won toss on {date}",
            f"toss decision on {date}",
            f"who won the toss on {date} between {bat1_l} and {bowl1_l}",
            f"toss in match {mid} between {bat1_l} and {bowl1_l}",
            f"match {mid} {bat1_l} {bowl1_l} toss",
            f"match {mid} {bat1_l} {bowl1_l} details",
            f"match {mid} {bat1_l} {bowl1_l} result",
            f"match {mid} {bat1_l} {bowl1_l} player of the match",
            f"match {mid} {bat1_l} {bowl1_l} venue",
            f"on {date} {bat1_l} vs {bowl1_l} toss",
            f"on {date} {bat1_l} vs {bowl1_l} who won",
            f"on {date} {bat1_l} vs {bowl1_l} stadium",
        ]:
            pairs.append((q, ans))

    # ── Aggregate stats ───────────────────────────────────────────────────────
    wins = df.groupby("winner").size().sort_values(ascending=False)
    win_lines = "\n".join(f"  {t}: {int(w)} wins" for t, w in wins.items())
    most_wins_ans = (
        f"{wins.index[0]} has the most wins with {int(wins.iloc[0])} wins.\n"
        f"Full standings:\n{win_lines}"
    )

    total_ans = (
        f"The dataset has {df['match_id'].nunique()} matches across seasons "
        f"{int(df['season'].min())}–{int(df['season'].max())}."
    )

    teams_ans = "Teams in the dataset:\n" + "\n".join(
        f"  • {t}" for t in sorted(df["batting_team"].dropna().unique())
    )

    top5 = df.nlargest(5, "total_runs")[["batting_team","bowling_team","total_runs","date","venue"]]
    top5_str = "\n".join(
        f"  {r['batting_team']} scored {int(r['total_runs'])} vs {r['bowling_team']} on {r['date']} at {r['venue']}"
        for _, r in top5.iterrows()
    )
    highest_ans = f"Top 5 highest innings totals:\n{top5_str}"

    avg = df.groupby("batting_team")["total_runs"].mean().sort_values(ascending=False)
    avg_ans = "Average innings score by team:\n" + "\n".join(
        f"  {t}: {v:.1f}" for t, v in avg.items()
    )

    toss_rate = df["toss_win_match_win"].mean() * 100
    toss_ans = (
        f"Winning the toss leads to winning the match only {toss_rate:.1f}% of the time. "
        "Toss has very little impact on match outcome."
    )

    agg = [
        (["which team has most wins", "most successful team", "who has won the most",
          "best team ipl", "most wins in ipl", "which team won most matches"],        most_wins_ans),
        (["how many matches in dataset", "total matches", "dataset size",
          "how many games in dataset", "total games"],                                total_ans),
        (["list all teams", "which teams are in dataset", "all ipl teams",
          "teams in dataset", "list teams", "show all teams"],                        teams_ans),
        (["highest score", "highest innings total", "biggest score ever",
          "most runs in an innings", "top 5 scores"],                                 highest_ans),
        (["average score by team", "which team scores most on average",
          "best batting team average", "highest average innings score"],              avg_ans),
        (["does toss matter", "toss impact on match", "toss win match win",
          "how important is toss", "effect of toss"],                                 toss_ans),
    ]
    for qs, ans in agg:
        for q in qs:
            pairs.append((q, ans))

    # ── Head to head ──────────────────────────────────────────────────────────
    teams = sorted(df["batting_team"].dropna().unique())
    for i, t1 in enumerate(teams):
        for t2 in teams[i+1:]:
            h2h = df[
                ((df["batting_team"]==t1) & (df["bowling_team"]==t2)) |
                ((df["batting_team"]==t2) & (df["bowling_team"]==t1))
            ]
            if h2h.empty:
                continue
            vc = h2h["winner"].value_counts()
            h2h_str = ", ".join(f"{t}: {int(c)} wins" for t, c in vc.items())
            ans = f"Head to head — {t1} vs {t2}: {h2h_str} (total {len(h2h)} innings)."
            t1l, t2l = t1.lower(), t2.lower()
            for q in [
                f"head to head {t1l} vs {t2l}",
                f"head to head {t2l} vs {t1l}",
                f"how many times has {t1l} beaten {t2l}",
                f"how many times has {t2l} beaten {t1l}",
                f"record between {t1l} and {t2l}",
                f"{t1l} vs {t2l} history",
                f"{t2l} vs {t1l} history",
            ]:
                pairs.append((q, ans))

    return pairs


def build(pairs):
    questions = [p[0] for p in pairs]
    answers   = [p[1] for p in pairs]

    print(f"Fitting TF-IDF on {len(questions)} questions...")
    tfidf = TfidfVectorizer(ngram_range=(1, 3), min_df=1, analyzer="word")
    Q_matrix = tfidf.fit_transform(questions)
    print(f"Matrix shape: {Q_matrix.shape}")

    return tfidf, Q_matrix, questions, answers


def answer(question, tfidf, Q_matrix, questions, answers, threshold=0.15):
    q_vec = tfidf.transform([question.lower()])
    sims  = cosine_similarity(q_vec, Q_matrix)[0]
    best  = int(np.argmax(sims))
    if sims[best] < threshold:
        return None, sims[best]
    return answers[best], sims[best]


def main():
    print("Loading dataset...")
    df = pd.read_csv(CSV)
    print(f"Rows: {len(df)}")

    print("Generating Q&A pairs...")
    pairs = generate_qa_pairs(df)
    print(f"Total Q&A pairs: {len(pairs)}")

    tfidf, Q_matrix, questions, answers_list = build(pairs)

    bundle = {
        "tfidf":     tfidf,
        "Q_matrix":  Q_matrix,
        "questions": questions,
        "answers":   answers_list,
    }
    joblib.dump(bundle, OUT)
    print(f"Saved → {OUT}")

    # ── Quick test ────────────────────────────────────────────────────────────
    print("\n--- Quick test ---")
    tests = [
        "how many runs did kolkata knight riders score in match 335982",
        "who was player of the match in match 335982",
        "which stadium was the match on 2024-03-27",
        "which team has most wins",
        "does toss matter",
        "head to head mumbai indians vs chennai super kings",
        "highest score ever in ipl",
    ]
    for q in tests:
        ans, score = answer(q, tfidf, Q_matrix, questions, answers_list)
        print(f"Q    : {q}")
        print(f"Score: {score:.3f}")
        print(f"A    : {ans[:150] if ans else 'No answer found'}...")
        print()


if __name__ == "__main__":
    main()
