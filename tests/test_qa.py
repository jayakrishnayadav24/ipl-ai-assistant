"""
test_qa.py
Ground truth for every factual question is pulled directly from the CSV.
Not hardcoded by hand — so the test is independent of the model output.
"""
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from app import handle_chat

CSV = "../datasets/ipl_2008_2024_complete.csv"
df  = pd.read_csv(CSV)


def check(q, expected_values, note=""):
    answer = handle_chat(q)
    missing = [str(v) for v in expected_values if str(v).lower() not in answer.lower()]
    passed  = len(missing) == 0
    status  = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status} | {q}")
    if not passed:
        print(f"       Missing : {missing}")
        print(f"       Answer  : {answer[:200]}")
    elif note:
        print(f"       {note}")
    return passed


def main():
    results = []
    print("=" * 70)
    print("  IPL Q&A Verification — Ground truth from CSV")
    print("=" * 70)

    # ── Match lookup — ground truth from CSV ──────────────────────────────────

    # Q1 — runs scored by KKR in match 335982 innings 1
    r = df[(df["match_id"] == 335982) & (df["innings"] == 1)].iloc[0]
    results.append(check(
        "how many runs did kolkata knight riders score in match 335982",
        [int(r["total_runs"]), r["batting_team"]],
        f"CSV says: {r['batting_team']} scored {int(r['total_runs'])} runs"
    ))

    # Q2 — player of the match in match 335982
    r = df[df["match_id"] == 335982].iloc[0]
    results.append(check(
        "who was player of the match in match 335982",
        [r["player_of_match"]],
        f"CSV says: {r['player_of_match']}"
    ))

    # Q3 — venue on 2024-03-27
    r = df[df["date"] == "2024-03-27"].iloc[0]
    results.append(check(
        "which stadium was the match on 2024-03-27",
        [r["venue"].split(",")[0]],   # first part of venue name
        f"CSV says: {r['venue']}"
    ))

    # Q4 — toss winner in match 1359475
    r = df[df["match_id"] == 1359475].iloc[0]
    results.append(check(
        "who won the toss in match 1359475",
        [r["toss_winner"], r["toss_decision"]],
        f"CSV says: {r['toss_winner']} won and chose to {r['toss_decision']}"
    ))

    # Q5 — result on 2023-03-31
    r = df[df["date"] == "2023-03-31"].iloc[0]
    results.append(check(
        "what was the result on 2023-03-31",
        [r["winner"], r["player_of_match"]],
        f"CSV says: {r['winner']} won, POM: {r['player_of_match']}"
    ))

    # Q6 — sixes in match 335982 innings 1
    r = df[(df["match_id"] == 335982) & (df["innings"] == 1)].iloc[0]
    results.append(check(
        "how many sixes in match 335982",
        [int(r["boundaries_6"])],
        f"CSV says: {int(r['boundaries_6'])} sixes"
    ))

    # Q7 — run rate in match 335982 innings 1
    r = df[(df["match_id"] == 335982) & (df["innings"] == 1)].iloc[0]
    results.append(check(
        "what was the run rate in match 335982",
        [str(round(float(r["run_rate"]), 2))],
        f"CSV says: RR = {r['run_rate']}"
    ))

    # Q8 — winner of match 335982
    r = df[df["match_id"] == 335982].iloc[0]
    results.append(check(
        "who won match 335982",
        [r["winner"]],
        f"CSV says: {r['winner']}"
    ))

    # Q9 — details of match 1422126
    r = df[(df["match_id"] == 1422126) & (df["innings"] == 1)].iloc[0]
    results.append(check(
        "tell me about match 1422126",
        [int(r["total_runs"]), r["batting_team"], r["player_of_match"]],
        f"CSV says: {r['batting_team']} scored {int(r['total_runs'])}, POM: {r['player_of_match']}"
    ))

    # Q10 — powerplay score in match 335982 innings 1
    r = df[(df["match_id"] == 335982) & (df["innings"] == 1)].iloc[0]
    results.append(check(
        "powerplay score in match 335982",
        [int(r["powerplay_runs"])],
        f"CSV says: powerplay = {int(r['powerplay_runs'])} runs"
    ))

    # ── Aggregate stats — ground truth computed from CSV ──────────────────────

    # Q11 — most wins
    top_team  = df["winner"].value_counts().index[0]
    top_wins  = int(df["winner"].value_counts().iloc[0])
    results.append(check(
        "which team has most wins",
        [top_team, str(top_wins)],
        f"CSV says: {top_team} with {top_wins} wins"
    ))

    # Q12 — toss impact
    toss_rate = round(df["toss_win_match_win"].mean() * 100, 1)
    results.append(check(
        "does toss matter",
        [str(toss_rate)],
        f"CSV says: toss wins match {toss_rate}% of the time"
    ))

    # Q13 — MI vs CSK head to head
    h2h = df[
        ((df["batting_team"] == "Mumbai Indians") & (df["bowling_team"] == "Chennai Super Kings")) |
        ((df["batting_team"] == "Chennai Super Kings") & (df["bowling_team"] == "Mumbai Indians"))
    ]
    mi_wins  = int((h2h["winner"] == "Mumbai Indians").sum())
    csk_wins = int((h2h["winner"] == "Chennai Super Kings").sum())
    results.append(check(
        "head to head mumbai indians vs chennai super kings",
        [f"Mumbai Indians: {mi_wins}", f"Chennai Super Kings: {csk_wins}"],
        f"CSV says: MI {mi_wins} wins, CSK {csk_wins} wins"
    ))

    # Q14 — highest score
    top_score = int(df["total_runs"].max())
    top_team  = df.loc[df["total_runs"].idxmax(), "batting_team"]
    results.append(check(
        "highest score ever in ipl",
        [str(top_score), top_team],
        f"CSV says: {top_team} scored {top_score}"
    ))

    # Q15 — average score by team (check top team)
    top_avg_team = df.groupby("batting_team")["total_runs"].mean().idxmax()
    results.append(check(
        "average score by team",
        [top_avg_team],
        f"CSV says: {top_avg_team} has highest average"
    ))

    # Q16 — KKR vs RCB head to head
    h2h = df[
        ((df["batting_team"] == "Kolkata Knight Riders") & (df["bowling_team"] == "Royal Challengers Bangalore")) |
        ((df["batting_team"] == "Royal Challengers Bangalore") & (df["bowling_team"] == "Kolkata Knight Riders"))
    ]
    kkr_wins = int((h2h["winner"] == "Kolkata Knight Riders").sum())
    rcb_wins = int((h2h["winner"] == "Royal Challengers Bangalore").sum())
    results.append(check(
        "head to head kolkata knight riders vs royal challengers bangalore",
        [f"Kolkata Knight Riders: {kkr_wins}", f"Royal Challengers Bangalore: {rcb_wins}"],
        f"CSV says: KKR {kkr_wins}, RCB {rcb_wins}"
    ))

    # Q17 — RR vs SRH head to head
    h2h = df[
        ((df["batting_team"] == "Rajasthan Royals") & (df["bowling_team"] == "Sunrisers Hyderabad")) |
        ((df["batting_team"] == "Sunrisers Hyderabad") & (df["bowling_team"] == "Rajasthan Royals"))
    ]
    rr_wins  = int((h2h["winner"] == "Rajasthan Royals").sum())
    srh_wins = int((h2h["winner"] == "Sunrisers Hyderabad").sum())
    results.append(check(
        "head to head rajasthan royals vs sunrisers hyderabad",
        [f"Rajasthan Royals: {rr_wins}", f"Sunrisers Hyderabad: {srh_wins}"],
        f"CSV says: RR {rr_wins}, SRH {srh_wins}"
    ))

    # ── Winner predictions — no CSV ground truth, just check model responds ───
    # These can't be verified against CSV — they are model opinions about future matches

    for q, teams in [
        ("who will win if mi bat against csk",
         ["Mumbai Indians", "Chennai Super Kings"]),
        ("who will win if kkr bat against rcb",
         ["Kolkata Knight Riders", "Royal Challengers Bangalore"]),
        ("who will win if srh bat against rajasthan royals",
         ["Sunrisers Hyderabad", "Rajasthan Royals"]),
    ]:
        answer = handle_chat(q)
        returned_a_team = any(t.lower() in answer.lower() for t in teams)
        has_confidence  = "confidence" in answer.lower()
        passed = returned_a_team and has_confidence
        results.append(passed)
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} | {q}")
        if passed:
            print(f"       Model returned a valid team with confidence score")
        else:
            print(f"       Answer: {answer[:150]}")

    # ── Edge cases ────────────────────────────────────────────────────────────

    # Q21 — non-existent match ID must return not-found, not a wrong match
    answer = handle_chat("who won match 999999")
    passed = "not found" in answer.lower()
    results.append(passed)
    print(f"{'✅ PASS' if passed else '❌ FAIL'} | who won match 999999")
    if passed:
        print(f"       Correctly returned not-found for invalid match ID")
    else:
        print(f"       Answer: {answer[:150]}")

    # Q22 — informal phrasing with valid match ID must return correct match data
    answer = handle_chat("kkr score 335982")
    passed = "335982" in answer and "205" in answer
    results.append(passed)
    print(f"{'✅ PASS' if passed else '❌ FAIL'} | kkr score 335982")
    if passed:
        print(f"       Returned correct match data for informal phrasing")
    else:
        print(f"       Answer: {answer[:150]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    passed = sum(results)
    failed = len(results) - passed
    print()
    print("=" * 70)
    print(f"  Results: {passed}/{len(results)} passed, {failed}/{len(results)} failed")
    print()
    print("  Note: Q1-Q17 verified against raw CSV ground truth.")
    print("  Note: Q18-Q20 are model predictions — no CSV ground truth exists.")
    print("  Note: Q21-Q22 are edge cases — invalid ID and informal phrasing.")
    print("=" * 70)


if __name__ == "__main__":
    main()
