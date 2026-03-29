import os
import re
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from features import compute_prediction_features, normalize_team_name

MODEL_PATH    = os.environ.get("MODEL_PATH",    "../models/model.joblib")
QA_MODEL_PATH = os.environ.get("QA_MODEL_PATH", "../models/qa_model.joblib")

app = FastAPI(title="IPL Match Predictor")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_bundle = None
_qa     = None


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def get_qa():
    global _qa
    if _qa is None:
        _qa = joblib.load(QA_MODEL_PATH)
    return _qa


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]

class ChatRequest(BaseModel):
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    get_bundle()
    get_qa()
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    bundle = get_bundle()
    metrics = bundle.get("metrics", {})
    return {
        "target":       bundle.get("target"),
        "task":         "classification" if bundle.get("is_classifier") else "regression",
        "features":     bundle.get("features", []),
        "num_features": len(bundle.get("features", [])),
        "teams":        bundle.get("teams", []),
        "metrics": {k: v for k, v in metrics.items() if k in (
            "accuracy", "r2", "mae", "rmse", "cv_mean", "cv_std",
            "top10_features", "cv_scores", "train_size", "test_size",
            "confusion_matrix", "confusion_matrix_labels", "classification_report",
        )},
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if len(req.records) > 500:
        raise HTTPException(400, "Max 500 records per request")
    bundle   = get_bundle()
    pipeline = bundle["pipeline"]
    features = bundle.get("features", [])

    df = pd.DataFrame(req.records)
    for f in features:
        if f not in df.columns:
            df[f] = np.nan
    df = df[features]

    try:
        preds = pipeline.predict(df)
    except Exception as e:
        raise HTTPException(400, str(e))

    result = {"predictions": preds.tolist()}
    le = bundle.get("label_encoder")
    if le is not None:
        preds = le.inverse_transform(preds)
        result = {"predictions": preds.tolist()}
    if bundle.get("is_classifier"):
        try:
            proba_arr = pipeline.predict_proba(df)
            classes   = le.classes_.tolist() if le is not None else pipeline.named_steps["estimator"].classes_.tolist()
            result["probabilities"] = [dict(zip(classes, row.tolist())) for row in proba_arr]
        except Exception as e:
            print(f"Warning: could not compute probabilities: {e}")
    return result


@app.post("/chat")
def chat(req: ChatRequest):
    reply = handle_chat(req.message)
    return {"reply": reply}


# ── QA retrieval ──────────────────────────────────────────────────────────────

def qa_answer(question, threshold=0.15):
    """Find best matching answer from QA model using cosine similarity."""
    qa       = get_qa()
    tfidf    = qa["tfidf"]
    Q_matrix = qa["Q_matrix"]
    answers  = qa["answers"]

    q_vec = tfidf.transform([question.lower()])
    sims  = cosine_similarity(q_vec, Q_matrix)[0]
    best  = int(np.argmax(sims))
    score = float(sims[best])
    return (answers[best], score) if score >= threshold else (None, score)


# ── Intent detection + response formatting ───────────────────────────────────

def detect_intent(q: str) -> str:
    q = q.lower()
    if any(w in q for w in ("toss", "toss winner", "toss decision")):
        return "toss"
    if any(w in q for w in ("player of the match", "man of the match", "pom", "motm")):
        return "player_of_match"
    if any(w in q for w in ("powerplay", "power play", "pp ")):
        return "powerplay"
    if any(w in q for w in ("who won", "winner", "who win", "result")):
        return "winner"
    if any(w in q for w in ("how many runs", "runs scored", "score in", "total runs")):
        return "runs"
    if any(w in q for w in ("sixes", "six", "boundaries_6")):
        return "sixes"
    if any(w in q for w in ("fours", "four", "boundaries_4")):
        return "fours"
    if any(w in q for w in ("run rate", "rr ", "runrate")):
        return "run_rate"
    if any(w in q for w in ("stadium", "venue", "ground", "where was", "which stadium")):
        return "venue"
    if any(w in q for w in ("dot ball", "dot balls")):
        return "dot_balls"
    return "summary"


def format_answer(raw: str, intent: str) -> str:
    """Extract the specific fact from the raw QA answer based on detected intent."""
    import re
    if intent == "winner":
        m = re.search(r"Winner: ([^.\n]+)", raw)
        return f"🏆 Winner: {m.group(1).strip()}" if m else raw

    if intent == "runs":
        m = re.search(r"(\w[\w\s]+) scored (\d+)/(\d+)", raw)
        return f"🏏 {m.group(1).strip()} scored {m.group(2)} runs ({m.group(3)} wickets)" if m else raw

    if intent == "sixes":
        m = re.search(r"6s (\d+)", raw)
        return f"🔥 Sixes: {m.group(1)}" if m else raw

    if intent == "fours":
        m = re.search(r"4s (\d+)", raw)
        return f"🏏 Fours: {m.group(1)}" if m else raw

    if intent == "run_rate":
        m = re.search(r"RR ([0-9.]+)", raw)
        return f"📊 Run rate: {m.group(1)}" if m else raw

    if intent == "powerplay":
        m = re.search(r"PP (\d+)", raw)
        return f"⚡ Powerplay runs: {m.group(1)}" if m else raw

    if intent == "venue":
        m = re.search(r"Season \d+ \| (.+)", raw)
        return f"🏟️ Venue: {m.group(1).strip()}" if m else raw

    if intent == "player_of_match":
        m = re.search(r"Player of the Match: ([^.\n]+)", raw)
        return f"🌟 Player of the Match: {m.group(1).strip()}" if m else raw

    if intent == "toss":
        m = re.search(r"Toss: ([^.\n]+)", raw)
        return f"🪙 Toss: {m.group(1).strip()}" if m else raw

    if intent == "dot_balls":
        m = re.search(r"dots (\d+)", raw)
        return f"🎯 Dot balls: {m.group(1)}" if m else raw

    return raw  # summary intent — return full answer as-is



def extract_teams(msg_l):
    bundle     = get_bundle()
    team_index = bundle.get("team_index", {})
    found = [(msg_l.index(k), v) for k, v in team_index.items() if k in msg_l]
    found.sort()
    seen, result = [], []
    for _, v in found:
        v = normalize_team_name(v)
        if v not in seen:
            seen.append(v)
            result.append(v)
    return (result[0], result[1]) if len(result) >= 2 else (result[0] if result else None, None)


def predict_winner(batting, bowling):
    bundle        = get_bundle()
    pipeline      = bundle["pipeline"]
    features_list = bundle.get("features", [])
    le            = bundle.get("label_encoder")
    best_model    = bundle.get("best_model", "")
    history_df    = bundle.get("history_df", pd.DataFrame())

    batting = normalize_team_name(batting)
    bowling = normalize_team_name(bowling)

    real_features = compute_prediction_features(batting, bowling, history_df)

    sample = pd.DataFrame([{
        "team1":                batting,
        "team2":                bowling,
        "venue":                "unknown",
        "season":               2024,
        "toss_winner_is_team1": 0,
        "toss_decision":        "field",
        **real_features,
    }])
    for f in features_list:
        if f not in sample.columns:
            sample[f] = np.nan
    sample = sample[features_list]

    try:
        if le is not None:
            pred_enc = pipeline.predict(sample)[0]
            pred     = le.inverse_transform([pred_enc])[0]
        else:
            pred = pipeline.predict(sample)[0]

        conf_str = ""
        try:
            proba_arr = pipeline.predict_proba(sample)[0]
            if le is not None:
                classes = le.classes_.tolist()
            else:
                classes = pipeline.named_steps["estimator"].classes_.tolist()
            conf     = dict(zip(classes, proba_arr)).get(pred, 0)
            conf_str = f" (confidence: {conf*100:.0f}%)"
        except Exception as e:
            print(f"Warning: could not compute confidence: {e}")

        return (
            f"🏏 **{batting}** vs **{bowling}**\n\n"
            f"🏆 Predicted winner: **{pred}**{conf_str}\n\n"
            f"_Model: {best_model} | trained on pre-match features only_"
        )
    except Exception as e:
        return f"Sorry, couldn't run that prediction: {e}"


# ── Main chat handler ─────────────────────────────────────────────────────────

def handle_chat(msg):
    msg_l  = msg.strip().lower()
    bundle = get_bundle()
    teams  = bundle.get("teams", [])

    # winner prediction uses the match model directly
    if any(w in msg_l for w in ("who will win", "predict winner", "who would win",
                                 "who is going to win", "bat against", "batting against")):
        batting, bowling = extract_teams(msg_l)
        if batting and bowling:
            return predict_winner(batting, bowling)
        return (
            f"Mention two IPL teams, e.g. 'Who will win if {teams[0]} bat against {teams[1]}?'"
            if len(teams) >= 2 else "Mention two IPL teams."
        )

    # specific match ID mentioned — validate it exists before going to TF-IDF
    match_id_hit = re.search(r"\b(\d{5,7})\b", msg_l)
    if match_id_hit:
        mid        = int(match_id_hit.group(1))
        history_df = get_bundle().get("history_df", pd.DataFrame())
        known_ids  = set(history_df["match_id"].dropna().astype(int)) if "match_id" in history_df.columns else set()
        if known_ids and mid not in known_ids:
            return f"❌ Match ID {mid} not found in the dataset."
        answer, score = qa_answer(msg_l)
        if answer and str(mid) in answer:
            intent = detect_intent(msg_l)
            return format_answer(answer, intent)
        return f"❌ Match ID {mid} not found in the dataset."

    # everything else — QA model answers
    answer, score = qa_answer(msg_l)

    if answer:
        intent = detect_intent(msg_l)
        return format_answer(answer, intent)

    return (
        f"🤔 I'm not confident about that (score: {score:.2f}). Try:\n\n"
        "  • 'How many runs did KKR score in match 335982?'\n"
        "  • 'Who was player of the match on 2008-04-18?'\n"
        "  • 'Which team has most wins?'\n"
        "  • 'Does toss matter?'\n"
        "  • 'Head to head Mumbai Indians vs Chennai Super Kings'\n"
        "  • 'Who will win if MI bat against CSK?'"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
