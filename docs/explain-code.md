# IPL Match Predictor — Complete Code Explanation

---

## Project at a Glance

This project does two things:
1. **Predict who will win** an IPL match (before it starts) using a Gradient Boosting ML model
2. **Answer natural language questions** about IPL history using a TF-IDF retrieval system

There are 5 Python files. Each has a single job:

| File | Job |
|---|---|
| `train.py` | Read CSV → engineer features → train model → save `model.joblib` |
| `build_qa_model.py` | Read CSV → generate Q&A pairs → save `qa_model.joblib` |
| `app.py` | Load both `.joblib` files → serve as FastAPI REST API |
| `streamlit_app.py` | Talk to the API → show UI in browser |
| `test_qa.py` | Verify the API answers are correct against raw CSV |

The CSV is only used during training. Once both `.joblib` files exist, the app runs entirely from them.

---

## 1. `train.py` — Training the Prediction Model

### What it does
Reads the IPL dataset, engineers pre-match features, compares 4 ML models, picks the best one, and saves it.

### Step-by-step walkthrough

#### Step 1 — Find and load the CSV
```python
def find_csv(data_dir):
    files = glob.glob(str(data_dir / "**" / "*.csv"), recursive=True)
    files.sort(key=os.path.getsize, reverse=True)  # pick the largest CSV
    return files[0]
```
It scans the `datasets/` folder for any CSV and picks the largest one. This makes it flexible — you don't hardcode the filename.

The CSV has **2217 rows × 28 columns**. Each match has 2 rows (one per innings). So 2217 / 2 ≈ 1076 unique matches.

#### Step 2 — Build a team name lookup index
```python
def build_team_index(df):
    # builds: {"mi": "Mumbai Indians", "mumbai": "Mumbai Indians", ...}
```
This creates a dictionary mapping abbreviations and partial names to full team names. So when a user types "MI" or "mumbai" in a chat question, it maps to "Mumbai Indians". This is used later in `app.py` for chat routing.

#### Step 3 — Feature Engineering (the most important step)
```python
def engineer_features(df):
    matches = df[df["innings"] == 1].copy()  # one row per match
    matches = matches.sort_values("date")
```

The dataset has 2 rows per match (innings 1 and innings 2). We only keep innings=1 rows to get one record per match, then sort by date so history is always in the past.

**Why only pre-match features?**
If you used runs/wickets/run_rate as features, the model would be cheating — those numbers are only known *after* the match ends. The model must only see what you'd know *before* the first ball is bowled.

**The 4 engineered features (computed per match, using only past data):**

| Feature | How it's computed |
|---|---|
| `h2h_win_rate_t1` | Of all past matches between team1 and team2, what % did team1 win? |
| `overall_win_rate_t1` | Of all past matches team1 played (any opponent), what % did they win? |
| `overall_win_rate_t2` | Same for team2 |
| `venue_win_rate_t1` | Of all past matches team1 played at this specific venue, what % did they win? |
| `venue_win_rate_t2` | Same for team2 at this venue |
| `rolling_win_rate_t1` | team1's win rate in their last 5 matches (recent form) |
| `rolling_win_rate_t2` | Same for team2 |

All these functions use `before_date` — they only look at matches that happened *before* the current match date. This prevents data leakage.

```python
def h2h_win_rate(df_all, team1, team2, before_date):
    past = df_all[
        (df_all["date"] < before_date) &   # only past matches
        (... team1 vs team2 ...)
    ]
    if len(past) == 0:
        return 0.5   # no history → assume 50/50
    return (past["winner"] == team1).sum() / len(past)
```

If there's no history (e.g. a new team), it defaults to 0.5 (neutral). This is a safe fallback.

**Final engineered dataset:** 1076 rows × 15 columns (13 features + winner + date)

#### Step 4 — Time-based train/test split
```python
train_df = df[df["date"] < "2023-01-01"]   # 932 matches, 2008–2022
test_df  = df[df["date"] >= "2023-01-01"]  # 144 matches, 2023–2024
```

This is the correct way to split time-series data. A random split would let the model "see the future" during training (e.g. train on a 2024 match, test on a 2022 match). That would give falsely high accuracy.

#### Step 5 — Build sklearn Pipelines
```python
def build_sklearn_pipeline(numeric_cols, categorical_cols, estimator):
    numeric_pipe     = Pipeline([imputer → StandardScaler])
    categorical_pipe = Pipeline([imputer → OneHotEncoder])
    preproc = ColumnTransformer([numeric_pipe, categorical_pipe])
    return Pipeline([preproc, estimator])
```

A Pipeline chains preprocessing + model into one object. This means:
- Numeric columns (`h2h_win_rate`, `overall_win_rate`, etc.) → fill missing with median → scale to mean=0, std=1
- Categorical columns (`team1`, `team2`, `venue`, `toss_decision`) → fill missing with "unknown" → one-hot encode

One-hot encoding turns `team1 = "Mumbai Indians"` into a binary column `team1_Mumbai Indians = 1` and all other team columns = 0. This is how ML models handle text categories.

#### Step 6 — Compare 4 models
```python
candidates = {
    "Logistic Regression": ...,
    "Random Forest":       ...,
    "Gradient Boosting":   ...,
    "XGBoost":             ...,
}
```

Each model is trained on the 2008–2022 data and evaluated on 2023–2024 data. Cross-validation (5-fold) is also run on training data to check stability.

**XGBoost needs special handling** — it requires integer labels (0, 1, 2...) not string labels ("Mumbai Indians"). So a `LabelEncoder` converts team names to integers for XGBoost only.

```python
le = LabelEncoder()
le.fit(y_train)
y_train_enc = le.transform(y_train)  # "Mumbai Indians" → 7
```

For test data, teams that appear in test but not in train (e.g. a new franchise) get mapped to -1 and are excluded from accuracy calculation.

**Results:**
```
Logistic Regression   test=43.06%   cv=47.86%
Random Forest         test=47.22%   cv=52.68%
Gradient Boosting     test=54.86%   cv=45.07%  ← winner
XGBoost               test=53.47%   cv=44.53%
```

Gradient Boosting wins on test accuracy (the only metric that matters for real-world performance).

#### Step 7 — Feature importance
After picking the best model, it extracts which features contributed most to predictions:
```
overall_win_rate_t1        6.14%
overall_win_rate_t2        6.10%
team1_Mumbai Indians       5.12%
...
```
The win rate features and team identity are the strongest signals.

#### Step 8 — Save the bundle
```python
bundle = {
    "pipeline":      best_pipeline,   # the trained sklearn Pipeline
    "features":      feature_cols,    # list of feature names
    "target":        "winner",
    "is_classifier": True,
    "label_encoder": le,              # only for XGBoost, else None
    "best_model":    "Gradient Boosting",
    "metrics":       metrics,         # accuracy, CV scores, confusion matrix, etc.
    "teams":         teams,           # list of all 19 team names
    "team_index":    team_index,      # {"mi": "Mumbai Indians", ...}
}
joblib.dump(bundle, "model.joblib")
```

Everything needed to make predictions at runtime is packed into one file. `app.py` loads this and never touches the CSV again.

---

## 2. `build_qa_model.py` — Building the Q&A Retrieval Model

### What it does
Reads the CSV, generates 42,000+ question-answer pairs, fits a TF-IDF vectorizer on all questions, and saves everything to `qa_model.joblib`.

### Why this approach?
The alternative would be a classification model with 42,000+ classes (one per answer). That's impractical. Instead, TF-IDF + cosine similarity finds the closest matching question from a pre-built library and returns its answer.

### Step 1 — Generate Q&A pairs

#### Per-match facts (the bulk of the 42,000 pairs)
For every match in the dataset, it generates ~35 question variants all pointing to the same answer:
```python
ans = "Match 335982 | 2008-04-18 | Season 2008 | M Chinnaswamy Stadium, Bangalore
       Kolkata Knight Riders scored 205/3 (RR 9.92, PP 51, 4s 15, 6s 14, dots 45).
       Winner: Kolkata Knight Riders. Player of the Match: BB McCullum.
       Toss: Kolkata Knight Riders won and chose to bat."

questions = [
    "how many runs did kolkata knight riders score in match 335982",
    "who won match 335982",
    "player of the match in match 335982",
    "who won on 2008-04-18",
    "which stadium was the match on 2008-04-18",
    ... (35 more variants)
]
```

All 35 questions map to the same answer. This means the model can handle many ways of asking the same thing.

#### Aggregate stats
Pre-computed answers for questions like:
- "which team has most wins" → counts all wins per team from the full dataset
- "does toss matter" → computes `toss_win_match_win` column mean
- "highest score ever in ipl" → finds max `total_runs` row
- "average score by team" → groups by `batting_team`, computes mean `total_runs`

#### Head-to-head records
For every pair of teams (19 teams → 171 pairs), it generates 7 question variants:
```python
"head to head mumbai indians vs chennai super kings"
"head to head chennai super kings vs mumbai indians"
"how many times has mumbai indians beaten chennai super kings"
"record between mumbai indians and chennai super kings"
...
```

### Step 2 — Fit TF-IDF
```python
tfidf = TfidfVectorizer(ngram_range=(1, 3), min_df=1, analyzer="word")
Q_matrix = tfidf.fit_transform(questions)
# Q_matrix shape: (42432, 24246)
# 42432 questions × 24246 unique word/phrase tokens
```

TF-IDF converts each question into a vector of numbers. Words that appear in many questions get lower weight (they're not distinctive). Rare words get higher weight.

`ngram_range=(1, 3)` means it considers single words, 2-word phrases, and 3-word phrases. So "player of the match" is treated as a meaningful unit, not just 4 separate words.

### Step 3 — Save the bundle
```python
bundle = {
    "tfidf":     tfidf,       # the fitted vectorizer
    "Q_matrix":  Q_matrix,    # (42432 × 24246) sparse matrix of all questions
    "questions": questions,   # list of 42432 question strings
    "answers":   answers,     # list of 42432 answer strings (parallel to questions)
}
joblib.dump(bundle, "qa_model.joblib")
```

At query time, the user's question is vectorized with the same `tfidf`, then cosine similarity is computed against all 42432 rows of `Q_matrix`. The row with the highest similarity score returns its answer.

---

## 3. `app.py` — FastAPI Backend

### What it does
Loads both `.joblib` files and exposes 4 HTTP endpoints. This is the brain of the runtime system.

### Loading models (lazy, once)
```python
_bundle = None
_qa     = None

def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)  # loads model.joblib
    return _bundle

def get_qa():
    global _qa
    if _qa is None:
        _qa = joblib.load(QA_MODEL_PATH)   # loads qa_model.joblib
    return _qa
```

Models are loaded once on first request and cached in memory. Subsequent requests reuse the same loaded objects — no disk I/O on every call.

### Endpoints

#### `GET /health`
Just loads both models and returns `{"status": "ok"}`. Used to check if the server is ready.

#### `GET /model-info`
Returns metadata from `model.joblib`:
- target column, task type, feature names, team list
- accuracy, CV scores, top 10 features, confusion matrix, classification report

This is what `streamlit_app.py` calls on startup to populate the sidebar and metrics tab.

#### `POST /predict`
Takes a JSON record with all 13 feature values and runs it through the sklearn Pipeline:
```json
{
  "records": [{
    "team1": "Mumbai Indians",
    "team2": "Chennai Super Kings",
    "venue": "Wankhede Stadium",
    "season": 2024,
    "toss_winner_is_team1": 1,
    "toss_decision": "bat",
    "h2h_win_rate_t1": 0.54,
    "overall_win_rate_t1": 0.58,
    ...
  }]
}
```

The pipeline handles all preprocessing (imputation, scaling, one-hot encoding) internally. Returns predicted winner + win probabilities for all teams.

#### `POST /chat` — the main endpoint
Calls `handle_chat(message)` and returns the reply.

### Chat routing logic (`handle_chat`)

```python
def handle_chat(msg):
    msg_l = msg.strip().lower()

    # Route 1: winner prediction
    if any(w in msg_l for w in ("who will win", "bat against", "batting against", ...)):
        batting, bowling = extract_teams(msg_l)
        return predict_winner(batting, bowling)

    # Route 2: QA retrieval (everything else)
    answer, score = qa_answer(msg_l)
    if answer:
        return answer

    return "I'm not confident... try these examples"
```

Two routes, no hardcoded if/elif for specific questions:
- Questions about future match outcomes → `predict_winner()` → uses `model.joblib`
- All factual questions → `qa_answer()` → uses `qa_model.joblib`

### Team name extraction (`extract_teams`)
```python
def extract_teams(msg_l):
    team_index = bundle.get("team_index", {})
    found = [(msg_l.index(k), v) for k, v in team_index.items() if k in msg_l]
    found.sort()  # sort by position in the message
    # return first two unique teams found
```

It scans the message for any key in `team_index` (which includes abbreviations like "mi", "csk", "kkr"). The first team found becomes the batting team, the second becomes the bowling team.

### Winner prediction (`predict_winner`)
```python
def predict_winner(batting, bowling):
    sample = pd.DataFrame([{
        "team1": batting,
        "team2": bowling,
        "venue": "unknown",
        "season": 2024,
        "toss_winner_is_team1": 0,
        "toss_decision": "field",
        "h2h_win_rate_t1": 0.5,    # neutral defaults
        "overall_win_rate_t1": 0.5,
        ...
    }])
    pred = pipeline.predict(sample)[0]
    conf = predict_proba(sample) → get probability for predicted team
    return f"Predicted winner: {pred} (confidence: 64%)"
```

Since we don't know the actual venue/toss/form for a hypothetical future match, all the engineered features are set to neutral (0.5). The prediction is driven mainly by team identity (the one-hot encoded team columns).

### QA retrieval (`qa_answer`)
```python
def qa_answer(question, threshold=0.15):
    q_vec = tfidf.transform([question.lower()])          # vectorize user question
    sims  = cosine_similarity(q_vec, Q_matrix)[0]        # compare to all 42432 questions
    best  = int(np.argmax(sims))                         # find highest similarity
    score = float(sims[best])
    return (answers[best], score) if score >= threshold else (None, score)
```

If the best similarity score is below 0.15, it returns None (no confident answer found). The threshold prevents returning garbage answers for completely unrelated questions.

---

## 4. `streamlit_app.py` — Browser UI

### What it does
Provides a web interface with 3 tabs. It talks to `app.py` via HTTP — it never loads models directly.

### Startup
```python
@st.cache_data(ttl=60)
def fetch_info():
    return requests.get(f"{API}/model-info").json()
```

On load, it fetches model metadata from `/model-info` and caches it for 60 seconds. This populates the sidebar metrics and team dropdowns.

### Tab 1 — 💬 Chat
A chat interface. User types a message → POST to `/chat` → display reply.

Chat history is stored in `st.session_state.messages` so it persists across interactions within the same browser session.

### Tab 2 — 🔮 Predict
A form with dropdowns and number inputs for all match features. On submit, it POSTs to `/predict` and shows:
- The predicted winner
- A bar chart of win probabilities for the top 5 teams

Note: this tab sends raw match stats (runs, wickets, etc.) to `/predict`. But the trained model only uses the 13 pre-match features — any extra columns are silently ignored by the pipeline.

### Tab 3 — 📊 Metrics
Displays:
- Test accuracy, CV mean, CV std
- Full classification report as a table
- Confusion matrix as a table

### Sidebar
Always visible:
- Test accuracy and CV mean metrics
- Top 10 feature importance bar chart
- CV fold scores bar chart (if available)

---

## 5. `test_qa.py` — Verification Test Suite

### What it does
Runs 20 questions through `handle_chat()` and checks the answers against ground truth pulled directly from the CSV.

### Why this design is good
Ground truth is computed from the CSV at test runtime, not hardcoded:
```python
r = df[(df["match_id"] == 335982) & (df["innings"] == 1)].iloc[0]
check(
    "how many runs did kolkata knight riders score in match 335982",
    [int(r["total_runs"]), r["batting_team"]]  # pulled from CSV, not hardcoded
)
```

If the dataset is updated, the tests automatically use the new ground truth. No manual updating of expected values.

### The `check` function
```python
def check(q, expected_values, note=""):
    answer = handle_chat(q)
    missing = [str(v) for v in expected_values if str(v).lower() not in answer.lower()]
    passed  = len(missing) == 0
```

It checks that every expected value appears somewhere in the answer string. It doesn't require an exact match — just that the key facts are present.

### Test categories

**Q1–Q10: Per-match lookups** — verify specific match facts by match ID and date:
- runs scored, player of match, venue, toss winner, sixes, run rate, winner, powerplay score

**Q11–Q17: Aggregate stats** — verify computed statistics:
- most wins, toss impact percentage, head-to-head records, highest score, average score

**Q18–Q20: Winner predictions** — can't verify against CSV (future predictions), so just checks:
- the answer contains one of the two team names
- the answer contains the word "confidence"

---

## End-to-End Data Flow

```
CSV (ipl_2008_2024_complete.csv)
        │
        ├── train.py ──────────────────────────────► model.joblib
        │   • engineer pre-match features                  │
        │   • time-split: train 2008-2022                  │
        │   • compare 4 models                             │
        │   • save best pipeline + metadata                │
        │                                                  │
        └── build_qa_model.py ─────────────────────► qa_model.joblib
            • generate 42,432 Q&A pairs                    │
            • fit TF-IDF on all questions                  │
            • save tfidf + Q_matrix + answers              │
                                                           │
                                    app.py ◄───────────────┘
                                    • loads both .joblib files
                                    • /predict  → pipeline.predict()
                                    • /chat     → route to model or TF-IDF
                                         │
                                    streamlit_app.py
                                    • HTTP calls to app.py
                                    • Chat / Predict / Metrics UI
                                         │
                                    test_qa.py
                                    • calls handle_chat() directly
                                    • verifies answers vs CSV ground truth
```

---

## Output Explanation (from your terminal run)

### `python train.py` output

```
Shape : (2217, 28)       ← 2217 rows (2 per match), 28 columns
Engineered dataset shape: (1076, 15)  ← 1076 unique matches, 15 columns (13 features + winner + date)
Train : 932 matches (2008–2022)
Test  : 144 matches (2023–2024)
```

```
Logistic Regression   test=0.4306  cv=0.4786   ← 43% test accuracy
Random Forest         test=0.4722  cv=0.5268   ← 47% test accuracy
Gradient Boosting     test=0.5486  cv=0.4507   ← 54.86% ← BEST
XGBoost               test=0.5347  cv=0.4453   ← 53% test accuracy
```

The confusion matrix shows where the model gets confused. For example:
- `Royal Challengers Bengaluru` (2024 name) has 0% recall — the model was trained on "Royal Challengers Bangalore" (old name) and doesn't recognize the renamed team. This is a real data issue.
- Gujarat Titans has 94% recall — the model is very good at predicting GT wins, likely because GT was dominant in 2022–2023.

### `python build_qa_model.py` output

```
Total Q&A pairs: 42432    ← 1076 matches × ~35 questions + aggregates + H2H
Matrix shape: (42432, 24246)  ← 42432 questions × 24246 unique tokens
```

Quick test scores:
- Score 1.000 = exact match found (the question was in the training set verbatim)
- Score 0.578 = "highest score ever in ipl" — not an exact match but close enough

### `python test_qa.py` output

```
Results: 20/20 passed
```

All 17 factual questions return answers containing the correct values from the CSV. All 3 prediction questions return a valid team name with a confidence score.

---

## Key Design Decisions Summary

| Decision | Why |
|---|---|
| Pre-match features only | No data leakage — model can't use post-match stats |
| Time-based split | Correct for sequential data — no future leakage into training |
| TF-IDF retrieval for Q&A | 42,000+ unique answers makes classification impractical |
| 35 question variants per match | Handles different ways users phrase the same question |
| Default 0.5 for unknown history | Safe neutral fallback when no past data exists |
| Everything packed in .joblib | App runs with zero CSV dependency at runtime |
| Ground truth from CSV in tests | Tests stay valid if dataset is updated |
