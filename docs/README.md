# 🏏 IPL Match Predictor & Assistant

Predicts IPL match winners and answers natural language questions about IPL history.

- **ML model** — Gradient Boosting, 61.8% accuracy on 2023–2024 unseen data
- **Q&A system** — TF-IDF retrieval over 42,000+ question-answer pairs
- **API** — FastAPI backend
- **UI** — Streamlit frontend

<img width="1912" height="945" alt="image" src="https://github.com/user-attachments/assets/a6d81bac-2365-463a-90ee-f76c771ddc0d" />


---

## 📁 Project Structure

```
ipl-ai-assistant/
├── datasets/
│   └── ipl_2008_2024_complete.csv       ← Training data only (2,217 rows)
├── src/
│   ├── features.py                      ← Feature engineering logic
│   ├── train.py                         ← Model training (4 models tested)
│   ├── build_qa_model.py                ← Generates 42K+ Q&A pairs
│   ├── app.py                           ← FastAPI backend (3 endpoints)
│   └── streamlit_app.py                 ← Frontend UI (3 tabs)
├── models/
│   ├── model.joblib                     ← Trained ML pipeline (runtime)
│   ├── qa_model.joblib                  ← TF-IDF + answers (runtime)
│   └── metrics.json                     ← Performance metrics
└── tests/
    └── test_qa.py                       ← 22 ground-truth tests
```

---

## 🚀 Setup — Normal (Local)

### 1. Clone and create virtual environment

```bash
git clone <your-repo-url>
cd train-model

python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Place `ipl_2008_2024_complete.csv` inside the `datasets/` folder.

Download from Kaggle:
```bash
python download-dataset.py
```

Or manually from:
https://www.kaggle.com/datasets/suhanigupta04/ipl-dataset-20082024-with-match-features

### 4. Train the prediction model

```bash
python train.py --data-dir datasets/ --model-out model.joblib --metrics-out metrics.json
```

Expected output:
```
Train : 932 matches (2008–2022)
Test  : 144 matches (2023–2024)
✅ Best model: Gradient Boosting (test accuracy: 0.6181)
Model   saved → model.joblib
Metrics saved → metrics.json
```

### 5. Build the Q&A model

```bash
python build_qa_model.py
```

Expected output:
```
Total Q&A pairs: 42432
Matrix shape: (42432, 24246)
Saved → qa_model.joblib
```

### 6. Start the FastAPI backend

```bash
MODEL_PATH=model.joblib uvicorn app:app --host 127.0.0.1 --port 8000
```

API is now live at: http://127.0.0.1:8000

Check it:
```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

### 7. Start the Streamlit frontend

Open a second terminal:

```bash
source .venv/bin/activate
MODEL_PATH=model.joblib streamlit run streamlit_app.py
```

Open browser at: **http://localhost:8501**

### 8. Run tests (optional)

```bash
python test_qa.py
# Results: 22/22 passed
```

---

## 🐳 Setup — Docker

Docker runs only the FastAPI backend (port 8000).
The Streamlit UI runs locally and talks to the container.

### Prerequisites

- Docker installed: https://docs.docker.com/get-docker/
- `model.joblib` and `qa_model.joblib` must already exist (run steps 4 and 5 above first)

### 1. Build the image

```bash
docker build -t ipl-predictor .
```

### 2. Run the container

```bash
docker run -p 8000:8000 \
  -e MODEL_PATH=/app/model.joblib \
  -e QA_MODEL_PATH=/app/qa_model.joblib \
  ipl-predictor
```

API is now live at: http://localhost:8000

Check it:
```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

### 3. Run Streamlit locally pointing to the container

```bash
source .venv/bin/activate
MODEL_PATH=model.joblib streamlit run streamlit_app.py
```

Streamlit talks to `http://127.0.0.1:8000` — the container is listening there.

### 4. Stop the container

```bash
docker ps                        # find container ID
docker stop <container-id>
```

---

## 🔌 API Reference

### GET /health
```bash
curl http://127.0.0.1:8000/health
```
```json
{"status": "ok"}
```

### GET /model-info
```bash
curl http://127.0.0.1:8000/model-info
```
Returns model metadata, accuracy, top features, confusion matrix.

### POST /chat
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "how many sixes in match 335982"}'
```
```json
{"reply": "🔥 Sixes: 14"}
```

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "who will win if MI bat against CSK"}'
```
```json
{"reply": "🏏 Mumbai Indians vs Chennai Super Kings\n\n🏆 Predicted winner: Chennai Super Kings (confidence: 85%)"}
```
<img width="1912" height="945" alt="image" src="https://github.com/user-attachments/assets/6444eb10-bba2-457a-9699-41d17ccd0fa6" />



### POST /predict
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [{
      "team1": "Mumbai Indians",
      "team2": "Chennai Super Kings",
      "venue": "Wankhede Stadium",
      "season": 2024,
      "toss_winner_is_team1": 1,
      "toss_decision": "bat",
      "h2h_win_rate_t1": 0.54,
      "overall_win_rate_t1": 0.58,
      "overall_win_rate_t2": 0.56,
      "venue_win_rate_t1": 0.62,
      "venue_win_rate_t2": 0.45,
      "rolling_win_rate_t1": 0.6,
      "rolling_win_rate_t2": 0.4
    }]
  }'
```
```json
{
  "predictions": ["Mumbai Indians"],
  "probabilities": [{"Mumbai Indians": 0.61, "Chennai Super Kings": 0.39}]
}
```

<img width="1917" height="930" alt="image" src="https://github.com/user-attachments/assets/b8d1f18f-b78a-4e0a-bfb5-6d4568c918cb" />

<img width="1917" height="943" alt="image" src="https://github.com/user-attachments/assets/f9b89569-9227-40db-82ba-b3367f4444cc" />

---

## 💬 What You Can Ask

### Match facts (by match ID or date)
```
how many runs did KKR score in match 335982
who won match 335982
what was the run rate in match 335982
how many sixes in match 335982
powerplay score in match 335982
who was player of the match in match 335982
who won the toss in match 335982
which stadium was match 335982
tell me about match 335982

who won on 2024-03-27
which stadium was the match on 2008-04-18
```

<img width="1918" height="855" alt="image" src="https://github.com/user-attachments/assets/230ba687-003b-43ae-a47d-cb8e721f5ad5" />


### Aggregate stats
```
which team has most wins
highest score ever in ipl
average score by team
does toss matter
```

### Head to head
```
head to head Mumbai Indians vs Chennai Super Kings
head to head KKR vs RCB
```

### Winner prediction
```
who will win if MI bat against CSK
who will win if KKR bat against RCB
who will win if SRH bat against Rajasthan Royals
```

---

## 📊 Model Performance

| Model | Test Accuracy | CV Mean |
|---|---|---|
| Logistic Regression | 46.53% | 48.93% |
| Random Forest | 50.69% | 53.43% |
| **Gradient Boosting** ✅ | **61.81%** | **48.29%** |
| XGBoost | 58.33% | 47.11% |

Train: 2008–2022 (932 matches) — Test: 2023–2024 (144 matches)

**Why 61% is good:** IPL is highly unpredictable. Expert analysts average ~55–60%. This model uses only pre-match information — no post-match stats.

---

## ⚠️ Known Limitations

- Predictions use the last known historical match between two teams as the feature baseline — no real-time data
- Q&A only works well for questions that closely match trained templates
- No player injury, pitch condition, or weather data
- Static model — does not update automatically as new matches are played

---

## 📦 Dependencies

```
pandas>=1.5
scikit-learn>=1.2
xgboost>=1.7
joblib>=1.2
numpy>=1.23
fastapi>=0.100
uvicorn>=0.23
streamlit>=1.28
requests>=2.28
```
