import warnings
warnings.filterwarnings("ignore")
import argparse
import json
import joblib
import os
import glob
import pathlib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

from features import engineer_features, normalize_teams, TEAM_NAME_MAP, HISTORY_COLS

COMMON_TARGETS = ["winner", "match_winner", "result", "won_by"]


def find_csv(data_dir):
    data_dir = pathlib.Path(data_dir).resolve()
    files = glob.glob(str(data_dir / "**" / "*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No CSV found in {data_dir}")
    files.sort(key=os.path.getsize, reverse=True)
    return files[0]


def infer_target(df):
    cols = [c.lower() for c in df.columns]
    for t in COMMON_TARGETS:
        if t in cols:
            return df.columns[cols.index(t)]
    return None


def build_team_index(df):
    team_cols = [c for c in df.columns if "team" in c.lower() or "winner" in c.lower()]
    teams = set()
    for col in team_cols:
        teams.update(df[col].dropna().unique().tolist())
    lookup = {}
    for team in sorted(teams):
        canonical = str(team)
        lookup[canonical.lower()] = canonical
        abbr = "".join(w[0] for w in canonical.split()).lower()
        if abbr not in lookup:
            lookup[abbr] = canonical
        for word in canonical.split():
            if len(word) > 2:
                lookup[word.lower()] = canonical
    return lookup


def build_sklearn_pipeline(numeric_cols, categorical_cols, estimator):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse=False)),
    ])
    preproc = ColumnTransformer([
        ("num", numeric_pipe,     numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])
    return Pipeline([("preproc", preproc), ("estimator", estimator)])


def section(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",    required=True)
    parser.add_argument("--target",      default=None)
    parser.add_argument("--model-out",   default="../models/model.joblib")
    parser.add_argument("--metrics-out", default="../models/metrics.json")
    args = parser.parse_args()

    # ── Load ──────────────────────────────────────────────
    section("Loading Data")
    csv_path = find_csv(args.data_dir)
    print(f"File  : {csv_path}")
    df_raw = pd.read_csv(csv_path)
    df_raw["date"] = pd.to_datetime(df_raw["date"])   # keep as datetime, not string
    df_raw = normalize_teams(df_raw)
    print(f"Shape : {df_raw.shape}")

    target = args.target or infer_target(df_raw)
    if not target:
        raise RuntimeError("Could not infer target. Pass --target <column>")
    print(f"Target: {target}")

    team_index = build_team_index(df_raw)
    teams      = sorted(set(team_index.values()))

    # ── Feature Engineering ───────────────────────────────
    section("Feature Engineering (pre-match only)")
    engineered_df = engineer_features(df_raw)          # computed ONCE, reused below
    print(f"Engineered dataset shape: {engineered_df.shape}")
    print(f"Features: {[c for c in engineered_df.columns if c not in ('winner','date')]}")

    # ── Time-based split ──────────────────────────────────
    section("Time-Based Train/Test Split")
    split_date = pd.Timestamp("2023-01-01")
    train_df = engineered_df[engineered_df["date"] < split_date].drop(columns=["date"])
    test_df  = engineered_df[engineered_df["date"] >= split_date].drop(columns=["date"])
    print(f"Train : {len(train_df)} matches (2008–2022)")
    print(f"Test  : {len(test_df)}  matches (2023–2024)")

    feature_cols     = [c for c in train_df.columns if c != "winner"]
    numeric_cols     = train_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = train_df[feature_cols].select_dtypes(include=["object"]).columns.tolist()

    X_train, y_train = train_df[feature_cols], train_df["winner"]
    X_test,  y_test  = test_df[feature_cols],  test_df["winner"]

    # encode labels for XGBoost — must be contiguous 0..N on training classes
    le = LabelEncoder()
    le.fit(y_train)

    def safe_transform(le, y):
        known = set(le.classes_)
        return np.array([le.transform([v])[0] if v in known else -1 for v in y])

    y_train_enc = le.transform(y_train)
    y_test_enc  = safe_transform(le, y_test)

    # ── Model Comparison ──────────────────────────────────
    section("Model Comparison")
    candidates = {
        "Logistic Regression": build_sklearn_pipeline(
            numeric_cols, categorical_cols,
            LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", multi_class="multinomial")
        ),
        "Random Forest": build_sklearn_pipeline(
            numeric_cols, categorical_cols,
            RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        ),
        "Gradient Boosting": build_sklearn_pipeline(
            numeric_cols, categorical_cols,
            GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
        ),
        "XGBoost": build_sklearn_pipeline(
            numeric_cols, categorical_cols,
            XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                          use_label_encoder=False, eval_metric="mlogloss",
                          random_state=42, n_jobs=-1)
        ),
    }

    results = {}
    best_name, best_score, best_pipeline = None, -1, None

    for name, pipeline in candidates.items():
        if name == "XGBoost":
            pipeline.fit(X_train, y_train_enc)
            preds_enc = pipeline.predict(X_test)
            preds     = le.inverse_transform(preds_enc)
            acc       = accuracy_score(y_test_enc, preds_enc)
            cv        = cross_val_score(pipeline, X_train, y_train_enc, cv=5,
                                        scoring="accuracy", n_jobs=-1)
        else:
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            acc   = accuracy_score(y_test, preds)
            cv    = cross_val_score(pipeline, X_train, y_train, cv=5,
                                    scoring="accuracy", n_jobs=-1)

        results[name] = {"test_acc": round(acc, 4), "cv_mean": round(cv.mean(), 4),
                         "cv_std": round(cv.std(), 4)}
        print(f"  {name:<25} test={acc:.4f}  cv={cv.mean():.4f}±{cv.std():.4f}")

        if acc > best_score:
            best_score    = acc
            best_name     = name
            best_pipeline = pipeline
            best_preds    = preds
            best_y_test   = y_test if name != "XGBoost" else le.inverse_transform(y_test_enc)

    print(f"\n  ✅ Best model: {best_name} (test accuracy: {best_score:.4f})")

    # ── Evaluation ────────────────────────────────────────
    section(f"Evaluation — {best_name}")
    print(classification_report(best_y_test, best_preds, zero_division=0))
    labels = sorted(engineered_df["winner"].unique())
    cm     = confusion_matrix(best_y_test, best_preds, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    # ── Feature Importances ───────────────────────────────
    section("Feature Importances")
    top10 = pd.Series(dtype=float)
    try:
        estimator = best_pipeline.named_steps["estimator"]
        ohe_cols  = []
        try:
            ohe      = best_pipeline.named_steps["preproc"].named_transformers_["cat"].named_steps["ohe"]
            cat_feat = best_pipeline.named_steps["preproc"].transformers_[1][2]
            ohe_cols = ohe.get_feature_names_out(cat_feat).tolist()
        except Exception as e:
            print(f"  Warning: could not extract OHE feature names: {e}")
        num_feat  = best_pipeline.named_steps["preproc"].transformers_[0][2]
        all_names = list(num_feat) + ohe_cols
        imps      = estimator.feature_importances_
        if len(imps) == len(all_names):
            fi    = pd.Series(imps, index=all_names).sort_values(ascending=False)
            top10 = fi.head(10)
            for feat, imp in top10.items():
                print(f"  {feat:<45} {imp:.4f}")
    except Exception as e:
        print(f"  Warning: could not compute feature importances: {e}")

    # ── Metrics ───────────────────────────────────────────
    best_cv = results[best_name]
    metrics = {
        "target":        "winner",
        "task":          "classification",
        "best_model":    best_name,
        "train_size":    len(X_train),
        "test_size":     len(X_test),
        "train_seasons": "2008–2022",
        "test_seasons":  "2023–2024",
        "accuracy":      round(best_score, 4),
        "cv_mean":       best_cv["cv_mean"],
        "cv_std":        best_cv["cv_std"],
        "cv_scores":     [],
        "all_models":    results,
        "classification_report": classification_report(
            best_y_test, best_preds, output_dict=True, zero_division=0),
        "confusion_matrix":        cm.tolist(),
        "confusion_matrix_labels": [str(l) for l in labels],
        "top10_features": {k: round(float(v), 4) for k, v in top10.items()} if len(top10) else {},
        "feature_cols":   feature_cols,
    }

    # ── Save ──────────────────────────────────────────────
    section("Saving")
    bundle = {
        "pipeline":      best_pipeline,
        "features":      feature_cols,
        "target":        "winner",
        "is_classifier": True,
        "label_encoder": le if best_name == "XGBoost" else None,
        "best_model":    best_name,
        "metrics":       metrics,
        "teams":         teams,
        "team_index":    team_index,
        "team_name_map": TEAM_NAME_MAP,
        # engineered_df already computed above — reuse it, no second call
        "history_df":    engineered_df[HISTORY_COLS],
    }
    joblib.dump(bundle, args.model_out)
    print(f"Model   saved → {args.model_out}")

    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {args.metrics_out}")


if __name__ == "__main__":
    main()
