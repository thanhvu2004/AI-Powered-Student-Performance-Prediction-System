"""Optional: check that the approach carries over to a second, larger dataset.

Dataset: "Predict Students' Dropout and Academic Success" (Realinho et al., 2022,
Data 7(11):146, https://doi.org/10.3390/data7110146). 4,424 students from a
Portuguese higher-education institution, outcome Dropout / Enrolled / Graduate.

Get it from https://archive.ics.uci.edu/dataset/697 (Download), unzip, and save
the CSV as  data/dropout.csv  (semicolon-separated, as provided by UCI).

The same two-model design as the main project:
  * enrollment     - only what is known when the student enrolls
  * first_semester - plus the 1st-semester results (the "mid-term" model)
The same methods: repeated stratified 5-fold CV (5 seeds), tuning inside each
training part, mean +/- sd, a majority-class baseline and, for the semester
model, a simple rule baseline. Sensitive attributes are left out as in the
main project. Each row is a different student, so no grouping is needed.

Outputs: results/dropout_cv_summary.csv, results/dropout_fold_scores.csv

Run:  python external_dropout.py           (about 10-20 minutes)
      python external_dropout.py --quick   (2 repeats)
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # avoids a joblib warning on Windows
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocess import RANDOM_STATE, USE_PARENT_EDUCATION

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "dropout.csv"
RESULTS = ROOT / "results"
LABELS = ["Dropout", "Enrolled", "Graduate"]

# Left out on purpose, as in the main project: sensitive or not something the
# student can change (gender, nationality, marital status, parents' jobs).
EXCLUDED = ["Gender", "Nacionality", "Marital status", "International",
            "Mother's occupation", "Father's occupation"]
PARENT_EDUCATION = ["Mother's qualification", "Father's qualification"]
NOMINAL = ["Application mode", "Course", "Previous qualification"]  # coded categories
SEM1 = ["Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"]


def load():
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found. Download the dataset from "
                         "https://archive.ics.uci.edu/dataset/697 and save the CSV there.")
    df = pd.read_csv(DATA, sep=";")
    df.columns = [c.strip() for c in df.columns]      # one UCI column name ends in a tab
    if "Nationality" in df.columns:                    # spelling differs between versions
        df = df.rename(columns={"Nationality": "Nacionality"})
    return df


def scenario_features(df):
    semester = [c for c in df.columns if c.startswith("Curricular units")]
    base = [c for c in df.columns if c not in semester + EXCLUDED + ["Target"]]
    if not USE_PARENT_EDUCATION:
        base = [c for c in base if c not in PARENT_EDUCATION]
    return {"enrollment": base, "first_semester": base + SEM1}


class NoUnitsPassedRule(BaseEstimator, ClassifierMixin):
    """Rule baseline for the semester model: no 1st-semester units approved ->
    Dropout, otherwise Graduate (the analogue of the G2 rule)."""

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict(self, X):
        return np.where(X["Curricular units 1st sem (approved)"] == 0, "Dropout", "Graduate")

    def predict_proba(self, X):
        p = self.predict(X)
        return (p[:, None] == self.classes_[None, :]).astype(float)


def preprocessor(features, scale=False):
    nom = [c for c in features if c in NOMINAL]
    other = [c for c in features if c not in NOMINAL]
    return ColumnTransformer([("nom", OneHotEncoder(handle_unknown="ignore", min_frequency=10), nom),
                              ("num", StandardScaler() if scale else "passthrough", other)],
                             verbose_feature_names_out=False,
                             sparse_threshold=0)   # dense: HistGradientBoosting rejects sparse input


def candidates(scenario, features):
    pre = preprocessor(features)
    models = {"Baseline (most frequent)": (DummyClassifier(strategy="most_frequent"), None)}
    if scenario == "first_semester":
        models["Rule: no 1st-sem units passed"] = (NoUnitsPassedRule(), None)
    models.update({
        "Decision Tree": (Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
                          {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [10, 30],
                           "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (Pipeline([("pre", pre), ("clf", RandomForestClassifier(
                              n_estimators=300, random_state=RANDOM_STATE, n_jobs=1))]),
                          {"clf__max_depth": [10, None], "clf__min_samples_leaf": [1, 5],
                           "clf__class_weight": [None, "balanced"]}),
        "Logistic Regression": (Pipeline([("pre", preprocessor(features, scale=True)),
                                          ("clf", LogisticRegression(max_iter=3000))]),
                                {"clf__C": [0.1, 1.0], "clf__class_weight": [None, "balanced"]}),
        "Gradient Boosting": (Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
                                  max_iter=200, early_stopping=False, random_state=RANDOM_STATE))]),
                              {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, None],
                               "clf__class_weight": [None, "balanced"]}),
    })
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]

    df = load()
    y = df["Target"].astype(str).str.strip()
    print(f"Rows: {len(df)}\nOutcome:\n{y.value_counts().reindex(LABELS)}\n")
    rows = []
    for scenario, feats in scenario_features(df).items():
        X = df[feats]
        for name, (model, grid) in candidates(scenario, feats).items():
            for seed in seeds:
                outer = StratifiedKFold(5, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(outer.split(X, y)):
                    if grid is None:
                        est = clone(model).fit(X.iloc[tr], y.iloc[tr])
                    else:
                        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
                        est = GridSearchCV(clone(model), grid, cv=inner, scoring="f1_macro",
                                           n_jobs=-1).fit(X.iloc[tr], y.iloc[tr]).best_estimator_
                    p, t = est.predict(X.iloc[te]), y.iloc[te]
                    rows.append({"scenario": scenario, "model": name, "seed": seed, "fold": fold,
                                 "accuracy": accuracy_score(t, p),
                                 "f1_macro": f1_score(t, p, average="macro", zero_division=0),
                                 "dropout_recall": recall_score(t, p, labels=["Dropout"], average="macro", zero_division=0),
                                 "dropout_precision": precision_score(t, p, labels=["Dropout"], average="macro", zero_division=0)})
            s = pd.DataFrame([r for r in rows if r["scenario"] == scenario and r["model"] == name])
            print(f"{scenario:14s} {name:30s} F1 = {s.f1_macro.mean():.3f} ± {s.f1_macro.std(ddof=1):.3f}", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "dropout_fold_scores.csv", index=False)
    metrics = ["accuracy", "f1_macro", "dropout_recall", "dropout_precision"]
    g = folds.groupby(["scenario", "model"], sort=False)[metrics]
    summary = g.mean().round(3).add_suffix("_mean").join(g.std(ddof=1).round(3).add_suffix("_sd")).reset_index()
    summary.to_csv(RESULTS / "dropout_cv_summary.csv", index=False)
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
