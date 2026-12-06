"""Optional: test the approach on a much larger dataset, the Open University
Learning Analytics Dataset (OULAD; Kuzilek, Hlosta & Zdrahal, 2017, Scientific
Data 4:170171, https://doi.org/10.1038/sdata.2017.171). 32,593 student-course
registrations at the UK Open University (2013-2014), CC-BY 4.0.

Get it from https://analyse.kmi.open.ac.uk/open_dataset and unzip the CSV files
into  data/oulad/  (studentInfo.csv, studentRegistration.csv, assessments.csv,
studentAssessment.csv, studentVle.csv, courses.csv).

Same design as the main project:
  * Target with three levels: Low = Fail or Withdrawn, Medium = Pass,
    High = Distinction.
  * start   - what is known when the course starts (day 0): registration data
              and online activity before the start.
  * day_60  - after the first 60 days: adds assessment scores submitted so far
              and online activity (the analogue of knowing G1 and G2).
  * Students who withdrew before day 0 (or before day 60 for the second model)
    are left out, because their outcome is already known at that point.
  * Grouped by student: about 3,500 students took more than one course, and all
    their rows stay in the same fold.
  * Repeated grouped 5-fold CV (3 seeds), tuning inside each training part,
    mean +/- sd, majority baseline and, for day_60, a rule baseline using the
    average assessment score so far.
  * Sensitive attributes are not inputs: gender, region, disability and the
    deprivation index (imd_band, the analogue of parents' education). They are
    used afterwards to compare errors between groups.

The first run summarises studentVle.csv (10.6 million rows) into
data/oulad/clicks_summary.csv; later runs reuse that file.

Outputs: results/oulad_cv_summary.csv, results/oulad_fold_scores.csv,
         results/oulad_fairness.csv

Run:  python external_oulad.py           (about 30-60 minutes)
      python external_oulad.py --quick   (1 repeat)
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # avoids a joblib warning on Windows
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "oulad"
RESULTS = ROOT / "results"
CUTOFF = 60                       # day of the "mid-course" model
LABELS = ["Low", "Medium", "High"]
OUTCOME = {"Fail": "Low", "Withdrawn": "Low", "Pass": "Medium", "Distinction": "High"}
KEY = ["code_module", "code_presentation", "id_student"]
EDUCATION = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
             "HE Qualification": 3, "Post Graduate Qualification": 4}
AGE = {"0-35": 0, "35-55": 1, "55<=": 2}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def clicks_summary():
    """Per student and course run: clicks and active days before the start,
    in days 0..CUTOFF-1, and in the last two weeks before the cutoff."""
    cache = DATA / "clicks_summary.csv"
    if cache.exists():
        return pd.read_csv(cache)
    print("Summarising studentVle.csv (first run only, a few minutes)...", flush=True)
    parts = []
    reader = pd.read_csv(DATA / "studentVle.csv", chunksize=2_000_000,
                         usecols=KEY + ["date", "sum_click"],
                         dtype={"code_module": "category", "code_presentation": "category",
                                "id_student": "int32", "date": "int16", "sum_click": "int32"})
    for chunk in reader:
        chunk = chunk[chunk["date"] < CUTOFF]
        chunk["period"] = np.select(
            [chunk["date"] < 0, chunk["date"] >= CUTOFF - 14], ["pre", "late"], "early")
        daily = chunk.groupby(KEY + ["period", "date"], observed=True)["sum_click"].sum().reset_index()
        parts.append(daily)
    daily = pd.concat(parts).groupby(KEY + ["period", "date"], observed=True)["sum_click"].sum().reset_index()
    g = daily.groupby(KEY + ["period"], observed=True)["sum_click"].agg(["sum", "count"]).unstack("period")
    g.columns = [f"{stat}_{period}" for stat, period in g.columns]
    g = g.reindex(columns=[f"{s}_{p}" for s in ("sum", "count") for p in ("pre", "early", "late")]).fillna(0)
    out = pd.DataFrame(index=g.index)
    out["clicks_before_start"] = g["sum_pre"]
    out["active_days_before_start"] = g["count_pre"]
    out["clicks_first_60"] = g["sum_early"] + g["sum_late"]
    out["active_days_first_60"] = g["count_early"] + g["count_late"]
    out["clicks_last_2_weeks"] = g["sum_late"]
    out = out.reset_index()
    out.to_csv(cache, index=False)
    return out


def assessments_summary():
    """Assessments (not the final exam) due before the cutoff: how many were due,
    how many were submitted before the cutoff, and their average score."""
    a = pd.read_csv(DATA / "assessments.csv")
    sa = pd.read_csv(DATA / "studentAssessment.csv")
    a = a[(a["assessment_type"] != "Exam") & (a["date"] < CUTOFF)]
    due = a.groupby(["code_module", "code_presentation"]).size().rename("assessments_due").reset_index()
    sub = sa.merge(a[["id_assessment", "code_module", "code_presentation"]], on="id_assessment")
    sub = sub[sub["date_submitted"] < CUTOFF]
    s = sub.groupby(KEY).agg(assessments_submitted=("score", "size"),
                             avg_score_so_far=("score", "mean")).reset_index()
    return due, s


def load():
    if not (DATA / "studentInfo.csv").exists():
        raise SystemExit(f"{DATA} not found. Download OULAD from "
                         "https://analyse.kmi.open.ac.uk/open_dataset and unzip it there.")
    info = pd.read_csv(DATA / "studentInfo.csv")
    reg = pd.read_csv(DATA / "studentRegistration.csv")
    df = info.merge(reg, on=KEY, how="left")
    df["performance"] = df["final_result"].map(OUTCOME)
    df["presentation_month"] = df["code_presentation"].str[-1]        # B = February, J = October
    df["education_level"] = df["highest_education"].map(EDUCATION)
    df["age_group"] = df["age_band"].map(AGE)
    df["days_registered_before_start"] = -df["date_registration"]

    clicks = clicks_summary()
    df = df.merge(clicks, on=KEY, how="left")
    due, sub = assessments_summary()
    df = df.merge(due, on=["code_module", "code_presentation"], how="left").merge(sub, on=KEY, how="left")
    for c in ["clicks_before_start", "active_days_before_start", "clicks_first_60",
              "active_days_first_60", "clicks_last_2_weeks", "assessments_due", "assessments_submitted"]:
        df[c] = df[c].fillna(0)
    df["assessments_missed"] = (df["assessments_due"] - df["assessments_submitted"]).clip(lower=0)
    df["nothing_submitted"] = (df["assessments_submitted"] == 0).astype(int)
    df["avg_score_so_far"] = df["avg_score_so_far"].fillna(0)
    return df


START_FEATURES = ["code_module", "presentation_month", "age_group", "education_level",
                  "num_of_prev_attempts", "studied_credits", "days_registered_before_start",
                  "clicks_before_start", "active_days_before_start"]
DAY60_FEATURES = START_FEATURES + ["clicks_first_60", "active_days_first_60", "clicks_last_2_weeks",
                                   "assessments_submitted", "assessments_missed", "nothing_submitted",
                                   "avg_score_so_far"]
CATEGORICAL = ["code_module", "presentation_month"]


def scenario_data(df, scenario):
    """Rows for a scenario: drop students already withdrawn at that point."""
    day = 0 if scenario == "start" else CUTOFF
    keep = df["date_unregistration"].isna() | (df["date_unregistration"] > day)
    d = df[keep].reset_index(drop=True)
    feats = START_FEATURES if scenario == "start" else DAY60_FEATURES
    return d, d[feats], d["performance"], d["id_student"]


# ---------------------------------------------------------------------------
# Models (same families as the main project)
# ---------------------------------------------------------------------------
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402


class ScoreRule(BaseEstimator, ClassifierMixin):
    """Rule baseline for day 60: nothing submitted or average score below 40
    (the OU pass mark) -> Low, 40-79 -> Medium, 80 or more -> High."""

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict(self, X):
        s = np.where(X["nothing_submitted"] == 1, 0, X["avg_score_so_far"])
        return np.array(LABELS)[np.digitize(s, [40, 80])]

    def predict_proba(self, X):
        p = self.predict(X)
        return (p[:, None] == self.classes_[None, :]).astype(float)


def preprocessor(features, scale=False):
    cat = [c for c in features if c in CATEGORICAL]
    num = [c for c in features if c not in CATEGORICAL]
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                              ("num", Pipeline(num_steps), num)],
                             verbose_feature_names_out=False, sparse_threshold=0)


BASELINES = {"Baseline (most frequent)", "Rule: average score so far"}


def candidates(scenario, features):
    pre = preprocessor(features)
    models = {"Baseline (most frequent)": (DummyClassifier(strategy="most_frequent"), None)}
    if scenario == "day_60":
        models["Rule: average score so far"] = (ScoreRule(), None)
    models.update({
        "Decision Tree": (Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(random_state=42))]),
                          {"clf__max_depth": [6, 12], "clf__min_samples_leaf": [20, 100],
                           "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (Pipeline([("pre", pre), ("clf", RandomForestClassifier(
                              n_estimators=200, random_state=42, n_jobs=1))]),
                          {"clf__max_depth": [12, None], "clf__min_samples_leaf": [5, 20],
                           "clf__class_weight": [None, "balanced"]}),
        "Logistic Regression": (Pipeline([("pre", preprocessor(features, scale=True)),
                                          ("clf", LogisticRegression(max_iter=3000))]),
                                {"clf__C": [0.1, 1.0], "clf__class_weight": [None, "balanced"]}),
        "Gradient Boosting": (Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
                                  max_iter=300, early_stopping=False, random_state=42))]),
                              {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [4, None],
                               "clf__class_weight": [None, "balanced"]}),
    })
    return models


def metrics(t, p):
    return {"accuracy": accuracy_score(t, p),
            "f1_macro": f1_score(t, p, average="macro", zero_division=0),
            "low_recall": recall_score(t, p, labels=["Low"], average="macro", zero_division=0),
            "low_precision": precision_score(t, p, labels=["Low"], average="macro", zero_division=0)}


def group_errors(d, pred, model, scenario, seed):
    """Low recall and false-alarm rate by gender, disability and deprivation."""
    groups = {"gender": d["gender"].map({"F": "female", "M": "male"}),
              "disability": d["disability"].map({"Y": "declared disability", "N": "no disability"}),
              "deprivation": np.where(d["imd_band"].isin(["0-10%", "10-20", "20-30%"]),
                                      "most deprived 30%", "other")}
    rows = []
    t = d["performance"].to_numpy()
    for attr, g in groups.items():
        g = np.asarray(g)
        for value in pd.unique(g):
            m = g == value
            low, flag = t[m] == "Low", pred[m] == "Low"
            rows.append({"scenario": scenario, "model": model, "seed": seed, "attribute": attr,
                         "group": value, "n": int(m.sum()), "actual_low_share": low.mean(),
                         "low_recall": (flag & low).sum() / max(low.sum(), 1),
                         "false_alarm_rate": (flag & ~low).sum() / max((~low).sum(), 1)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 repeat instead of 3")
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]
    RESULTS.mkdir(exist_ok=True)

    df = load()
    print(f"Registrations: {len(df)}, students: {df['id_student'].nunique()}")
    fold_rows, fair_rows = [], []
    for scenario in ["start", "day_60"]:
        d, X, y, groups = scenario_data(df, scenario)
        print(f"\n## {scenario}: {len(d)} registrations still enrolled, "
              f"{y.value_counts(normalize=True).reindex(LABELS).round(3).to_dict()}", flush=True)
        for name, (model, grid) in candidates(scenario, list(X.columns)).items():
            for seed in seeds:
                outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                oof = np.empty(len(d), dtype=object)
                for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
                    if grid is None:
                        est = clone(model).fit(X.iloc[tr], y.iloc[tr])
                    else:
                        inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
                        est = GridSearchCV(clone(model), grid, cv=inner, scoring="f1_macro", n_jobs=-1
                                           ).fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr]).best_estimator_
                    oof[te] = est.predict(X.iloc[te])
                    fold_rows.append({"scenario": scenario, "model": name, "seed": seed, "fold": fold,
                                      **metrics(y.iloc[te], oof[te])})
                if name not in BASELINES:
                    fair_rows += group_errors(d, oof, name, scenario, seed)
            s = pd.DataFrame([r for r in fold_rows if r["scenario"] == scenario and r["model"] == name])
            print(f"{scenario:7s} {name:28s} F1 = {s.f1_macro.mean():.3f} ± {s.f1_macro.std(ddof=1):.3f}"
                  f"   Low recall {s.low_recall.mean():.2f}, precision {s.low_precision.mean():.2f}", flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RESULTS / "oulad_fold_scores.csv", index=False)
    cols = ["accuracy", "f1_macro", "low_recall", "low_precision"]
    g = folds.groupby(["scenario", "model"], sort=False)[cols]
    summary = g.mean().round(3).add_suffix("_mean").join(g.std(ddof=1).round(3).add_suffix("_sd")).reset_index()
    summary.to_csv(RESULTS / "oulad_cv_summary.csv", index=False)
    fair = (pd.DataFrame(fair_rows).groupby(["scenario", "model", "attribute", "group"], sort=False)
            [["n", "actual_low_share", "low_recall", "false_alarm_rate"]].mean().round(3).reset_index())
    fair.to_csv(RESULTS / "oulad_fairness.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", summary.to_string(index=False))
    print("\nErrors by group (Random Forest):\n",
          fair[fair["model"] == "Random Forest"].to_string(index=False))


if __name__ == "__main__":
    main()
