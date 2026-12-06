"""Candidate models and baselines for both scenarios.

Each candidate is (pipeline, hyperparameter grid). Grids are tuned with
grouped cross-validation inside each training set (see evaluate.py).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocess import BINS, LABELS, RANDOM_STATE, build_preprocessor


class GradeRule(BaseEstimator, ClassifierMixin):
    """Rule-based baseline: give the category of a period grade directly.

    GradeRule("G2") predicts Low if G2 <= 9, Medium if 10-14, High if 15-20,
    i.e. "the final grade will be in the same band as the second-period grade".
    GradeRule("mean") uses the average of G1 and G2 instead.
    No learning happens; fit() only records the class labels.
    """

    def __init__(self, source: str = "G2"):
        self.source = source

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        return self

    def _grade(self, X):
        if self.source == "mean":
            return (X["G1"] + X["G2"]) / 2
        return X[self.source]

    def predict(self, X):
        g = np.asarray(self._grade(X), dtype=float)
        idx = np.digitize(g, [BINS[1] + 1, BINS[2] + 1])   # 0: <=9, 1: 10-14, 2: >=15
        return np.array(LABELS)[idx]

    def predict_proba(self, X):
        pred = self.predict(X)
        return (pred[:, None] == self.classes_[None, :]).astype(float)


def candidates(scenario: str, features: list[str]) -> dict:
    """Return {name: (pipeline, grid)} for a scenario."""
    pre = build_preprocessor(features)
    models = {
        "Baseline (most frequent)": (
            Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))]), None),
    }
    if scenario == "with_grades":
        models["Rule: G2 band"] = (GradeRule("G2"), None)
        models["Rule: mean of G1, G2"] = (GradeRule("mean"), None)

    models.update({
        "Decision Tree": (
            Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {"clf__max_depth": [3, 5, 8, None],
             "clf__min_samples_leaf": [5, 10, 20],
             "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (
            Pipeline([("pre", pre), ("clf", RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE, n_jobs=1))]),
            {"clf__max_depth": [6, 10, None],
             "clf__min_samples_leaf": [1, 5],
             "clf__class_weight": [None, "balanced"]}),
        # Two extra candidates tried as possible improvements
        "Logistic Regression": (
            Pipeline([("pre", build_preprocessor(features, scale=True)),
                      ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.1, 1.0, 10.0],
             "clf__class_weight": [None, "balanced"]}),
        "Gradient Boosting": (
            Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
                max_iter=200, early_stopping=False, random_state=RANDOM_STATE))]),
            {"clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [3, 6],
             "clf__class_weight": [None, "balanced"]}),
    })
    return models


BASELINES = {"Baseline (most frequent)", "Rule: G2 band", "Rule: mean of G1, G2"}

# Model selection rule (applied to results/cv_summary.csv from evaluate.py):
# learned models whose mean macro F1 is within TIE_MARGIN of the best are
# treated as tied, because that is far smaller than the fold-to-fold spread
# (sd ~0.02-0.04). Among tied models we keep the one that catches the most
# failing students (highest recall for Low), the main goal of an early warning.
TIE_MARGIN = 0.01


def select_model(summary, scenario: str, feature_set: str) -> str:
    d = summary[(summary["scenario"] == scenario) & (summary["feature_set"] == feature_set)
                & (~summary["model"].isin(BASELINES))]
    tied = d[d["f1_macro_mean"] >= d["f1_macro_mean"].max() - TIE_MARGIN]
    return tied.loc[tied["low_recall_mean"].idxmax(), "model"]
