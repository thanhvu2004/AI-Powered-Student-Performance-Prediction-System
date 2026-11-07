"""Milestone check: does the math/Portuguese student overlap inflate results?

About 382 students appear in BOTH data files (UCI documents this). With a plain
random split, one subject's row can be in training while the same student's other
row is in the test set, which may make results look better than they are.

This script compares 5-fold cross-validation with:
  - StratifiedKFold        (rows split at random, current approach)
  - StratifiedGroupKFold   (all rows of one student kept in the same fold)

Run:  python leakage_check.py
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocess import RANDOM_STATE, SCENARIOS, build_preprocessor, clean_data, load_data

RESULTS = Path(__file__).parent / "results"

# Attributes UCI suggests for matching the same student across the two files
ID_KEY = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
          "Mjob", "Fjob", "reason", "nursery", "internet"]


def student_ids(df: pd.DataFrame) -> pd.Series:
    return df[ID_KEY].astype(str).agg("|".join, axis=1).factorize()[0]


def main():
    raw = load_data()
    df = clean_data(raw)
    # clean_data converts 'internet' to 0/1; that is still a consistent key
    groups = student_ids(df)
    print(f"Rows: {len(df)}   distinct students (approx.): {len(set(groups))}")

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced", random_state=RANDOM_STATE,
                                                n_jobs=-1),
    }
    splitters = {
        "random split": (StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), None),
        "group split": (StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE), groups),
    }

    rows = []
    for scenario, features in SCENARIOS.items():
        X, y = df[features], df["performance"]
        for mname, clf in models.items():
            for sname, (cv, g) in splitters.items():
                pipe = Pipeline([("pre", build_preprocessor(features)), ("clf", clf)])
                s = cross_val_score(pipe, X, y, cv=cv, groups=g, scoring="f1_macro", n_jobs=-1)
                rows.append({"scenario": scenario, "model": mname, "split": sname,
                             "f1_macro_mean": s.mean(), "f1_macro_std": s.std()})
                print(f"{scenario:12s} {mname:14s} {sname:13s} F1={s.mean():.3f} ± {s.std():.3f}")

    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / "leakage_check.csv", index=False)
    print("\nSaved results/leakage_check.csv")


if __name__ == "__main__":
    main()
