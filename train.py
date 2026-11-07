from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocess import LABELS, RANDOM_STATE, SCENARIOS, build_preprocessor, prepare_data

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_models(features):
    pre = build_preprocessor(features)
    return {
        "Baseline": (
            Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))]),
            None,
        ),
        "Decision Tree": (
            Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {
                "clf__max_depth": [3, 4, 5, 6, 8, None],
                "clf__min_samples_leaf": [1, 5, 10, 20],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline([("pre", pre), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 3, 5],
                "clf__class_weight": [None, "balanced"],
            },
        ),
    }


def evaluate(name, scenario, model, X_test, y_test, report_file):
    y_pred = model.predict(X_test)
    row = {
        "scenario": scenario,
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    report_file.write(f"\n=== {scenario} | {name} ===\n")
    report_file.write(classification_report(y_test, y_pred, labels=LABELS, zero_division=0))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=LABELS, cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(f"{name} ({scenario})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{scenario}_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)
    return row


def plot_feature_importance(pipeline, scenario, top=12):
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    names = pipeline.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(clf.feature_importances_, index=names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#3b6ea5")
    ax.set_title(f"Top feature importances ({scenario})")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(RESULTS / f"feature_importance_{scenario}.png", dpi=150)
    plt.close(fig)


def main():
    rows = []
    with open(RESULTS / "classification_reports.txt", "w") as report:
        for scenario, features in SCENARIOS.items():
            X_train, X_test, y_train, y_test = prepare_data(scenario)
            print(f"\n##### Scenario: {scenario}  (train={len(X_train)}, test={len(X_test)})")
            fitted, cv_scores = {}, {}
            for name, (pipe, grid) in make_models(features).items():
                if grid is None:
                    model = pipe.fit(X_train, y_train)
                    cv_note = ""
                else:
                    search = GridSearchCV(pipe, grid, cv=CV, scoring="f1_macro", n_jobs=-1)
                    search.fit(X_train, y_train)
                    model = search.best_estimator_
                    cv_scores[name] = search.best_score_
                    cv_note = f"  CV F1={search.best_score_:.3f}  best={search.best_params_}"
                    report.write(f"\n[{scenario} | {name}] best params: {search.best_params_}\n")
                fitted[name] = model
                row = evaluate(name, scenario, model, X_test, y_test, report)
                row["cv_f1_macro"] = cv_scores.get(name)
                rows.append(row)
                print(f"{name:14s} acc={row['accuracy']:.3f}  F1={row['f1_macro']:.3f}{cv_note}")

            # Select the final model by cross-validation F1 (training data only),
            # so the test set stays an unbiased estimate.
            best_name = max(cv_scores, key=cv_scores.get)
            joblib.dump(
                {"model": fitted[best_name], "features": features, "labels": LABELS,
                 "model_name": best_name, "scenario": scenario},
                MODELS / f"{scenario}_model.joblib",
            )
            plot_feature_importance(fitted["Random Forest"], scenario)
            print(f"-> saved {best_name} as models/{scenario}_model.joblib")

    table = pd.DataFrame(rows).round(3)
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    print("\n", table.to_string(index=False))


if __name__ == "__main__":
    main()
