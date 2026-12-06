"""Train the final model for each scenario and save it for predict.py.

The choice of model comes from evaluate.py (repeated grouped cross-validation,
results/cv_summary.csv): for each scenario we take the learned model with the
highest mean macro F1. Its hyperparameters are then tuned once more with
grouped 5-fold cross-validation on all 1,044 rows, and the model is refit on
all rows. The scores to report are the cross-validation ones from
evaluate.py, not a score on data the model was trained on.

Run after evaluate.py:  python train.py
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # avoids a joblib warning on Windows
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from models import candidates, select_model
from preprocess import LABELS, RANDOM_STATE, SCENARIOS, USE_PARENT_EDUCATION, features_for, get_data

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

FEATURE_SET = "all features" if USE_PARENT_EDUCATION else "without parents' education"


def choose_model(summary, scenario):
    name = select_model(summary, scenario, FEATURE_SET)
    d = summary[(summary["scenario"] == scenario) & (summary["feature_set"] == FEATURE_SET)]
    return d[d["model"] == name].iloc[0]


def plot_importance(model, X, y, scenario, name, top=12):
    """Permutation importance: how much macro F1 drops when one feature is shuffled.
    Works for every model type. Computed on the training rows, so it shows
    what the model relies on, not how well it generalises."""
    r = permutation_importance(model, X, y, scoring="f1_macro", n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#3b6ea5")
    ax.set_title(f"What the {name} relies on ({scenario})")
    ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
    fig.tight_layout()
    fig.savefig(RESULTS / f"feature_importance_{scenario}.png", dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def main():
    summary_file = RESULTS / "cv_summary.csv"
    if not summary_file.exists():
        raise SystemExit("results/cv_summary.csv not found - run `python evaluate.py` first.")
    summary = pd.read_csv(summary_file)

    for scenario in SCENARIOS:
        row = choose_model(summary, scenario)
        name = row["model"]
        X, y, groups = get_data(scenario, parent_education=USE_PARENT_EDUCATION)
        feats = features_for(scenario, USE_PARENT_EDUCATION)
        pipe, grid = candidates(scenario, feats)[name]
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X, y, groups=groups)
        model = search.best_estimator_          # refit on all rows

        joblib.dump(
            {"model": model, "features": feats, "labels": LABELS, "model_name": name,
             "scenario": scenario, "best_params": search.best_params_,
             "cv_f1_macro": f"{row['f1_macro_mean']:.3f} ± {row['f1_macro_sd']:.3f}"},
            MODELS / f"{scenario}_model.joblib",
        )
        top = plot_importance(model, X, y, scenario, name)
        print(f"\n##### {scenario}: {name} ({FEATURE_SET})")
        print(f"cross-validated macro F1 (evaluate.py): {row['f1_macro_mean']:.3f} ± {row['f1_macro_sd']:.3f}")
        print(f"best params on all rows: {search.best_params_}")
        print(f"most relied-on features: {', '.join(top.index[:6])}")
        print(f"-> saved models/{scenario}_model.joblib")


if __name__ == "__main__":
    main()
