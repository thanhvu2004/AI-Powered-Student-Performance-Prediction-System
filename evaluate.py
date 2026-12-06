"""Repeated, grouped, nested cross-validation for every candidate model.

Why this design (instructor feedback, milestone review):
  * The data has only ~662 different students, so one train/test split gives
    noisy scores. We repeat 5-fold cross-validation with 5 different seeds
    (25 test folds) and report mean +/- standard deviation.
  * StratifiedGroupKFold keeps both rows of a student (math and Portuguese)
    in the same fold, so no student is ever in training and test at once.
  * Hyperparameters are tuned inside each training part only (inner grouped
    3-fold grid search), so the outer test folds stay untouched.
  * Because every model is scored on exactly the same folds, we also report
    paired differences between models (and how often one beats the other).

Outputs (results/):
  cv_fold_scores.csv      one row per scenario x feature set x model x fold
  cv_summary.csv          mean and sd per model
  paired_differences.csv  best model vs each other model, fold by fold
  oof_predictions.csv     out-of-fold predictions (used by analysis.py)
  cv_comparison.png       chart of mean macro F1 with sd error bars

Run:  python evaluate.py            (about 15-30 minutes on a laptop)
      python evaluate.py --quick    (2 repeats, for a fast check)
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # avoids a joblib warning on Windows
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from models import BASELINES, candidates
from preprocess import LABELS, SCENARIOS, USE_PARENT_EDUCATION, features_for, get_data

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

N_FOLDS = 5
SEEDS = [0, 1, 2, 3, 4]
INNER_FOLDS = 3


def fold_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        # The early-warning view: how well are failing (Low) students found?
        "low_recall": recall_score(y_true, y_pred, labels=["Low"], average="macro", zero_division=0),
        "low_precision": precision_score(y_true, y_pred, labels=["Low"], average="macro", zero_division=0),
    }


def run(feature_sets, seeds):
    fold_rows, oof_rows = [], []
    for scenario, parent_ed in feature_sets:
        X, y, groups = get_data(scenario, parent_education=parent_ed)
        feats = features_for(scenario, parent_ed)
        fset = "all features" if parent_ed else "without parents' education"
        for name, (model, grid) in candidates(scenario, feats).items():
            if not parent_ed and name in BASELINES:
                continue   # baselines don't use parents' education anyway
            t0 = time.time()
            for seed in seeds:
                outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
                    Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
                    if grid is None:
                        est = clone(model).fit(Xtr, ytr)
                        params = ""
                    else:
                        inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
                        search = GridSearchCV(clone(model), grid, cv=inner, scoring="f1_macro", n_jobs=-1)
                        search.fit(Xtr, ytr, groups=gtr)
                        est, params = search.best_estimator_, str(search.best_params_)
                    pred = est.predict(X.iloc[te])
                    proba = est.predict_proba(X.iloc[te])
                    p_low = proba[:, list(est.classes_).index("Low")]
                    fold_rows.append({"scenario": scenario, "feature_set": fset, "model": name,
                                      "seed": seed, "fold": fold, **fold_metrics(y.iloc[te], pred),
                                      "best_params": params})
                    oof_rows.append(pd.DataFrame({
                        "row": X.index[te], "scenario": scenario, "feature_set": fset, "model": name,
                        "seed": seed, "y_true": y.iloc[te].values, "y_pred": pred, "p_low": p_low}))
            done = [r for r in fold_rows if r["scenario"] == scenario and r["model"] == name
                    and r["feature_set"] == fset]
            f1s = [r["f1_macro"] for r in done]
            print(f"{scenario:11s} | {fset:27s} | {name:24s} F1 = {np.mean(f1s):.3f} ± {np.std(f1s, ddof=1):.3f}"
                  f"   ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(fold_rows), pd.concat(oof_rows, ignore_index=True)


def summarise(folds):
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "low_recall", "low_precision"]
    g = folds.groupby(["scenario", "feature_set", "model"], sort=False)[metrics]
    summary = g.mean().round(3).add_suffix("_mean").join(g.std(ddof=1).round(3).add_suffix("_sd"))
    order = [c for m in metrics for c in (f"{m}_mean", f"{m}_sd")]
    return summary[order].reset_index()


def paired_differences(folds):
    """For each scenario: best learned model (final feature set) minus every other model, per fold."""
    rows = []
    final = "all features" if USE_PARENT_EDUCATION else "without parents' education"
    # learned models with the final feature set + baselines (same folds: the
    # grouped split depends only on y and the student ids, not on the features)
    allf = folds[(folds["feature_set"] == final) |
                 (folds["model"].isin(BASELINES) & (folds["feature_set"] == "all features"))]
    for scenario, d in allf.groupby("scenario", sort=False):
        wide = d.pivot_table(index=["seed", "fold"], columns="model", values="f1_macro")
        learned = [m for m in wide.columns if m not in BASELINES]
        best = wide[learned].mean().idxmax()
        for other in wide.columns:
            if other == best:
                continue
            diff = wide[best] - wide[other]
            rows.append({"scenario": scenario, "best_model": best, "compared_with": other,
                         "mean_f1_difference": round(diff.mean(), 3), "sd": round(diff.std(ddof=1), 3),
                         "folds_best_wins": int((diff > 0).sum()), "folds_total": len(diff)})
    # Effect of removing parents' education (same model, same folds)
    for (scenario, model), d in folds.groupby(["scenario", "model"], sort=False):
        if d["feature_set"].nunique() < 2:
            continue
        wide = d.pivot_table(index=["seed", "fold"], columns="feature_set", values="f1_macro")
        diff = wide["all features"] - wide["without parents' education"]
        rows.append({"scenario": scenario, "best_model": f"{model} (all features)",
                     "compared_with": f"{model} (without parents' education)",
                     "mean_f1_difference": round(diff.mean(), 3), "sd": round(diff.std(ddof=1), 3),
                     "folds_best_wins": int((diff > 0).sum()), "folds_total": len(diff)})
    return pd.DataFrame(rows)


def plot_summary(summary):
    """Mean macro F1 +/- sd: learned models with the final feature set, plus baselines."""
    final = "all features" if USE_PARENT_EDUCATION else "without parents' education"
    keep = (summary["feature_set"] == final) | (summary["model"].isin(BASELINES)
                                                & (summary["feature_set"] == "all features"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, scenario in zip(axes, SCENARIOS):
        d = summary[keep & (summary["scenario"] == scenario)].sort_values("f1_macro_mean")
        colors = ["#9e9e9e" if m in BASELINES else "#3b6ea5" for m in d["model"]]
        ax.barh(d["model"], d["f1_macro_mean"], xerr=d["f1_macro_sd"], color=colors, capsize=3)
        for i, (m, s) in enumerate(zip(d["f1_macro_mean"], d["f1_macro_sd"])):
            ax.text(m + s + 0.01, i, f"{m:.3f}", va="center", fontsize=8)
        ax.set_title({"early": "Start of term (no grades)", "with_grades": "Mid-term (G1, G2 known)"}[scenario])
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Macro F1, mean ± sd over 25 grouped test folds")
    fig.suptitle(f"Learned models: {final} (blue). Baselines and rules (grey).", fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(RESULTS / "cv_comparison.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 repeats instead of 5")
    args = ap.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS

    feature_sets = [(s, True) for s in SCENARIOS] + [(s, False) for s in SCENARIOS]
    print(f"Grouped {N_FOLDS}-fold CV x {len(seeds)} seeds, inner {INNER_FOLDS}-fold grid search\n")
    folds, oof = run(feature_sets, seeds)

    folds.to_csv(RESULTS / "cv_fold_scores.csv", index=False)
    oof.to_csv(RESULTS / "oof_predictions.csv", index=False)
    summary = summarise(folds)
    summary.to_csv(RESULTS / "cv_summary.csv", index=False)
    pairs = paired_differences(folds)
    pairs.to_csv(RESULTS / "paired_differences.csv", index=False)
    plot_summary(summary)

    pd.set_option("display.width", 200)
    cols = ["scenario", "feature_set", "model", "f1_macro_mean", "f1_macro_sd", "accuracy_mean",
            "low_recall_mean", "low_precision_mean"]
    print("\nSummary (mean over all test folds):\n", summary[cols].to_string(index=False))
    print("\nPaired differences in macro F1:\n", pairs.to_string(index=False))


if __name__ == "__main__":
    main()
