"""Fairness and early-warning analysis, using the out-of-fold predictions
from evaluate.py (every student is predicted by a model that never saw them).

1. Errors by group. Sensitive attributes are not model inputs, but other
   features can stand in for them, so we check how the selected models do for:
   sex, school, home address (urban/rural), parents' education and subject.
   Per group: share of students who actually fail (Low), share flagged Low,
   recall for Low (failing students caught), false-alarm rate (non-failing
   students flagged Low), accuracy and macro F1. Mean over the 5 repeats.

2. With vs without parents' education (Medu, Fedu). Same model type, same
   folds; compares overall scores and the group gaps.

3. Early-warning thresholds. For the start-of-term model: if a student is
   flagged whenever P(Low) >= t, how many failing students are caught and
   how many flags are correct?

Outputs (results/): fairness_by_group.csv, fairness_gaps.csv,
risk_thresholds.csv, confusion_<scenario>.png

Run after evaluate.py:  python analysis.py
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # avoids a joblib warning on Windows
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

from models import select_model
from preprocess import LABELS, SCENARIOS, USE_PARENT_EDUCATION, clean_data, load_data

RESULTS = Path(__file__).parent / "results"
ALL, NO_PE = "all features", "without parents' education"
FINAL = ALL if USE_PARENT_EDUCATION else NO_PE   # feature set of the saved models

EDU = {0: "none", 1: "primary (4th grade)", 2: "5th-9th grade", 3: "secondary", 4: "higher"}


def group_columns(df):
    parent_max = df[["Medu", "Fedu"]].max(axis=1)
    return pd.DataFrame({
        "sex": df["sex"].map({"F": "female", "M": "male"}),
        "school": df["school"].map({"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}),
        "address": df["address"].map({"U": "urban", "R": "rural"}),
        "parents' education": np.where(parent_max >= 3, "at least one parent secondary or higher",
                                       "both parents 9th grade or less"),
        "subject": df["subject"],
    })


def selected_models(summary):
    """The model type chosen for each scenario (same rule as train.py)."""
    return {s: select_model(summary, s, FINAL) for s in SCENARIOS}


def group_metrics(d):
    t, p = d["y_true"], d["y_pred"]
    low, non_low = t == "Low", t != "Low"
    return pd.Series({
        "n": len(d),
        "actual_low_share": low.mean(),
        "flagged_low_share": (p == "Low").mean(),
        "low_recall": ((p == "Low") & low).sum() / max(low.sum(), 1),
        "false_alarm_rate": ((p == "Low") & non_low).sum() / max(non_low.sum(), 1),
        "accuracy": (t == p).mean(),
        "f1_macro": f1_score(t, p, labels=LABELS, average="macro", zero_division=0),
    })


def fairness(oof, groups, chosen):
    rows = []
    for scenario, model in chosen.items():
        for fset in (ALL, NO_PE):
            d = oof[(oof["scenario"] == scenario) & (oof["model"] == model) & (oof["feature_set"] == fset)]
            if d.empty:
                continue
            d = d.join(groups, on="row")
            for attr in groups.columns:
                per_seed = d.groupby(["seed", attr]).apply(group_metrics, include_groups=False)
                mean = per_seed.groupby(attr).mean()
                for value, m in mean.iterrows():
                    rows.append({"scenario": scenario, "model": model, "feature_set": fset,
                                 "attribute": attr, "group": value, **m.round(3).to_dict()})
    by_group = pd.DataFrame(rows)
    by_group["n"] = by_group["n"].round().astype(int)

    gaps = (by_group.groupby(["scenario", "model", "feature_set", "attribute"], sort=False)
            [["low_recall", "false_alarm_rate", "f1_macro"]]
            .agg(lambda s: s.max() - s.min()).round(3).add_suffix("_gap").reset_index())
    return by_group, gaps


def thresholds(oof, model):
    d = oof[(oof["scenario"] == "early") & (oof["model"] == model) & (oof["feature_set"] == FINAL)]
    rows = []
    for t in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]:
        per_seed = []
        for _, s in d.groupby("seed"):
            flag, low = s["p_low"] >= t, s["y_true"] == "Low"
            per_seed.append({"flagged_share": flag.mean(),
                             "low_recall": (flag & low).sum() / low.sum(),
                             "precision": (flag & low).sum() / max(flag.sum(), 1)})
        m = pd.DataFrame(per_seed).mean()
        rows.append({"threshold_p_low": t, **m.round(3).to_dict()})
    return pd.DataFrame(rows)


def plot_confusions(oof, chosen):
    for scenario, model in chosen.items():
        d = oof[(oof["scenario"] == scenario) & (oof["model"] == model) & (oof["feature_set"] == FINAL)]
        n_seeds = d["seed"].nunique()
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=LABELS) / n_seeds
        fig, ax = plt.subplots(figsize=(4.6, 4.1))
        ConfusionMatrixDisplay(np.round(cm).astype(int), display_labels=LABELS).plot(
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{model} ({scenario}, {FINAL})\nout-of-fold predictions, all 1,044 rows,\naverage of {n_seeds} repeats", fontsize=9)
        fig.tight_layout()
        fig.savefig(RESULTS / f"confusion_{scenario}.png", dpi=150)
        plt.close(fig)


def main():
    summary = pd.read_csv(RESULTS / "cv_summary.csv")
    oof = pd.read_csv(RESULTS / "oof_predictions.csv")
    groups = group_columns(clean_data(load_data()))
    chosen = selected_models(summary)
    print(f"Final models ({FINAL}):", chosen)

    by_group, gaps = fairness(oof, groups, chosen)
    by_group.to_csv(RESULTS / "fairness_by_group.csv", index=False)
    gaps.to_csv(RESULTS / "fairness_gaps.csv", index=False)
    thr = thresholds(oof, chosen["early"])
    thr.to_csv(RESULTS / "risk_thresholds.csv", index=False)
    plot_confusions(oof, chosen)

    pd.set_option("display.width", 220)
    cols = ["scenario", "feature_set", "attribute", "group", "n", "actual_low_share",
            "flagged_low_share", "low_recall", "false_alarm_rate", "f1_macro"]
    print("\nErrors by group:\n", by_group[cols].to_string(index=False))
    print("\nLargest gap between groups:\n", gaps.to_string(index=False))
    print(f"\nEarly-warning thresholds ({chosen['early']}, {FINAL}, start of term):\n", thr.to_string(index=False))


if __name__ == "__main__":
    main()
