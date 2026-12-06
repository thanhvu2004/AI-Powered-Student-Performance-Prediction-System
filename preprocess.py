from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).parent / "data"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Target definition: final grade G3 (0-20) -> 3 performance categories
# ---------------------------------------------------------------------------
LABELS = ["Low", "Medium", "High"]
BINS = [-1, 9, 14, 20]          # Low: 0-9 (fail), Medium: 10-14, High: 15-20


def grade_to_category(grades: pd.Series) -> pd.Series:
    return pd.cut(grades, bins=BINS, labels=LABELS).astype(str)


# ---------------------------------------------------------------------------
# Feature selection
#   - Kept: study habits, attendance, past failures, support, lifestyle,
#     parents' education, subject.
#   - Deliberately excluded for fairness/privacy reasons: sex, romantic,
#     Pstatus (parents' cohabitation), guardian, school, address, famsize,
#     reason, Mjob, Fjob.
#   - Parents' education (Medu, Fedu): see USE_PARENT_EDUCATION below and the
#     fairness analysis in analysis.py.
#   - G1 / G2 (period grades) are only used in the "with_grades" scenario,
#     because they are not available at the start of the term.
# ---------------------------------------------------------------------------
PARENT_EDUCATION = ["Medu", "Fedu"]
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
BINARY_FEATURES = [
    "schoolsup", "famsup", "paid", "activities", "higher", "internet",
]
CATEGORICAL_FEATURES = ["subject"]
GRADE_FEATURES = ["G1", "G2"]

SCENARIOS = {
    # Early prediction: before any grades are known (matches the proposal's goal)
    "early": NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES,
    # Mid-term prediction: after first and second period grades are known
    "with_grades": NUMERIC_FEATURES + GRADE_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES,
}

# Whether the final (saved) models use parents' education. Decided from the
# fairness analysis (analysis.py, results/fairness_*.csv); see README.
# Removing it costs ~0.02 macro F1 at the start of term (less than the
# fold-to-fold spread), nothing at mid-term, and roughly halves the gap in
# false alarms between students whose parents have more or less education.
# It is also something a student cannot change. Set to True to keep it.
USE_PARENT_EDUCATION = False

# Attributes UCI suggests for recognising the same student in both files.
# About 382 students took both math and Portuguese, so the 1,044 rows
# belong to only ~662 different students.
STUDENT_ID_KEY = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
                  "Mjob", "Fjob", "reason", "nursery", "internet"]


def load_data() -> pd.DataFrame:
    """Load both subject files, tag the subject, and combine them."""
    mat = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    por = pd.read_csv(DATA_DIR / "student-por.csv", sep=";")
    mat["subject"] = "math"
    por["subject"] = "portuguese"
    df = pd.concat([mat, por], ignore_index=True)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop duplicates, check for missing values, add target
    and a student id (the same id for a student's math and Portuguese rows)."""
    df = df.drop_duplicates().copy()
    if df.isna().any().any():
        df = df.dropna()
    df["student_id"] = df[STUDENT_ID_KEY].astype(str).agg("|".join, axis=1).factorize()[0]
    # yes/no columns -> 1/0
    for col in BINARY_FEATURES:
        df[col] = (df[col] == "yes").astype(int)
    df["performance"] = grade_to_category(df["G3"])
    return df.reset_index(drop=True)


def features_for(scenario: str, parent_education: bool = True) -> list[str]:
    feats = SCENARIOS[scenario]
    if not parent_education:
        feats = [f for f in feats if f not in PARENT_EDUCATION]
    return feats


def get_data(scenario: str = "early", parent_education: bool = True):
    """Return X, y and student-id groups for a scenario (all rows)."""
    df = clean_data(load_data())
    X = df[features_for(scenario, parent_education)]
    return X, df["performance"], df["student_id"]


def build_preprocessor(features: list[str], scale: bool = False) -> ColumnTransformer:
    """One-hot encode categoricals; pass numeric/binary columns through.
    Tree models don't need scaling; the linear model gets standardised inputs."""
    cat = [c for c in features if c in CATEGORICAL_FEATURES]
    other = [c for c in features if c not in CATEGORICAL_FEATURES]
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat),
         ("num", StandardScaler() if scale else "passthrough", other)],
        verbose_feature_names_out=False,
        sparse_threshold=0,   # always dense: some models (e.g. HistGradientBoosting) reject sparse input
    )


def prepare_data(scenario: str = "early", seed: int = RANDOM_STATE):
    """One grouped, stratified 80/20 split, used by the tests and quick checks.
    Both rows of a student always land on the same side. The reported results
    come from repeated grouped cross-validation in evaluate.py."""
    X, y, groups = get_data(scenario)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(cv.split(X, y, groups))
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


if __name__ == "__main__":
    df = clean_data(load_data())
    print("Rows:", len(df), "  distinct students (approx.):", df["student_id"].nunique())
    print("\nClass distribution:")
    print(df["performance"].value_counts().reindex(LABELS))
    print("\nBy subject:")
    print(pd.crosstab(df["subject"], df["performance"])[LABELS])
