from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).parent / "data"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Target definition: final grade G3 (0-20) -> 3 performance categories
# ---------------------------------------------------------------------------
LABELS = ["Low", "Medium", "High"]
BINS = [-1, 9, 14, 20]          # Low: 0-9 (fail), Medium: 10-14, High: 15-20


def grade_to_category(g3: pd.Series) -> pd.Series:
    return pd.cut(g3, bins=BINS, labels=LABELS).astype(str)


# ---------------------------------------------------------------------------
# Feature selection
#   - Kept: study habits, attendance, past failures, support, lifestyle,
#     parents' education, subject.
#   - Deliberately excluded for fairness/privacy reasons: sex, romantic,
#     Pstatus (parents' cohabitation), guardian, school, address, famsize,
#     reason, Mjob, Fjob.
#   - G1 / G2 (period grades) are only used in the "with_grades" scenario,
#     because they are not available at the start of the term.
# ---------------------------------------------------------------------------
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


def load_data() -> pd.DataFrame:
    """Load both subject files, tag the subject, and combine them."""
    mat = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    por = pd.read_csv(DATA_DIR / "student-por.csv", sep=";")
    mat["subject"] = "math"
    por["subject"] = "portuguese"
    df = pd.concat([mat, por], ignore_index=True)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop duplicates, check for missing values, add target."""
    df = df.drop_duplicates().copy()
    if df.isna().any().any():
        df = df.dropna()
    # yes/no columns -> 1/0
    for col in BINARY_FEATURES:
        df[col] = (df[col] == "yes").astype(int)
    df["performance"] = grade_to_category(df["G3"])
    return df


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """One-hot encode categoricals; pass numeric/binary columns through.
    (Tree models don't need scaling.)"""
    cat = [c for c in features if c in CATEGORICAL_FEATURES]
    other = [c for c in features if c not in CATEGORICAL_FEATURES]
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat),
         ("num", "passthrough", other)],
        verbose_feature_names_out=False,
    )


def prepare_data(scenario: str = "early", test_size: float = 0.2):
    """Return X_train, X_test, y_train, y_test for a scenario.

    Stratified split so each class keeps the same proportion in train and test.
    """
    df = clean_data(load_data())
    features = SCENARIOS[scenario]
    X = df[features]
    y = df["performance"]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )


if __name__ == "__main__":
    df = clean_data(load_data())
    print("Rows:", len(df))
    print("\nClass distribution:")
    print(df["performance"].value_counts().reindex(LABELS))
    print("\nBy subject:")
    print(pd.crosstab(df["subject"], df["performance"])[LABELS])
