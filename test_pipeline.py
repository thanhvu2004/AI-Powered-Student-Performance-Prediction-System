import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from models import GradeRule
from predict import predict_student
from preprocess import (LABELS, PARENT_EDUCATION, SCENARIOS, clean_data, features_for,
                        get_data, grade_to_category, load_data, prepare_data)


def test_data_loads():
    df = load_data()
    assert df.shape == (1044, 34), df.shape   # 395 math + 649 Portuguese, + subject column


def test_no_missing_values():
    assert clean_data(load_data()).isna().sum().sum() == 0


def test_grade_bins():
    out = grade_to_category(pd.Series([0, 9, 10, 14, 15, 20])).tolist()
    assert out == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_no_leakage_in_early_scenario():
    # G1, G2 and G3 must never be inputs for the early-prediction model
    for col in ["G1", "G2", "G3"]:
        assert col not in SCENARIOS["early"]
    assert "G3" not in SCENARIOS["with_grades"]


def test_student_ids():
    # ~382 students appear in both subject files -> about 662 distinct ids.
    # The UCI matching key is approximate: a few different students share the
    # same attributes and get one id. That only keeps them in the same fold
    # (the safe direction), but it should stay rare.
    df = clean_data(load_data())
    assert 640 <= df["student_id"].nunique() <= 680, df["student_id"].nunique()
    per_subject = df.groupby(["student_id", "subject"]).size()
    assert (per_subject > 1).sum() <= 20


def test_grouped_folds_keep_students_together():
    X, y, groups = get_data("early")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in cv.split(X, y, groups):
        assert not set(groups.iloc[tr]) & set(groups.iloc[te])
        # class shares stay roughly like the overall shares. Keeping whole
        # students together means the stratification can't be exact, and
        # older scikit-learn versions (e.g. 1.5) drift up to ~8 points.
        share = y.iloc[te].value_counts(normalize=True)
        overall = y.value_counts(normalize=True)
        assert all(abs(share[c] - overall[c]) < 0.10 for c in LABELS)


def test_holdout_split_is_grouped():
    X_tr, X_te, y_tr, y_te = prepare_data("early")
    assert len(X_tr) + len(X_te) == 1044
    df = clean_data(load_data())
    assert not set(df.loc[X_tr.index, "student_id"]) & set(df.loc[X_te.index, "student_id"])


def test_g2_rule():
    X = pd.DataFrame({"G1": [12, 3, 16, 10], "G2": [9, 10, 15, 14]})
    rule = GradeRule("G2").fit(X, pd.Series(LABELS))
    assert list(rule.predict(X)) == ["Low", "Medium", "High", "Medium"]
    mean_rule = GradeRule("mean").fit(X, pd.Series(LABELS))
    assert list(mean_rule.predict(X)) == ["Medium", "Low", "High", "Medium"]


def test_parent_education_can_be_removed():
    feats = features_for("early", parent_education=False)
    assert not set(PARENT_EDUCATION) & set(feats)
    assert len(feats) == len(SCENARIOS["early"]) - 2


def _student(**overrides):
    base = {
        "age": 16, "Medu": 3, "Fedu": 3, "traveltime": 1, "studytime": 2,
        "failures": 0, "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
        "Walc": 1, "health": 4, "absences": 2, "schoolsup": 0, "famsup": 1,
        "paid": 0, "activities": 1, "higher": 1, "internet": 1,
        "subject": "portuguese",
    }
    base.update(overrides)
    return base


def test_prediction_output_is_valid():
    label, proba = predict_student(_student())
    assert label in LABELS
    assert abs(sum(proba.values()) - 1) < 1e-2


def test_missing_feature_raises():
    s = _student()
    del s["studytime"]
    try:
        predict_student(s)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_grades_drive_with_grades_model():
    # Sanity check: very low vs very high period grades should give Low vs High
    low, _ = predict_student(_student(G1=4, G2=4), "with_grades")
    high, _ = predict_student(_student(G1=18, G2=18), "with_grades")
    assert low == "Low" and high == "High", (low, high)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
