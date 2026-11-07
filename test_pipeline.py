import pandas as pd

from predict import predict_student
from preprocess import LABELS, SCENARIOS, clean_data, grade_to_category, load_data, prepare_data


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


def test_split_is_stratified():
    X_tr, X_te, y_tr, y_te = prepare_data("early")
    assert len(X_tr) + len(X_te) == 1044
    p_tr = y_tr.value_counts(normalize=True)
    p_te = y_te.value_counts(normalize=True)
    assert all(abs(p_tr[c] - p_te[c]) < 0.02 for c in LABELS)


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
