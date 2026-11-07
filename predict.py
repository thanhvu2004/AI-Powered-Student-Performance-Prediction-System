from pathlib import Path

import joblib
import pandas as pd

MODELS = Path(__file__).parent / "models"
_cache = {}


def load_model(scenario: str = "early"):
    if scenario not in _cache:
        _cache[scenario] = joblib.load(MODELS / f"{scenario}_model.joblib")
    return _cache[scenario]


def predict_student(student: dict, scenario: str = "early"):
    """student: dict of feature -> value (yes/no fields as 1/0).
    Returns (predicted_label, {label: probability})."""
    bundle = load_model(scenario)
    missing = [f for f in bundle["features"] if f not in student]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    X = pd.DataFrame([student])[bundle["features"]]
    model = bundle["model"]
    label = model.predict(X)[0]
    proba = {str(c): round(float(p), 3) for c, p in zip(model.classes_, model.predict_proba(X)[0])}
    return label, proba


if __name__ == "__main__":
    example = {
        "age": 17, "Medu": 2, "Fedu": 2, "traveltime": 2, "studytime": 1,
        "failures": 2, "famrel": 3, "freetime": 4, "goout": 5, "Dalc": 3,
        "Walc": 4, "health": 3, "absences": 20, "schoolsup": 0, "famsup": 0,
        "paid": 0, "activities": 0, "higher": 0, "internet": 1,
        "subject": "math",
    }
    print("Early prediction:", predict_student(example, "early"))
    print("With grades     :", predict_student({**example, "G1": 7, "G2": 6}, "with_grades"))
