"""Command-line demo of the Student Performance Prediction System.

Run:  python demo.py                (scripted walkthrough for the presentation)
      python demo.py --interactive  (type in your own student)

Uses the saved final models (models/*.joblib, created by train.py):
  start of term : Random Forest, no grades
  mid-term      : Logistic Regression, with G1 and G2
"""
import argparse

from predict import load_model, predict_student

ALERT_THRESHOLD = 0.30   # a school's choice: flag if P(Low) >= 0.30 (see results/risk_thresholds.csv)

AVERAGE = {
    "age": 16, "Medu": 3, "Fedu": 3, "traveltime": 1, "studytime": 2, "failures": 0,
    "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 2, "health": 4,
    "absences": 4, "schoolsup": 0, "famsup": 1, "paid": 0, "activities": 1,
    "higher": 1, "internet": 1, "subject": "portuguese",
}

STUDENTS = {
    "Ana   (no warning signs)": {},
    "Bruno (2 past failures, 20 absences, little study, math)": {
        "failures": 2, "absences": 20, "studytime": 1, "goout": 5, "Walc": 4,
        "higher": 0, "subject": "math"},
    "Carla (studies a lot, plans university)": {
        "studytime": 4, "absences": 0, "goout": 2, "higher": 1, "Walc": 1, "failures": 0},
}


def bar(p, width=20):
    return "#" * round(p * width) + "." * (width - round(p * width))


def show(name, student, scenario):
    label, proba = predict_student(student, scenario)
    flag = "  <-- ALERT" if proba.get("Low", 0) >= ALERT_THRESHOLD else ""
    print(f"  {name}")
    for c in ["Low", "Medium", "High"]:
        print(f"      {c:6s} {bar(proba.get(c, 0))} {proba.get(c, 0):5.0%}")
    print(f"      -> predicted: {label}{flag}\n")
    return label, proba


def scripted():
    print("\n=== 1. START OF TERM (no grades yet) — model:", load_model("early")["model_name"], "===\n")
    for name, changes in STUDENTS.items():
        show(name, {**AVERAGE, **changes}, "early")

    print("=== 2. WHAT IF Bruno changes his habits (fewer absences, more study)? ===\n")
    bruno = {**AVERAGE, **STUDENTS["Bruno (2 past failures, 20 absences, little study, math)"]}
    show("Bruno, with 2 absences instead of 20 and more study time",
         {**bruno, "absences": 2, "studytime": 3}, "early")

    print("=== 3. MID-TERM (G1, G2 known) — model:", load_model("with_grades")["model_name"], "===\n")
    show("Bruno, G1 = 8, G2 = 7", {**bruno, "G1": 8, "G2": 7}, "with_grades")
    show("Bruno, G1 = 11, G2 = 13 (he caught up)", {**bruno, "G1": 11, "G2": 13}, "with_grades")

    print(f"An ALERT means P(Low) >= {ALERT_THRESHOLD:.0%}. At this setting the start-of-term model")
    print("flags about 40% of students and catches about 74% of those who fail (cross-validated).")
    print("Predictions are estimates for a teacher to review, not decisions.\n")


def ask(prompt, default, cast=int):
    raw = input(f"  {prompt} [{default}]: ").strip()
    return cast(raw) if raw else default


def interactive():
    print("\nEnter a student (press Enter to keep the default).\n")
    s = dict(AVERAGE)
    s["subject"] = ask("subject (math/portuguese)", s["subject"], str)
    s["age"] = ask("age (15-22)", s["age"])
    s["failures"] = ask("past class failures (0-4)", s["failures"])
    s["absences"] = ask("absences (0-93)", s["absences"])
    s["studytime"] = ask("weekly study time 1:<2h 2:2-5h 3:5-10h 4:>10h", s["studytime"])
    s["goout"] = ask("going out with friends (1-5)", s["goout"])
    s["higher"] = ask("wants higher education (1 yes / 0 no)", s["higher"])
    print()
    show("Start of term", s, "early")
    g1 = input("  G1 (0-20, Enter to skip): ").strip()
    if g1:
        g2 = ask("G2 (0-20)", int(g1))
        print()
        show("Mid-term", {**s, "G1": int(g1), "G2": g2}, "with_grades")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()
    interactive() if args.interactive else scripted()
