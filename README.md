# AI-Powered Student Performance Prediction System

AII501 Final Project, by Dominic Lim and Thanh Vu Le. **Implementation milestone (Nov 6).**

The system predicts a student's performance category from student-related factors, using
the UCI Student Performance dataset (Cortez & Silva, 2008).

| Category | Final grade G3 (0-20) |
|---|---|
| Low | 0-9 (fail) |
| Medium | 10-14 |
| High | 15-20 |

## Project structure

```
data/                   student-mat.csv, student-por.csv (UCI dataset)
preprocess.py           loading, cleaning, target definition, feature selection, stratified split
train.py                Baseline vs Decision Tree vs Random Forest, tuned with GridSearchCV,
                        evaluation, confusion matrices, feature importance, saves best model
predict.py              loads a saved model and predicts one student
test_pipeline.py        8 automated tests (data, leakage, split, prediction)
leakage_check.py        checks whether students in both subject files inflate the scores
models/                 saved models (early_model.joblib, with_grades_model.joblib)
results/                metrics, classification reports, plots, test output
```

## How to run

```bash
pip install -r requirements.txt
python preprocess.py        # dataset summary and class distribution
python train.py             # train + evaluate all models, writes results/ and models/
python test_pipeline.py     # run the tests (or: pytest test_pipeline.py)
python leakage_check.py     # optional: random vs group-aware cross-validation
python predict.py           # example predictions from the command line
```

## Two prediction scenarios

- **early**: start of term, with no grades used as inputs. This matches the proposal's goal of early identification.
- **with_grades**: mid-term, after the 1st and 2nd period grades (G1, G2) are known.

The Streamlit interface is planned for the next phase (Nov 13-19).

G3 is never an input. Sensitive attributes (sex, relationship status, parents' cohabitation,
guardian, address, school, parents' jobs) are deliberately excluded.
