# AI-Powered Student Performance Prediction System

AII501 Final Project, by Thanh Vu Le.

The system predicts a student's performance category from student-related factors, using
the UCI Student Performance dataset (Cortez & Silva, 2008): 1,044 records (395 math,
649 Portuguese) from two Portuguese secondary schools.

| Category | Final grade G3 (0-20) |
|---|---|
| Low | 0-9 (fail) |
| Medium | 10-14 |
| High | 15-20 |

Two models, both approved at the milestone review:

- **early**: start of term, no grades as inputs (the early-warning goal of the proposal).
- **with_grades**: mid-term, after the 1st and 2nd period grades (G1, G2) are known.

G3 is never an input.

## How to run

```bash
pip install -r requirements.txt
python preprocess.py        # dataset summary and class distribution
python evaluate.py          # repeated grouped cross-validation of all models (~15-30 min)
python analysis.py          # fairness by group, with/without parents' education, alert thresholds
python train.py             # train the selected final models on all rows -> models/
python test_pipeline.py     # 12 tests (or: pytest test_pipeline.py)
python predict.py           # example predictions for one student
python external_dropout.py  # optional second dataset (see below)
python external_oulad.py    # optional third, much larger dataset (see below)
```

`evaluate.py --quick` runs 2 repeats instead of 5 for a fast check.

## Project structure

```
data/                 student-mat.csv, student-por.csv (UCI)
preprocess.py         loading, cleaning, target, feature sets, student ids for grouping
models.py             candidate models, G2 rule baseline, model selection rule
evaluate.py           repeated grouped nested cross-validation -> results/cv_*.csv
analysis.py           fairness and early-warning analysis -> results/fairness_*.csv
train.py              fits the selected model per scenario on all rows -> models/
predict.py            loads a saved model and predicts one student
test_pipeline.py      automated tests
external_dropout.py   same approach on the UCI dropout dataset (optional)
external_oulad.py     same approach on the much larger OULAD dataset (optional)
leakage_check.py      milestone check (random vs grouped split); superseded by evaluate.py
```

## Changes after the milestone feedback

### 1. Evaluation: grouped, repeated, mean ± sd

About 382 students appear in both subject files, so the 1,044 rows belong to only about 662
students, and a single test split has only about 46 Low students. Scores from one split were
too noisy to compare models.

- `StratifiedGroupKFold` keeps both rows of a student in the same fold, so no student is ever
  in training and test at the same time. The student id comes from the attributes UCI suggests
  for matching (`STUDENT_ID_KEY`). That key is approximate: a few different students share it
  and are grouped together, which is the safe direction.
- 5 folds × 5 seeds = 25 test folds per model. I report mean ± standard deviation.
- Hyperparameters are tuned inside each training part only (grouped 3-fold grid search), so
  the outer test folds are never used for tuning (nested cross-validation).
- All models are scored on the same folds, so `paired_differences.csv` also shows the
  fold-by-fold difference between models and how often one beats the other.

### 2. Stronger mid-term baselines

Two rules that use only the period grades: "final band = G2 band" and "final band = band of
the mean of G1 and G2".

### 3. Fairness and parents' education

`analysis.py` uses the out-of-fold predictions (each student is predicted by a model that
never saw them) to compare errors by sex, school, address (urban/rural), parents' education
and subject. It also compares each model with and without parents' education (Medu, Fedu).

### 4. Model improvements tried

- Two more candidates: Logistic Regression and Gradient Boosting (HistGradientBoosting).
- Predicting the numeric grade and converting it to a band (regression). This was tried in a
  prototype and dropped: it was much worse at the start of term (macro F1 about 0.39-0.43,
  because predictions drift toward the average grade, i.e. "Medium") and no better at mid-term.
- An adjustable alert threshold for the start-of-term model (`risk_thresholds.csv`).

### 5. Model selection rule (`models.py`)

Models within 0.01 macro F1 of the best are treated as tied, since that is far smaller than the
fold-to-fold spread (about ±0.03). Among tied models I keep the one that catches the most
failing students (recall for Low).

## Results (25 grouped test folds, mean ± sd)

Numbers from my machine (scikit-learn 1.5.2). Other scikit-learn versions shuffle the grouped
folds slightly differently, so the third decimal can change; the conclusions do not.

Start of term, final feature set (without parents' education):

| Model | Macro F1 | Accuracy | Low recall | Low precision |
|---|---|---|---|---|
| Baseline (most frequent) | 0.246 ± 0.009 | 0.584 | 0.000 | 0.000 |
| Decision Tree | 0.442 ± 0.040 | 0.493 | 0.494 | 0.442 |
| Logistic Regression | 0.468 ± 0.033 | 0.469 | 0.561 | 0.431 |
| Gradient Boosting | 0.478 ± 0.033 | 0.522 | 0.464 | 0.438 |
| **Random Forest (final)** | **0.499 ± 0.031** | 0.521 | 0.582 | 0.459 |

Mid-term, final feature set:

| Model | Macro F1 | Accuracy | Low recall | Low precision |
|---|---|---|---|---|
| Baseline (most frequent) | 0.246 ± 0.009 | 0.584 | 0.000 | 0.000 |
| Rule: mean of G1, G2 | 0.789 ± 0.029 | 0.806 | 0.957 | 0.661 |
| Gradient Boosting | 0.854 ± 0.020 | 0.866 | 0.782 | 0.799 |
| Rule: G2 band | 0.857 ± 0.023 | 0.864 | 0.917 | 0.725 |
| Decision Tree | 0.863 ± 0.028 | 0.875 | 0.810 | 0.818 |
| **Logistic Regression (final)** | **0.863 ± 0.032** | 0.874 | 0.816 | 0.820 |
| Random Forest | 0.870 ± 0.024 | 0.881 | 0.796 | 0.833 |

What this shows:

- **Start of term:** the Random Forest is about twice as good as the baseline and the best
  learned model: it beats the Decision Tree in 20 of 25 folds (+0.056 macro F1) and Logistic
  Regression in 22 (+0.031). Against Gradient Boosting the F1 gap (+0.021) is within the noise,
  but the Random Forest catches many more failing students (+12 points recall, 22 of 25 folds).
- **Mid-term:** Random Forest, Decision Tree and Logistic Regression are tied (within 0.01).
  The selection rule keeps Logistic Regression, which catches slightly more failing students;
  it is also the easiest to explain (one weight per feature).
- **Mid-term vs the G2 rule:** the model adds almost nothing to macro F1 (+0.007, ahead in 15
  of 25 folds), but the two make very different mistakes, consistently: the rule catches about
  10 points more failing students (in all 25 folds), and the model's "Low" flags are about
  10 points more often correct (in 23 of 25 folds). Once G2 is known, the other features mostly
  help to avoid false alarms. A teacher who only wants to catch every failing student could
  simply use "G2 below 10".
- The earlier single-split scores (0.539 and 0.893) were somewhat optimistic. The repeated,
  grouped scores are the ones to report.

## Fairness and the decision on parents' education

Start of term (Random Forest), parents' education groups ("low" = both parents 9th grade or less):

| | Low recall (low / higher) | False alarms (low / higher) | Macro F1 |
|---|---|---|---|
| With parents' education | 0.641 / 0.496 | 0.255 / 0.163 | 0.509 ± 0.027 |
| Without parents' education | 0.620 / 0.539 | 0.226 / 0.176 | 0.499 ± 0.031 |

With parents' education in the model, students whose parents have little schooling are wrongly
flagged as failing much more often (26% vs 16% of students who actually pass). Removing Medu and
Fedu roughly halves that gap (9.2 → 5.0 points) and the gap in recall (14.5 → 8.1 points). The
cost is 0.010 macro F1 (with parents' education better in only 14 of 25 folds), well within the
fold-to-fold spread. At mid-term it makes no difference (all models within ±0.003).

**Decision: the final models do not use parents' education** (`USE_PARENT_EDUCATION = False`
in `preprocess.py`). It is something a student cannot change, and the accuracy cost is
negligible. The gap does not disappear completely: other inputs still carry some of the same
information about family background, which is the stand-in effect the milestone feedback
pointed out.

Other findings for the final models (`fairness_by_group.csv`):

- Sex: false alarms are similar (start of term 18.8% female vs 20.5% male), but the start-of-term
  model catches more failing boys than girls (63% vs 53%), while the mid-term model catches
  more failing girls than boys (85% vs 78%).
- Rural students get more false alarms at the start of term (23% vs 18%). Students at the
  smaller school (Mousinho da Silveira) get more false alarms at mid-term (7.3% vs 4.5%).
- Subject: math students are flagged much more often (false alarms 38% vs 11% at the start of
  term), partly because more of them fail (33% vs 15%). Subject is an input to the model.

## Early-warning threshold (start of term)

Instead of the default decision, a school can flag every student whose predicted probability
of failing is at least t (`risk_thresholds.csv`, final model, mean over 5 repeats):

| t | Students flagged | Failing students caught | Flags that are correct |
|---|---|---|---|
| 0.25 | 48% | 82% | 37% |
| 0.30 | 40% | 74% | 41% |
| 0.40 | 27% | 58% | 47% |
| 0.50 | 18% | 41% | 52% |

## Limitations

- The data comes from only **two schools in Portugal** (2005-2006), so the models may not
  carry over to other schools, countries or years.
- Small dataset: about 662 different students and about 230 Low rows. Differences between
  models smaller than about 0.03 macro F1 should not be over-interpreted.
- The student id is reconstructed from attributes (UCI gives no id), so it is approximate.
- Some Low students have a final grade of 0 (they did not sit the final exam). Nothing in the
  inputs predicts that well.
- Fairness was only checked for the attributes available in the data, and leaving out
  sensitive features does not guarantee fairness, because other features can stand in for them.

## Second dataset: does the approach generalise?

`external_dropout.py` applies the same two-model design and the same evaluation (repeated
5-fold CV × 5 seeds, tuning inside each training part, mean ± sd) to the UCI "Predict Students'
Dropout and Academic Success" dataset (Realinho et al., 2022, https://doi.org/10.3390/data7110146):
4,424 students in Portuguese higher education, outcome Dropout (32%), Enrolled (18%) or
Graduate (50%). Each row is a different student, so no grouping is needed. Sensitive attributes
(gender, nationality, marital status, parents' jobs) and, as in the main project, parents'
education are left out.

- **enrollment**: only what is known when the student enrolls (the start-of-term analogue)
- **first_semester**: plus the 1st-semester results (the mid-term analogue)

| Model | Enrollment: macro F1 | Dropout recall / precision | After 1st semester: macro F1 | Dropout recall / precision |
|---|---|---|---|---|
| Baseline (most frequent) | 0.222 ± 0.000 | 0.00 / 0.00 | 0.222 ± 0.000 | 0.00 / 0.00 |
| Rule: no 1st-sem units passed | | | 0.418 ± 0.013 | 0.40 / 0.79 |
| Decision Tree | 0.514 ± 0.014 | 0.56 / 0.63 | 0.630 ± 0.022 | 0.65 / 0.78 |
| Logistic Regression | 0.550 ± 0.019 | 0.53 / 0.65 | 0.676 ± 0.017 | 0.68 / 0.81 |
| Random Forest | 0.563 ± 0.018 | 0.59 / 0.64 | 0.679 ± 0.017 | 0.69 / 0.80 |
| Gradient Boosting | 0.564 ± 0.017 | 0.56 / 0.66 | 0.681 ± 0.019 | 0.68 / 0.82 |

The same pattern as in the main project: before any results are known the models are about
2.5 times better than the baseline but far from perfect, the first period's results give a
large jump, the ensembles (Random Forest, Gradient Boosting) are best and the single Decision
Tree is weakest. One difference: here the semester model is much better than the simple rule
(0.68 vs 0.42), partly because the rule can only say Dropout or Graduate, never Enrolled. With
a larger dataset the fold-to-fold spread is also smaller (about ±0.02 instead of ±0.03).

To reproduce: download the dataset from https://archive.ics.uci.edu/dataset/697, save the CSV as
`data/dropout.csv` and run `python external_dropout.py` (results in
`results/dropout_cv_summary.csv`).

## Third dataset: a much larger one (OULAD)

`external_oulad.py` repeats the design on the Open University Learning Analytics Dataset
(Kuzilek, Hlosta & Zdrahal, 2017, https://doi.org/10.1038/sdata.2017.171, CC-BY 4.0):
32,593 course registrations by 28,785 students at the UK Open University, 2013-2014.

- Target with three levels: Low = Fail or Withdrawn, Medium = Pass, High = Distinction.
- **start** (course start, day 0): course, semester, age group, prior education, previous
  attempts, credits, how early the student registered, and online activity before the start.
- **day_60** (after 60 days, the analogue of knowing G1 and G2): adds the assignments submitted
  and missed so far, their average score, and online activity in the first 60 days.
- Students who had already withdrawn by that day are left out (their outcome is already known):
  29,496 rows for start, 26,361 for day 60.
- Grouped by student (3,538 students took more than one course), grouped 5-fold CV × 3 seeds,
  tuning inside each training part.
- Not used as inputs: gender, region, disability and the deprivation index (`imd_band`, the
  analogue of parents' education). They are used afterwards to compare errors.
- The 454 MB click log is summarised once into `data/oulad/clicks_summary.csv`.

| Model | Start: macro F1 | Low recall / precision | Day 60: macro F1 | Low recall / precision |
|---|---|---|---|---|
| Baseline (most frequent) | 0.216 ± 0.003 | 1.00 / 0.48 | 0.213 ± 0.002 | 0.00 / 0.00 |
| Rule: average score so far | | | 0.393 ± 0.006 | 0.29 / 0.63 |
| Decision Tree | 0.418 ± 0.009 | 0.60 / 0.62 | 0.545 ± 0.008 | 0.62 / 0.72 |
| Logistic Regression | 0.437 ± 0.009 | 0.61 / 0.64 | 0.535 ± 0.007 | 0.64 / 0.71 |
| Gradient Boosting | 0.451 ± 0.006 | 0.60 / 0.64 | 0.579 ± 0.006 | 0.65 / 0.73 |
| **Random Forest** | **0.462 ± 0.007** | 0.61 / 0.64 | **0.594 ± 0.006** | 0.64 / 0.74 |

(At the start of term the most frequent class is Low, 48% of rows, so that baseline flags everyone.)

What it adds to the project:

- **The same pattern on 28 times more data.** The Random Forest is again the best model in both
  scenarios, the single Decision Tree is weaker, and adding early results gives a large jump
  (0.46 → 0.59).
- **More data gives much more precise estimates.** The spread between folds is about ±0.007
  instead of ±0.03, so here even small differences between models are clear.
- **More data does not make the start-of-term problem easy.** Before any results are known,
  macro F1 stays between about 0.46 and 0.56 in all three datasets (main 0.50, dropout 0.56,
  OULAD 0.46), well below the mid-course models. The limit is what the information available at
  the start can say about a final result, not the size of the dataset.
- **Unlike G2 in the main project, the early scores alone are a weak rule (0.393).** Many Low
  students here withdraw later despite decent early scores; online activity is what reveals them.
- **Fairness:** although the deprivation index is not an input, students from the most deprived
  30% of areas still get more false alarms at the start (34.3% vs 31.3%), and so do students who
  declared a disability (35.7% vs 31.8%). Men get more false alarms than women (34.3% vs 29.5%)
  and more of the men who fail are caught (65% vs 56%). The same stand-in effect as in the main
  project. Details in `results/oulad_fairness.csv`.
- Caveat: an assignment's score is only known after marking, usually a few weeks after it is
  submitted, so scores of assignments submitted just before day 60 might not yet be available in
  practice. The day-60 results may be slightly optimistic for that reason.

To reproduce: download OULAD from https://analyse.kmi.open.ac.uk/open_dataset, unzip the CSV files
into `data/oulad/` and run `python external_oulad.py` (30-60 minutes; `--quick` for one repeat).
