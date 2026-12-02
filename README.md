# Early warning of student withdrawal (OULAD)

Predicting which Open University students will withdraw, using only what is known on **day 60** of a module, so support could reach them in time. Built with Python, pandas and scikit-learn, with SHAP explainability and a group-level fairness check.

## Problem

Can engagement and coursework data from the first 60 days of a module identify students who will later withdraw? The model is designed as an early-warning tool: it must only use information available on day 60.

## Data

[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset): 7 tables covering 32,593 student registrations across 22 module presentations (2013 to 2014), including 10.6 million rows of daily VLE click data. Licensed CC-BY 4.0.

> Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.

The data is not included in this repo. Download it and unzip the CSVs into `data/raw/`.

**Data quality handling**
- `?` is the dataset's missing-value marker in 4 numeric columns; loaded as missing.
- An inconsistent IMD label (`10-20` without `%`) was corrected.
- Explicit dtypes reduced the clickstream table from about 1.47 GB to about 149 MB in memory.

## Method

**Target.** Withdrawn = 1, all other outcomes = 0.

**Day-60 cohort.** Only students still registered on day 60 are included (26,302 students, 14.75% withdrawal rate). Removed: 6,190 who had already unregistered, 93 withdrawn students with no recorded unregistration date, and 8 who registered after day 60. This prevents already-withdrawn students becoming trivially easy positives. 60.9% of all withdrawals happen before day 60 (26.3% before the module starts), so the model can only address the remaining withdrawals.

**Leakage controls.**
- All features use activity before day 60 only.
- The unregistration date is never used as a feature.
- Preprocessing is fitted on training data only, inside a scikit-learn pipeline.

**Temporal split.** Train on past cohorts, validate and test on later ones:

| Split | Presentations | Students | Withdrawal rate |
|---|---|---|---|
| Train | 2013B, 2013J | 11,366 | 13.8% |
| Validation | 2014B | 6,188 | 16.1% |
| Test | 2014J | 8,748 | 15.0% |

A random split was avoided because 3,538 students appear in more than one presentation. In the test set, 686 of 8,436 students (8.1%) also appear in training, which mirrors real use where a returning student's history is available.

**Features (14).** Demographics and enrolment (gender, region, education, IMD band, age band, disability, previous attempts, studied credits) and behaviour before day 60 (total clicks, active days, clicks in the last 14 days before day 60, assessments submitted, mean score, late submissions).

**Models.** Logistic regression (demographics only, as a baseline), logistic regression with all features, and histogram gradient boosting.

## Results

**Validation (2014B)**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Random | 0.500 | 0.161 |
| Logistic regression, demographics only | 0.572 | 0.202 |
| Logistic regression, all features | 0.681 | 0.301 |
| Gradient boosting, all features | 0.676 | 0.302 |

Gradient boosting did not improve on logistic regression, so logistic regression was chosen for its interpretability.

**Threshold.** Assuming a support team could contact about 20% of students, a threshold of 0.20 was chosen on validation (flagging 21% of students).

**Test (2014J), final model refit on train + validation, run once**

| Metric | Value |
|---|---|
| ROC-AUC | 0.675 |
| PR-AUC | 0.269 (random: 0.150) |
| Students flagged at 0.20 | 1,891 of 8,748 (21.6%) |
| Recall | 38.6% (508 of 1,316 withdrawals caught) |
| Precision | 26.9% |

Performance held up on unseen future data (ROC-AUC 0.681 on validation, 0.675 on test). It is a moderate model: 808 of 1,316 withdrawals were still missed.

## Explainability (SHAP)

The strongest drivers were early coursework scores, number of submissions, VLE activity, late submissions and recent activity. In plain terms:
- Low early scores, fewer submissions and late submissions raise predicted risk.
- Going quiet in the two weeks before day 60 raises risk: 20.8% of these students withdrew, against 13.6% of those still active.
- A declared disability raises predicted risk (see the fairness section).

These are associations the model uses, not causes of withdrawal.

## Fairness

Group-level recall and false positive rates on the test set showed gaps:
- **Gender:** recall 6.5 points lower and false positive rate 4.5 points higher for female students.
- **Disability:** 46.8% of disabled students flagged against 19.1% of others; false positive rate 42.7% against 16.4%.
- **Age:** recall 7.8 points lower for students aged 35 to 55.
- **IMD:** flagging rises with deprivation; students with unknown IMD were under-flagged (recall 22.0%).

Full tables and discussion are in `notebooks/02_baseline.ipynb` (section 11).

## Key finding: silent dropouts

542 students had no VLE activity before day 60. Their withdrawal rate was similar to other students (13.5% vs 14.8%), but 77.5% failed, against 25.7% of students who clicked. These students disengage without formally withdrawing, so a withdrawal-only target misses them.

## Limitations

- Moderate performance; the earliest withdrawals happen before day 60 and are out of scope.
- One threshold for all groups; no confidence intervals on fairness gaps; some small subgroups.
- The 20% capacity figure is an assumption, not an institutional figure.
- Data is from 2013 to 2014 at one university.

## Next steps

- Bootstrap confidence intervals for fairness gaps.
- Retrain without gender and disability features and compare.
- Test a Withdrawn-or-Fail target to capture silent dropouts.
- Compare an earlier cutoff (day 30).

## How to run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download OULAD into `data/raw/`, then open `notebooks/02_baseline.ipynb` and run all cells. Results are deterministic (fixed random seeds).

## Repository structure

```
src/data.py                 loading, cleaning, day-60 cohort and split
notebooks/01_explore.ipynb  data exploration and quality checks
notebooks/02_baseline.ipynb features, models, evaluation, SHAP, fairness
reports/figures/            SHAP plot
requirements.txt            pinned dependencies
```