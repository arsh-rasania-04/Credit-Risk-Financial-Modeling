# Lending Club | Credit risk and portfolio backtesting

Run python review.py /path/to/loan_filtered.csv from this folder. Install dependencies with python -m pip install -r requirements.txt on Linux. On Mac use xgboost instead of xgboost-cpu. No borrower records are bundled. The script writes three aggregate CSVs in the current directory.

## What changed

The original notebook's XGBoost AUC of 0.6616, logistic AUC of 0.6584 and $21,924,837.64 versus $10,226,499.01 were reproduced separately using the original scripts and notebook formula. That experiment searched cutoffs on 2015 outcomes and used one year of simple interest on repaid loans and a 60% loss on charged-off loans. These are simulated values. The replacement script implements only the revised analysis.

All 200,000 unique loans had 36-month terms and fully paid or charged-off outcomes. Training uses 2013 (36,894), sigmoid calibration uses Jan–Jun 2014 (26,176), policy selection uses Jul–Dec 2014 (33,249), and evaluation uses 2015 (103,681). Median imputation, scaling and encoding use the training cohort. Grades, rates and repayment fields are excluded from model features. The logistic baseline is unweighted and XGBoost uses class weighting. Calibration reduced XGBoost Brier score from 0.2225 to 0.1224 while leaving ranking unchanged. Mean calibrated risk was 12.91% versus 14.83% charged off. Logistic regression had slightly higher AUC (0.6518 versus 0.6489).

## Interpreting the CSVs

- metrics.csv records ranking, probability error and mean scores.
- policies.csv compares all loans, grades A–D and a calibrated score cutoff. Select the cutoff with highest validation net cash on a 0–1 grid in steps of 0.001 for each scenario. The observed-cash cutoff retained 103,669 of 103,681 loans. Keeping all loans produced slightly more net cash. Stress scenarios replace actual net principal losses with 50%, 60% or 70% of original principal on charge-offs, retaining recorded interest and late fees.
- matched.csv compares ranking policies at identical monthly funding. Each month, fund the lowest risk scores up to the A–D budget, prorating the marginal loan. Grades A–D returned $83.677M net cash versus $83.407M for XGBoost and $83.334M for logistic regression on $1.276B each. The $270,486 difference between grades and XGBoost is small (2.12 basis points) and no statistical significance is claimed.

Net cash equals total payments including recoveries less funded principal and collection fees. It excludes financing, servicing, discounting and other costs. Ratios are cumulative, not annualized. This retrospective comparison covers previously issued loans only. Some earlier cohort outcomes matured after 2015 began, so the analysis cannot simulate what a lender knew at the time. The original notebook also already examined 2015. For a prospective test, acquire earlier mature cohorts and an untouched later evaluation period.
