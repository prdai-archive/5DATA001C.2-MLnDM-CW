# Coursework Decision Log

> This file tracks all decisions, data issues, fixes, and rationale throughout the coursework.
> Reference this when writing the Analysis Report.

---

## Deliverables Checklist

- [ ] **Analysis Report** (Word, max 20 pages, Arial 10pt, 1-inch margins, single-spaced)
  - [ ] Case Study A: Tasks 1-5 (Classification, 43 marks)
  - [ ] Case Study B: Tasks 1-3 (Regression, 36 marks)
- [ ] **Notebook 1** (.ipynb) - Data Understanding & Preprocessing (7 marks)
  - [ ] Code AND results present
  - [ ] Every code line has a comment above it
  - [ ] Every Code Cell has a Text Cell above referencing source session
  - [ ] Author name, peer reviewer name, review date at top
- [ ] **Notebook 2** (.ipynb) - Classification & Hyperparameter Tuning (7 marks)
  - [ ] Same requirements as Notebook 1
- [ ] **Notebook 3** (.ipynb) - Ensemble + Regression DT (7 marks)
  - [ ] Same requirements as Notebook 1

---

## A - Task 1: Variable Retention Decisions (Classification)

### Variables PRESENT in Dataset

| Variable | Dataset Column | Decision | Justification (Lecture Reference) |
|---|---|---|---|
| ID | `id` | **DROP** | Unique identifier with no predictive value. Week 1 notes: "Remove variables that do not contribute to the analysis" — IDs are arbitrary and would mislead distance-based models like KNN. |
| Age | `age` | **RETAIN** | Demographic factor affecting creditworthiness. Older applicants may have more stable finances (Mester, 1997). Week 1: retain features with potential predictive power. |
| Income | `income` | **RETAIN** | Core financial indicator. Higher income suggests better repayment capacity. Directly relevant to loan risk assessment. |
| Home Ownership | `home_ownership` | **RETAIN** | Reflects financial stability and asset ownership. Homeowners (OWN/MORTGAGE) may present lower risk than renters. |
| Employment Length | `emplyment_length` | **RETAIN** | Longer employment indicates income stability and job security, relevant to repayment ability. |
| Loan Intent | `loan_intent` | **RETAIN** | Purpose of borrowing affects risk profile — e.g., debt consolidation vs. venture capital carry different risk levels. |
| Loan Amount | `loan_amount` | **RETAIN** | Core lending variable — larger loans carry higher risk of default. |
| Loan Interest Rate | `loan_interest_rate` | **RETAIN** | Reflects the lender's initial risk assessment of the borrower. Higher rates often assigned to riskier applicants. |
| LTI Ratio | `loan_income_ratio` | **RETAIN** | Key risk metric taught in Week 1 — the loan-to-income ratio directly measures borrower leverage. Industry-standard lending metric. |
| Payment Default on File | `payment_default_on_file` | **RETAIN** | Direct credit history indicator. Prior defaults are strong predictors of future defaults (Khandani et al., 2010). |
| Credit History Length | `credit_history_length` | **RETAIN** | Longer credit history provides more data for reliable assessment. Week 4: more features = better model if relevant. |
| Loan Approval Status | `loan_approval_status` | **RETAIN (TARGET)** | This IS the classification target variable — what we are predicting. |
| Maximum Loan Amount | `max_allowed_loan` | **DROP** | This is the REGRESSION target (Case Study B). For classification it causes **data leakage** — approved loans have positive values, rejected have 0, so it perfectly reveals the target. Week 3: avoid features that leak target information. |

### Variables MISSING from Dataset (in spec but not in CSV)

| Variable | Decision | Note |
|---|---|---|
| Sex | **DROP (NOT AVAILABLE)** | Column not present in provided dataset. Note: Would also raise ethical concerns re: gender discrimination in lending. |
| Education Qualifications | **DROP (NOT AVAILABLE)** | Column not present in provided dataset. Would have been retained as education level affects income potential and creditworthiness. |
| Credit Application Acceptance | **DROP (NOT AVAILABLE)** | Column not present in provided dataset. Based on spec encoding (Yes:0, No:1), this appears to be an alternative encoding of Loan Approval Status — would be redundant/leaky. |

### Classification Feature Summary
- **Input features (10):** age, income, home_ownership, emplyment_length, loan_intent, loan_amount, loan_interest_rate, loan_income_ratio, payment_default_on_file, credit_history_length
- **Target (1):** loan_approval_status
- **Dropped (2):** id, max_allowed_loan

---

## B - Task 1: Variable Retention Decisions (Regression)

For the regression subset, we use ONLY approved loans (loan_approval_status = 0).

| Variable | Decision | Justification |
|---|---|---|
| ID | **DROP** | Same as classification — no predictive value. |
| age | **RETAIN** | Age may influence the max loan amount offered. |
| income | **RETAIN** | Primary determinant of how much a lender will offer. |
| home_ownership | **RETAIN** | Asset-backed borrowers may receive higher offers. |
| emplyment_length | **RETAIN** | Job stability influences lending limits. |
| loan_intent | **RETAIN** | Loan purpose affects risk and therefore max offer. |
| loan_amount | **RETAIN** | The requested amount contextualises the max offer. |
| loan_interest_rate | **RETAIN** | Rate reflects risk — affects how much lender will offer. |
| loan_income_ratio | **RETAIN** | LTI ratio directly constrains maximum lending. |
| payment_default_on_file | **RETAIN** | Default history limits max offer. |
| credit_history_length | **RETAIN** | Longer history → more confidence → potentially higher offers. |
| loan_approval_status | **DROP** | All rows are approved (=0), so this is constant — no variance, no predictive value. |
| max_allowed_loan | **RETAIN (TARGET)** | This IS the regression target. |

### Regression Feature Summary
- **Input features (10):** age, income, home_ownership, emplyment_length, loan_intent, loan_amount, loan_interest_rate, loan_income_ratio, payment_default_on_file, credit_history_length
- **Target (1):** max_allowed_loan
- **Dropped (2):** id, loan_approval_status
- **Subset:** Only approved loans (loan_approval_status == 0), ~50,295 rows

---

## A - Task 3a: Data Issues Found & Proposed Fixes

| # | Variable | Issue Found | Proposed Fix | Justification (Lecture Reference) |
|---|---|---|---|---|
| 1 | `age` | 6 missing values (0.01%) | **Drop rows** (case-wise deletion) | Week 1: "If missing data is less than 5%, case-wise deletion is acceptable" — MCAR likely since only 6/58645 records. |
| 2 | `loan_interest_rate` | 11 missing values (0.02%) | **Drop rows** (case-wise deletion) | Week 1: Same rationale — proportion well below 5% threshold. MCAR assumed. |
| 3 | `payment_default_on_file` | 5 missing values (0.01%) | **Drop rows** (case-wise deletion) | Week 1: Same rationale — negligible proportion. |
| 4 | `age` | Outlier: max value = 123 (unrealistic) | **Remove outliers using IQR method** or cap at domain-realistic maximum (e.g., 100) | Week 1: "Outliers appear to be inconsistent with other data values" — age of 123 is biologically implausible. IQR method taught in Week 1 practical. |
| 5 | `emplyment_length` | Outlier: max value = 150 years (impossible) | **Remove outliers using IQR method** | Week 1: Same rationale — 150 years of employment is physically impossible. |
| 6 | `loan_interest_rate` | Negative values: min = -11.14% (impossible) | **Remove rows with negative interest rates** | Interest rates cannot be negative in consumer lending. These are data entry errors. Week 1: "Are they errors? Can you identify if the outlier is a genuine measurement error?" |
| 7 | `home_ownership` | Categorical — needs encoding | **LabelEncoder** | Week 1: "Machine learning algorithms cannot process categorical variables in string format" — use LabelEncoder for automated encoding. |
| 8 | `loan_intent` | Categorical — needs encoding | **LabelEncoder** | Same as above. |
| 9 | `payment_default_on_file` | Categorical (Y/N) — needs encoding | **Map to binary (Y=1, N=0)** | Week 1: manual mapping appropriate for binary categories with clear interpretation. |
| 10 | `emplyment_length` | Column name misspelled (`emplyment_length`) | **Rename to `employment_length`** | Data quality — correct obvious typos for clarity. |
| 11 | Numeric features | Different scales (income: 4200-1.9M vs age: 20-123) | **StandardScaler (z-score standardization)** | Week 1: "Features with larger scales will dominate distance calculations" — critical for KNN and Logistic Regression. StandardScaler taught as preferred method. |
| 12 | `max_allowed_loan` (regression subset) | 3 rows with large negative values (-2.4M, -111K, -89K) | **Remove these rows** (data entry errors) | Negative loan amounts are physically impossible. These are in the rejected subset so won't affect regression. |

---

## Key Encoding Decisions

| Variable | Encoding Method | Mapping |
|---|---|---|
| `home_ownership` | LabelEncoder | MORTGAGE=0, OTHER=1, OWN=2, RENT=3 (alphabetical) |
| `loan_intent` | LabelEncoder | DEBTCONSOLIDATION=0, EDUCATION=1, HOMEIMPROVEMENT=2, MEDICAL=3, PERSONAL=4, VENTURE=5 |
| `payment_default_on_file` | Manual map | N=0, Y=1 |

---

## Target Variable Analysis

### Classification Target: `loan_approval_status`
- 0 (Approved): 50,295 (85.7%)
- 1 (Rejected): 8,350 (14.3%)
- **Class imbalance present** — will need stratified train-test split
- Success criteria focuses on Reject class (minority) — Recall for class 1 is critical

### Regression Target: `max_allowed_loan` (approved subset only)
- Range: ~35,000 to ~2.6M GBP (after removing negatives)
- Mean: ~69,755
- Median: ~62,392
- Right-skewed distribution expected

---

## Train-Test Split Decision

- **Ratio:** 75:25 (train:test) — standard ratio per Week 3 lecture notes
- **Stratification:** `stratify=y` to maintain class proportions — Week 4: "stratify=y in train_test_split to maintain class proportions"
- **Random state:** `random_state=42` for reproducibility — Week 3: "random_state for reproducibility"
- Both conditions satisfy Task 4b-iii: same test instances + same class ratio in both splits

---

## Model Specifications (for Report Task 4a)

| Algorithm | Type | Learnable Parameters | Strategic Hyperparameters |
|---|---|---|---|
| Naive Bayes (GaussianNB) | Parametric | Class priors P(y), mean and variance of each feature per class | `var_smoothing` (Laplace-like smoothing) |
| Logistic Regression | Parametric | Weight coefficients (betas), intercept | `C` (regularization strength), `solver`, `max_iter` |
| KNN | Non-parametric | None (lazy learner — stores training data) | `n_neighbors` (k), `metric` (distance measure), `weights` |

---

## Scaling Decision

- **Method:** StandardScaler (z-score: (X - mean) / std)
- **Why:** Week 1 lectures recommend standardization over min-max when outliers present; also preserves distribution shape. Critical for KNN (distance-based) and Logistic Regression (gradient-based).
- **Applied to:** All numeric input features after encoding
- **Timing:** Fit on training data, transform both train and test (prevent data leakage)

---

## Progress Tracker

- [x] Dataset loaded and explored
- [x] Variable retention decisions made (Classification + Regression)
- [x] Data issues identified
- [x] Fix strategies decided with lecture references
- [x] Notebook 1: Implement data cleaning and preparation
- [x] Notebook 1: Create classification subset → 57,348 rows x 11 cols (10 features + target)
- [x] Notebook 1: Create regression subset → 49,136 rows x 11 cols (10 features + target)

### Actual Cleaned Dataset Stats
- **Classification subset:** 57,348 rows (from 58,645 original — removed ~1,297 rows)
  - Approved (0): 49,139 (85.69%)
  - Rejected (1): 8,209 (14.31%)
- **Regression subset:** 49,136 rows (approved loans only, after cleaning)
  - max_allowed_loan range: 232 to 2,638,778 GBP
  - max_allowed_loan mean: 80,433.40 GBP
- [x] Notebook 2: Build NB, LR, KNN classifiers
- [x] Notebook 2: Evaluate with confusion matrix, classification report, AUC-ROC
- [x] Notebook 2: GridSearchCV hyperparameter tuning

### Classification Results (Default Models — Reject Class Metrics)

| Metric | NB | LR | KNN (k=5) |
|---|---|---|---|
| Accuracy | 0.8552 | 0.8917 | 0.9125 |
| Recall (Reject) | 0.6267 | 0.3933 | 0.5424 |
| Precision (Reject) | 0.4954 | 0.7238 | 0.7789 |
| F1 (Reject) | 0.5534 | 0.5096 | 0.6395 |
| AUC-ROC | 0.8627 | 0.8775 | 0.8570 |

### Best Model: KNN (k=5, Manhattan) — tuned F1=0.6446, Recall=0.5419, Precision=0.7954
- Highest F1 balances both parts of success criteria
- High Precision: when it predicts Reject, ~80% are correct
- Moderate Recall: catches ~54% of actual Rejects

### GridSearchCV Best Hyperparameters
- **NB:** var_smoothing=1e-11 (no improvement)
- **LR:** C=10, solver=lbfgs (no improvement on test)
- **KNN:** n_neighbors=5, metric=manhattan (marginal F1 improvement +0.005)

### Ensemble Decision (for Notebook 3)
- Choose **NB + KNN** — complementary strengths
  - NB brings highest Recall (0.6267) — catches more Rejects
  - KNN brings highest Precision (0.7789) and F1 (0.6395) — accurate when predicting Reject
  - Soft voting averages probabilities, leveraging both models' strengths
- [x] Notebook 3: Voting ensemble (NB + KNN, soft voting)
- [x] Notebook 3: DT Regression (fully grown + pruned to 4 levels)
- [x] Notebook 3: Evaluate regression with MSE, MAE, R-squared
- [x] Notebook 3: Predict for Client 60256
- [ ] Analysis Report: All tasks written up

### Ensemble Results (NB + KNN, Soft Voting)

| Model | Recall | Precision | F1 | AUC-ROC |
|---|---|---|---|---|
| Naive Bayes (Base) | 0.6267 | 0.4954 | 0.5534 | 0.8627 |
| KNN (Base, k=5 Manhattan) | 0.5419 | 0.7954 | 0.6446 | 0.8589 |
| **Ensemble (NB+KNN Soft)** | **0.6058** | **0.6647** | **0.6339** | **0.8896** |

**Key finding:** Ensemble achieves BEST AUC-ROC (0.8896) and balances Recall/Precision better than either base learner. F1 (0.6339) is between the two bases. Ensemble improves AUC-ROC significantly.

### Regression Results

| Metric | DT-1 (Fully Grown) | DT-2 (Pruned d=4) |
|---|---|---|
| MSE | 87,363,894 | 366,404,963 |
| MAE | 1,200 | 11,394 |
| R-Squared | 0.9665 | 0.8593 |

**DT-1 Properties:** depth=25, 21,318 leaves (overfitting risk)
**DT-2 Properties:** depth=4, 16 leaves (interpretable, generalises better)

### Best Regression Model Decision
- **DT-2 (Pruned)** if prioritising generalisation and interpretability
- **DT-1 (Fully Grown)** has much better metrics but may overfit
- Per success criteria ("extreme values are a real concern"): DT-1's lower MSE means it handles extreme values better on test data
- BUT DT-1 with 21K leaves likely overfits → may fail on truly unseen data
- **Recommendation: Context-dependent** — need to discuss in report

### Client 60256 Prediction
- DT-1 prediction: GBP 71,620.00
- DT-2 prediction: GBP 71,772.45
- Decision path (DT-2): income <= 93,325 → income <= 57,582 → income > 41,958 → age > 28.5 → Leaf: GBP 71,772.45 (2,469 samples)
- Income is the dominant splitting feature
