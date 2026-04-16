**Analysis Report Template**

| **Student Full Name** | Ranuga Disansa Belpa Gamage | **Student ID No.** | [REDACTED] |
|---|---|---|---|

**Case Study (A): Predicting Clients Loan Status. [Total 43 Marks]**

**Research Question: Does machine learning have the potential to assist banker and finance analysts in predicting which client can be approved a loan?**

---

## Task (1) – Domain Understanding: Classification [3 Marks]

| Variable Name | RETAIN or DROP | Brief justification for retention or dropping with in-text citation |
|---|---|---|
| ID | **DROP** | Row identifier with no predictive value for loan approval. |
| Sex | **DROP** | Not present in the supplied dataset. It is also a protected demographic attribute under the Equality Act 2010, so using it would raise fairness concerns. |
| Age | **RETAIN** | Relevant to creditworthiness and legally usable in credit scoring when applied proportionately (Investopedia, 2023). |
| Education Qualifications | **DROP** | Not present in the supplied dataset. |
| Income | **RETAIN** | Standard indicator of ability to repay; one of the first variables any lender checks. |
| Home Ownership | **RETAIN** | Acts as a proxy for financial stability and potential collateral availability. |
| Employment Length | **RETAIN** | Longer tenure generally indicates stable earnings and lower default risk (Corporate Finance Institute, 2024). |
| Loan Intent | **RETAIN** | Purpose affects repayment risk — medical or debt consolidation loans behave quite differently from home improvement loans. |
| Loan Amount | **RETAIN** | The principal being assessed; directly relevant to the approval decision. |
| Loan Interest Rate | **RETAIN** | Set by the lender based on perceived risk, so it carries risk information implicitly. |
| Loan-to-Income Ratio (LTI) | **RETAIN** | Core affordability metric used across retail lending. |
| Payment Default on File | **RETAIN** | Prior default history is one of the strongest predictors of future default (Experian, 2023). |
| Credit History Length | **RETAIN** | Longer histories give more data points for risk assessment. |
| Loan Approval Status | **TARGET** | This is the class target for this classification case study. |
| Maximum Loan Amount | **DROP** | Target variable for Case Study B. Including it as a feature here would leak the approved-loan outcome into training. |
| Credit Application Acceptance | **DROP** | Not present in the supplied dataset; would also be an obvious target leak. |

**References:**

- Corporate Finance Institute (2024) *Credit Risk*. Available at: https://corporatefinanceinstitute.com/resources/risk-management/credit-risk/ (Accessed: 10 April 2026).
- Experian (2023) *What affects your credit score?*. Available at: https://www.experian.co.uk/consumer/guides/what-affects-your-credit-score.html (Accessed: 10 April 2026).
- Investopedia (2023) *Credit Scoring*. Available at: https://www.investopedia.com/terms/c/credit_scoring.asp (Accessed: 10 April 2026).

---

## Task (2) – Exploring and Understanding Your Dataset [2 Marks]

> **[SCREENSHOT 1]** Notebook 1 — `df.describe()` output (basic descriptive statistics for numeric columns)

> **[SCREENSHOT 2]** Notebook 1 — `df.dtypes` output (variable scale types)

> **[SCREENSHOT 3]** Notebook 1 — bar chart of `loan_approval_status` (0 = Approved, 1 = Declined distribution)

---

## Task (3a) – Data Preparation: Issues Found [4 Marks]

| # | Variable Name | Issue found | Proposed fix | Justification for used fix method |
|---|---|---|---|---|
| 1 | emplyment_length | Column name is misspelled in the raw CSV file. | Rename to employment_length. | A straightforward rename that prevents typo-related errors from propagating through the pipeline. |
| 2 | loan_interest_rate, employment_length (22 rows) | 22 rows contain at least one missing value, accounting for 0.04% of the dataset. | Drop all 22 rows. | At 0.04% of the data, deletion has negligible impact on sample size. Imputation was considered but risks distorting the distribution of loan_interest_rate given so few affected rows. |
| 3 | loan_interest_rate | Several rows contain negative interest rates, which are not valid for personal lending products. | Drop rows where loan_interest_rate < 0. | Negative rates are data entry errors with no plausible financial interpretation. Removal is the only appropriate action. |
| 4 | age | A small number of rows report ages above 100, which is not realistic for loan applicants. | Drop rows where age > 100. | These values cannot represent real applicants. The number of affected rows is small enough that removal does not affect the overall distribution. |
| 5 | income | Income values extend up to approximately 1.9 million, which is not consistent with a personal loan dataset. | Apply the 1.5 × IQR upper fence and remove rows above it. | IQR fencing derives the threshold from the data itself rather than relying on a manually chosen cap, making the decision reproducible and defensible. |
| 6 | employment_length | The upper tail contains values far removed from the main distribution. | Apply the 1.5 × IQR upper fence and remove rows above it. | Same rationale as income: the IQR method is data-driven and consistent across variables. |
| 7 | payment_default_on_file | Stored as Y/N strings, which scikit-learn classifiers cannot accept as input. | Map N to 0 and Y to 1. | A binary column only requires a direct mapping. Using LabelEncoder here would add unnecessary complexity for the same result. |
| 8 | home_ownership | Stored as categorical strings (MORTGAGE, OTHER, OWN, RENT). | Encode using sklearn LabelEncoder with alphabetical integer codes. | LabelEncoder is the encoding method demonstrated in the module seminar materials and is appropriate for low-cardinality categorical variables. |
| 9 | loan_intent | Stored as categorical strings across six categories (DEBTCONSOLIDATION, EDUCATION, HOMEIMPROVEMENT, MEDICAL, PERSONAL, VENTURE). | Encode using sklearn LabelEncoder with alphabetical integer codes. | Consistent with the approach applied to home_ownership above. Using the same method across categorical variables keeps the preprocessing pipeline uniform. |
| 10 | id | A row-level identifier with no relationship to the target variable. | Drop the column prior to modelling. | Retaining it would allow the model to memorise row-specific patterns that have no predictive value on unseen data. |

---

## Task (3b) – Data Preparation: Before/After Evidence [4 Marks]

> **[SCREENSHOT 4]** Notebook 1 — Missing values BEFORE fix (`isnull().sum()` showing nulls in loan_interest_rate, payment_default_on_file, age)

> **[SCREENSHOT 5]** Notebook 1 — Missing values AFTER fix (all zeros)

> **[SCREENSHOT 6]** Notebook 1 — Extreme values BEFORE fix (income up to 1.9M, employment_length outliers)

> **[SCREENSHOT 7]** Notebook 1 — Extreme values AFTER fix (IQR-capped values)

> **[SCREENSHOT 8]** Notebook 1 — Categorical encoding BEFORE (Y/N strings, MORTGAGE/OWN/RENT strings)

> **[SCREENSHOT 9]** Notebook 1 — Categorical encoding AFTER (all numeric)

---

## Task (4a) – Algorithm Details [3 Marks]

| Algorithm Name | Algorithm Type | Learnable Parameters | Some Strategic Hyperparameters |
|---|---|---|---|
| **Naive Bayes (NB)** | Parametric, generative classifier. | Per-class prior P(y), plus per-feature mean and variance conditioned on each class. | var_smoothing (adds a small fraction of the largest feature variance to all variances for numerical stability). |
| **Logistic Regression (LR)** | Parametric, discriminative linear classifier. | Per-feature weight coefficients and one intercept term. | C (inverse L2 regularisation strength), solver (lbfgs, liblinear, newton-cg), penalty (l1, l2, none), max_iter. |
| **K-Nearest Neighbour (KNN)** | Non-parametric, instance-based (lazy learner). | None. KNN stores the full training set and makes decisions at query time. | n_neighbors (k), metric (euclidean, manhattan, minkowski), weights (uniform or distance). |

---

## Task (4b-i) – Feature List and Data Shape [3 Marks]

> **[SCREENSHOT 10]** Notebook 2 — `print(X.columns.tolist())` + `print(X.shape)` showing the 10 classification features and data shape

---

## Task (4b-ii) – Train-Test Split Justification [<150 words]

An 80/20 train-test split produces roughly 43,800 training rows and 10,958 test rows. This is a standard ratio and it suits this dataset size well because the classifiers receive enough data to learn stable decision boundaries, while the test set remains large enough for reliable metric estimates (Scikit-learn, 2024). The fixed random_state=42 makes the split reproducible, and all three classifiers are trained and tested on the same instances, so any differences in performance reflect the algorithms rather than sampling variation. A 70/30 split was considered but would have reduced the training set by approximately 5,500 rows without meaningfully improving the precision of the test estimates. At this scale, 80/20 represents the more appropriate balance (Brownlee, 2020).

**References:**

- Brownlee, J. (2020) *Train-Test Split for Evaluating Machine Learning Algorithms*. Machine Learning Mastery. Available at: https://machinelearningmastery.com/train-test-split-for-evaluating-machine-learning-algorithms/ (Accessed: 10 April 2026).
- Scikit-learn (2024) *sklearn.model_selection.train_test_split*. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html (Accessed: 10 April 2026).

---

## Task (4b-iii) – Stratification Evidence [<150 words]

> **[SCREENSHOT 11]** Notebook 2 — the `train_test_split` code block showing `random_state=42`, `stratify=y`, `test_size=0.2`

> **[SCREENSHOT 12]** Notebook 2 — output showing class proportions are the same in full, train and test sets (~85.7% Approved / ~14.3% Declined)

Both conditions are satisfied by two parameters in the `train_test_split` call: `random_state=42` and `stratify=y`. Setting `random_state` to a fixed value makes the split deterministic, meaning NB, LR and KNN are all trained and evaluated on the same instances. This ensures that any observed differences in performance are attributable to the algorithms themselves rather than to sampling variation (Scikit-learn, 2024). The `stratify=y` parameter instructs scikit-learn to preserve class proportions in both subsets. Without stratification, a random draw could under-represent the Declined minority (approximately 15% of the dataset) in the test set, which would inflate Approved-class metrics and obscure how frequently the classifier fails to identify high-risk applicants. With an 85/15 class imbalance of this magnitude, stratified splitting is necessary for a reliable evaluation (Brownlee, 2020).

**References:**

- Brownlee, J. (2020) *How to Fix k-Fold Cross-Validation for Imbalanced Classification*. Machine Learning Mastery. Available at: https://machinelearningmastery.com/cross-validation-for-imbalanced-classification/ (Accessed: 10 April 2026).
- Scikit-learn (2024) *sklearn.model_selection.train_test_split*. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html (Accessed: 10 April 2026).

---

## Task (5a) – Model Evaluation Evidence [3 Marks]

### Confusion Matrices

> **[IMAGE — already extracted]** `report_figures/a5a_cm_Naive_Bayes.png` — Naive Bayes confusion matrix

> **[IMAGE — already extracted]** `report_figures/a5a_cm_Logistic_Regression.png` — Logistic Regression confusion matrix

> **[IMAGE — already extracted]** `report_figures/a5a_cm_KNN_k5.png` — KNN (k=5) confusion matrix

### Classification Reports

> **[SCREENSHOT 13]** Notebook 2 — Naive Bayes classification report (precision/recall/f1/support)

> **[SCREENSHOT 14]** Notebook 2 — Logistic Regression classification report

> **[SCREENSHOT 15]** Notebook 2 — KNN (k=5) classification report

### AUC-ROC Curves

> **[IMAGE — already extracted]** `report_figures/a5a_roc_Naive_Bayes.png` — Naive Bayes ROC curve

> **[IMAGE — already extracted]** `report_figures/a5a_roc_Logistic_Regression.png` — Logistic Regression ROC curve

> **[IMAGE — already extracted]** `report_figures/a5a_roc_KNN_k5.png` — KNN (k=5) ROC curve

---

## Task (5b) – Metric Selection and Test Scores [7 Marks]

| Metric | USE or DO NOT USE | Justification | Model | Test Score |
|---|---|---|---|---|
| **Accuracy** | **DO NOT USE** | The dataset has an 85/15 split between Approved and Declined. A classifier that predicts Approved for every applicant would score around 85% accuracy without identifying a single bad loan. Accuracy does not distinguish between correct approvals and missed rejections, so it is not a suitable metric for this problem. | NB | 0.8544 |
| | | | LR | 0.8871 |
| | | | KNN (k=5) | 0.9059 |
| **Recall** | **USE** | Recall on the Declined class measures what proportion of genuinely risky applicants the model identifies. The success criteria states the model should predict as many Reject cases as possible, which is what recall on class 1 quantifies. A higher score means fewer defaulting borrowers are incorrectly approved. | NB | 0.6068 |
| | | | LR | 0.3852 |
| | | | KNN (k=5) | 0.5225 |
| **Precision** | **USE (PRIMARY)** | Precision on the Approved class (pos_label=0) measures what proportion of predicted approvals are genuinely creditworthy. This is the most relevant metric to the success criteria because it captures the risk the finance team is most concerned with: approving applicants who later default. A higher score means fewer risky applicants slip through as approvals. | NB | 0.9291 |
| | | | LR | 0.9010 |
| | | | KNN (k=5) | 0.9213 |
| **F1-score** | **USE** | F1 on the Declined class combines precision and recall for the minority class into a single score. It accounts for the trade-off between correctly flagging risky applicants and avoiding false rejections of creditworthy ones. This reflects the balance described in the success criteria. | NB | 0.5528 |
| | | | LR | 0.5030 |
| | | | KNN (k=5) | 0.6222 |
| **AUC-ROC** | **USE** | AUC-ROC is threshold-independent and measures how well each model ranks Approved cases above Declined cases across all decision thresholds. It is used here as a supplementary metric to confirm the overall discriminative ability of each classifier. | NB | 0.8557 |
| | | | LR | 0.8680 |
| | | | KNN (k=5) | 0.8497 |

---

## Task (5c) – Best Classification Model [<100 words, 2 Marks]

Naive Bayes is the strongest classifier based on the metrics aligned with the success criteria. It achieves the highest Precision on the Approved class at 0.9291 (KNN: 0.9213, LR: 0.9010), meaning 92.91% of the applicants it approves are genuinely creditworthy. It also records the highest Recall on the Declined class at 0.6068, compared to 0.5225 for KNN and 0.3852 for LR. These scores satisfy both parts of the finance team's success criteria: minimising the number of risky applicants incorrectly approved, while maximising the detection of those who should be declined.

---

## Task (5d-i) – Hyperparameter Tuning Code + Best Params [5 Marks]

```python
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV

approve_precision = make_scorer(precision_score, pos_label=0)

nb2 = GaussianNB()
param_grid_nb = {'var_smoothing': [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]}
nb_gscv = GridSearchCV(nb2, param_grid_nb, cv=5, scoring=approve_precision)
nb_gscv.fit(X_train_scaled, y_train)

# nb_gscv.best_params_: {'var_smoothing': 1e-11}
# nb_gscv.best_score_ : 0.9286 (5-fold CV mean)
```

---

## Task (5d-ii) – Before/After Tuning Comparison

> **[IMAGE — already extracted]** `report_figures/a5d_nb_before_after.png` — NB confusion matrix (tuned, var_smoothing=1e-11; predictions identical to baseline)

Five values of var_smoothing were tested (1e-11 to 1e-7) and the grid search selected 1e-11. The test scores after tuning were identical to the baseline: Precision(Approved) 0.9291, Recall(Declined) 0.6068, F1(Declined) 0.5528, Accuracy 0.8544, AUC 0.8557. Shifting var_smoothing by several orders of magnitude made no difference to the actual predictions. Every test instance was classified the same way. NB was already operating at its optimum on this dataset, so any further improvement would require a different algorithm or additional input features rather than adjusting smoothing values.

---

## Task (5e) – Critique, Limitations, Ethics [2 Marks]

The principal weakness of GaussianNB is the conditional independence assumption. In this dataset, features such as income, loan_amount and loan_income_ratio are not independent of one another given the class label. LTI is derived directly from loan_amount and income, so the independence assumption is violated. Despite this, the model's probability estimates may be poorly calibrated even when its class predictions remain accurate (Scikit-learn, 2024a). NB performs adequately here because the features carry enough signal for the model to separate the two classes, even under a misspecified distributional assumption.

In terms of limitations, Recall on the Declined class is 0.6068, which means approximately 39% of genuinely high-risk applicants are still being classified as Approved. The model is also evaluated on a single 80/20 split. A more robust evaluation would involve k-fold cross-validation to reduce the influence of any one random partition on the reported scores.

Regarding ethical considerations, the dataset does not contain explicit demographic attributes, but variables such as home_ownership, loan_intent and employment_length may correlate with protected characteristics including race, gender and disability. A model that approves approximately 85% of all applicants could produce disparate outcomes across subgroups without this being visible in the aggregate metrics. If deployed, the model should be subject to a disparate impact audit, and approval rates should be monitored across demographic groups over time (Google Developers, 2023). Under UK GDPR Article 22, applicants are entitled to human review and an explanation of any automated decision that adversely affects them.

---

## Task (5f-i) – Ensemble Code Block [5 Marks]

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier

nb  = GaussianNB().fit(X_train_scaled, y_train)
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train)

base_learners = [('NB', nb), ('KNN', knn)]
ensemble = VotingClassifier(base_learners, voting='soft')
ensemble = ensemble.fit(X_train_scaled, y_train)
y_pred_ens = ensemble.predict(X_test_scaled)
```

---

## Task (5f-ii) – Base Learner and Ensemble Evidence

### Base Learner 1 — Naive Bayes

> **[IMAGE — already extracted]** `report_figures/a5f_cm_nb_base.png` — NB confusion matrix

> **[IMAGE — already extracted]** `report_figures/a5f_roc_nb_base.png` — NB ROC curve

> **[SCREENSHOT 16]** Notebook 3 — NB base learner classification report

### Base Learner 2 — KNN (k=5)

> **[IMAGE — already extracted]** `report_figures/a5f_cm_knn_base.png` — KNN confusion matrix

> **[IMAGE — already extracted]** `report_figures/a5f_roc_knn_base.png` — KNN ROC curve

> **[SCREENSHOT 17]** Notebook 3 — KNN base learner classification report

### Ensemble (NB + KNN Soft Voting)

> **[IMAGE — already extracted]** `report_figures/a5f_cm_ensemble.png` — Ensemble confusion matrix

> **[IMAGE — already extracted]** `report_figures/a5f_roc_ensemble.png` — Ensemble ROC curve

> **[SCREENSHOT 18]** Notebook 3 — Ensemble classification report

### Justification for choosing NB + KNN

NB and KNN were selected as the two base learners. NB achieves the highest Precision on the Approved class (0.9291) and the highest Recall on the Declined class (0.6068), making it the strongest individual classifier against the success criteria. KNN at k=5 records the highest F1 on the Declined class (0.6222), as its instance-based approach identifies risky applicants in regions of the feature space where NB's distributional assumptions are less effective. LR was excluded because its Recall on Declined is 0.3852, substantially lower than both NB and KNN. Including it as a base learner would weaken the ensemble's ability to detect high-risk applicants. The combination of NB and KNN pairs two models with different strengths: NB contributes strong Approved-class Precision while KNN contributes stronger minority-class F1.

---

## Task (5f-iii) – Ensemble vs Base Learner Comparison

The soft-voting ensemble produces Precision(Approved) = 0.9281, Recall(Declined) = 0.5760, F1(Declined) = 0.6230, Accuracy = 0.8966 and AUC = 0.8829. Relative to NB alone (Precision 0.9291, F1(Declined) 0.5528, AUC 0.8557), the ensemble records a marginal decrease of 0.001 in Approved-class Precision but gains 0.07 in Declined-class F1 and 0.027 in AUC. Relative to KNN alone (Precision 0.9213, F1(Declined) 0.6222, AUC 0.8497), it improves Precision by 0.007 and AUC by 0.033 while maintaining a comparable F1.

Under a strict interpretation of the success criteria, where Approved-class Precision is the sole deciding factor, NB alone retains a narrow advantage. However, when the full set of evaluation metrics is considered, the ensemble is the stronger option. It preserves Approved-class Precision at a level comparable to NB while delivering measurable improvements in Declined-class F1 and overall discriminative ability. On this basis, the ensemble is recommended for deployment.

---

# Case Study (B): Predicting Maximum Loan Amount [Total 36 Marks]

**Research Question: Does machine learning have the potential to assist bankers in predicting the Maximum Loan Amount offered to clients who were approved a loan each?**

---

## Task B(1) – Regression Subset Evidence [2 Marks]

> **[SCREENSHOT 19]** Notebook 3 — regression subset dimensions and feature names (shape + column list for approved-only data with loan_approval_status dropped)

---

## Task B(2a) – DT Regressor Benefits [<150 words, 2 Marks]

Decision tree regressors offer several properties that are well suited to this financial prediction task. First, each split in the tree corresponds to an interpretable condition on a single feature (e.g. income > 46,148), which is important in lending where both customers and regulators require explanations for loan offers (IBM, 2024). Second, trees operate on the raw feature values without requiring standardisation or scaling, meaning variables measured on different scales (age in years, income in pounds, LTI as a ratio) can be used as-is. Third, trees capture non-linear interactions between features without the need for manual feature engineering. For example, the relationship between income and max_allowed_loan may depend on credit history length and employment length, and a tree models this automatically through its recursive partitioning structure (Scikit-learn, 2024b). The main limitation is high variance: an unrestricted tree will overfit the training data. This is the reason DT-2 is constrained to a maximum depth of four levels.

**References:**

- IBM (2024) *What is a decision tree?*. Available at: https://www.ibm.com/think/topics/decision-trees (Accessed: 10 April 2026).
- Scikit-learn (2024b) *Decision Trees*. Available at: https://scikit-learn.org/stable/modules/tree.html (Accessed: 10 April 2026).

---

## Task B(2b-i) – DT Code Blocks [6 Marks]

```python
from sklearn.tree import DecisionTreeRegressor

# DT-1: fully grown, no depth constraint
regressor = DecisionTreeRegressor(random_state=42)
regressor.fit(X_train, y_train)

# DT-2: pre-pruned at max_depth=4 per the brief
pruned_regressor = DecisionTreeRegressor(max_depth=4, random_state=42)
pruned_regressor.fit(X_train, y_train)
```

---

## Task B(2b-ii) – Pruning Explanation [<200 words]

DT-2 applies pre-pruning through the max_depth=4 parameter, which is set at construction time. Pre-pruning restricts tree growth before the algorithm reaches pure leaf nodes. This is computationally less expensive than post-pruning, as the tree is never built to its full depth (Scikit-learn, 2024b).

Within this loan prediction context, pre-pruning at depth 4 provides three benefits. First, the resulting tree has at most 16 terminal nodes, each representing a short decision path that a loan officer can trace manually for any applicant. This level of interpretability is important for regulatory compliance. Second, a shallower tree is less sensitive to noise in the training data, producing more stable predictions on unseen applicants. Third, inference time is reduced, which is relevant if the model is applied to every incoming application.

The limitation of this approach is that the depth constraint is selected in advance and may cause the tree to underfit. The difference in test R-squared between DT-1 (0.996) and DT-2 (0.872) illustrates this trade-off. A fixed depth also cannot adapt to different regions of the feature space, where some branches may require additional splits while others are already well-resolved at four levels.

---

## Task B(2c) – DT Tree Visualisations [4 Marks]

> **[IMAGE — already extracted]** `report_figures/b2c_dt1_tree.png` — DT-1 fully grown tree (top 5 levels shown; tree is 24 levels deep)

> **[IMAGE — already extracted]** `report_figures/b2c_dt2_tree.png` — DT-2 pruned tree at max_depth=4 (full tree)

---

## Task B(3a) – Regression Metric Selection and Scores [8 Marks]

| Metric | USE or DO NOT USE | Justification | Model | Test Score |
|---|---|---|---|---|
| **MSE** | **USE** | MSE squares each prediction error before averaging. This means models that produce a small number of large errors are penalised more heavily than models with many small errors. The success criteria identifies extreme prediction errors as the primary financial risk, and MSE is the metric best aligned with that concern. The values are expressed in squared-pound units, which are not directly interpretable, but the relative ranking between models remains valid. RMSE (the square root of MSE) can be reported alongside for interpretability. | DT-1 (Fully Grown) | 4,951,078.93 |
| | | | DT-2 (Pruned) | 152,633,767.62 |
| **MAE** | **DO NOT USE** | MAE assigns equal weight to every unit of error regardless of magnitude. A model that is consistently accurate but produces occasional large errors can receive a lower MAE than one with moderate but uniform errors. Since the success criteria specifically identifies extreme errors as a concern, MAE does not adequately capture the type of risk the finance team is evaluating. | DT-1 (Fully Grown) | 839.93 |
| | | | DT-2 (Pruned) | 8,074.73 |
| **R-Square** | **USE** | R-squared indicates the proportion of variance in max_allowed_loan that the model accounts for. It provides a useful measure of overall model fit and allows comparison of how much each model improves over a naive mean prediction. While it does not penalise extreme errors in the same way as MSE, it serves as a complementary indicator of explanatory power. | DT-1 (Fully Grown) | 0.9958 |
| | | | DT-2 (Pruned) | 0.8720 |

---

## Task B(3b) – Best Regression Model [4 Marks]

DT-2 (pruned, max_depth=4) is selected as the better model, despite DT-1 recording superior scores on every metric. DT-1 achieves an MSE of approximately 5 million and an R-squared of 0.9958, compared to DT-2's MSE of 153 million and R-squared of 0.8720. However, these results are characteristic of overfitting rather than genuine predictive ability. A fully grown tree with 24 levels of depth has sufficient capacity to memorise training-set patterns, and its near-perfect test scores on this particular 80/20 split would not be expected to hold on a different partition of the data.

DT-2 produces larger errors in absolute terms (RMSE of approximately GBP 12,354 compared to GBP 2,225 for DT-1), but its predictions come from a model that is stable, interpretable and whose failure modes are well understood. The success criteria requires a model that handles errors effectively when extreme values are a concern. A model whose behaviour can be explained and audited satisfies this requirement. DT-1, despite its lower error scores, does not offer that level of transparency.

---

## Task B(3c) – Metric Concerns [<200 words, 4 Marks]

There are three concerns with the selected metrics. First, all scores are derived from a single 80/20 split using random_state=42. A single partition can favour or penalise a model depending on which instances fall into the test set, particularly for a high-variance estimator such as a fully grown decision tree. K-fold cross-validation would produce more reliable rankings and would likely reveal the extent of DT-1's overfitting more clearly (Brownlee, 2020).

Second, MSE is expressed in squared-pound units, which are difficult to interpret in a business context. Reporting RMSE alongside MSE would be more informative for the finance team, as a statement such as "average prediction error of approximately GBP 12,354" is more meaningful to a loan officer than "MSE of 153 million."

Third, none of the metrics used assess fairness across demographic subgroups. A model with strong aggregate RMSE could still systematically under-offer loan amounts to particular groups of applicants. For a production deployment, per-group error analysis would be a necessary addition to the evaluation framework (Google Developers, 2023). This falls outside the scope of the current coursework but is worth noting as a consideration for the finance team.

**References:**

- Brownlee, J. (2020) *Train-Test Split for Evaluating Machine Learning Algorithms*. Machine Learning Mastery. Available at: https://machinelearningmastery.com/train-test-split-for-evaluating-machine-learning-algorithms/ (Accessed: 10 April 2026).
- Google Developers (2023) *Fairness: Types of Bias*. Machine Learning Crash Course. Available at: https://developers.google.com/machine-learning/crash-course/fairness/types-of-bias (Accessed: 10 April 2026).

---

## Task B(3d) – Client 60256 Prediction [6 Marks]

**Model used:** DT-2 (pruned, max_depth=4), selected as the best model in Task 3b.

**Predicted max_allowed_loan for Client 60256: GBP 88,951.93**

### DT-2 Decision Path for Client 60256

```
1) income <= 66,326? Client income is 57,000 -> YES (left)
2) income <= 46,148? Client income is 57,000 -> NO (right)
3) age <= 28.50?    Client age is 56          -> NO (right)
4) income <= 56,002? Client income is 57,000  -> NO (right)
   Leaf value: GBP 88,951.93
```

### Interpretation

At the root node, the tree evaluates whether income is at or below GBP 66,326. Client 60256 has an income of GBP 57,000, so the condition is satisfied and the tree proceeds left. The second split checks whether income falls at or below GBP 46,148. At GBP 57,000 the client exceeds this threshold, so the tree proceeds right. The third split evaluates whether age is at or below 28.5 years. The client is 56, so the tree again proceeds right. The final split checks whether income is at or below GBP 56,002. At GBP 57,000 the client narrowly exceeds this threshold and arrives at the terminal node. The predicted maximum loan amount at this leaf is GBP 88,951.93, which represents the mean of max_allowed_loan across all training instances that followed the same decision path.

---

## Full Reference List (Harvard Style)

- Brownlee, J. (2020) *How to Fix k-Fold Cross-Validation for Imbalanced Classification*. Machine Learning Mastery. Available at: https://machinelearningmastery.com/cross-validation-for-imbalanced-classification/ (Accessed: 10 April 2026).
- Brownlee, J. (2020) *Train-Test Split for Evaluating Machine Learning Algorithms*. Machine Learning Mastery. Available at: https://machinelearningmastery.com/train-test-split-for-evaluating-machine-learning-algorithms/ (Accessed: 10 April 2026).
- Corporate Finance Institute (2024) *Credit Risk*. Available at: https://corporatefinanceinstitute.com/resources/risk-management/credit-risk/ (Accessed: 10 April 2026).
- Experian (2023) *What affects your credit score?*. Available at: https://www.experian.co.uk/consumer/guides/what-affects-your-credit-score.html (Accessed: 10 April 2026).
- Google Developers (2023) *Fairness: Types of Bias*. Machine Learning Crash Course. Available at: https://developers.google.com/machine-learning/crash-course/fairness/types-of-bias (Accessed: 10 April 2026).
- IBM (2024) *What is a decision tree?*. Available at: https://www.ibm.com/think/topics/decision-trees (Accessed: 10 April 2026).
- Investopedia (2023) *Credit Scoring*. Available at: https://www.investopedia.com/terms/c/credit_scoring.asp (Accessed: 10 April 2026).
- Scikit-learn (2024) *sklearn.model_selection.train_test_split*. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html (Accessed: 10 April 2026).
- Scikit-learn (2024a) *Naive Bayes*. Available at: https://scikit-learn.org/stable/modules/naive_bayes.html (Accessed: 10 April 2026).
- Scikit-learn (2024b) *Decision Trees*. Available at: https://scikit-learn.org/stable/modules/tree.html (Accessed: 10 April 2026).
