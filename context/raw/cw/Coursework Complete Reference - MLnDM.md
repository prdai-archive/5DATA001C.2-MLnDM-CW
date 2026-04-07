## Module Description

Students are expected to critically engage in effectively applying and evaluating data mining and machine learning techniques for two specific problem domains -- Classification and Regression -- and reflect on the knowledge of how different data mining and machine learning algorithms perform for each problem. Students are expected to methodologically analyse the output of the data mining tasks and machine learning algorithms by drawing technically appropriate and sound decisions and conclusions resulting from the application of data mining and machine learning algorithms to the given problem.

### Learning Outcomes Covered

- **LO1** - Suitably prepare a realistic data set for data mining / machine learning and discuss issues affecting the scalability and usefulness of learning models from that set.
- **LO3** - Evaluate, validate and optimise learned models
- **LO4** - Effectively communicate models and output analysis in a variety of forms to specialist and non-specialist audiences.

---

## Coursework Assessment Timeline

```mermaid
gantt
    title Coursework Timeline
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section Code Reuse
    Session 1 - Data Prep           :crs1, 2025-02-03, 5d
    Session 2 - Classification      :crs2, 2025-02-17, 5d
    Session 3 - Ensemble & Regression :crs3, 2025-03-17, 5d

    section Peer Review
    Meeting 1 - Data Prep           :pr1, 2025-02-10, 5d
    Meeting 2 - Classification      :pr2, 2025-03-10, 5d
    Meeting 3 - Ensemble & Regression :pr3, 2025-03-24, 5d

    section Submissions
    Interim Notebook 1              :milestone, nb1, 2025-02-10, 0d
    Interim Notebook 2              :milestone, nb2, 2025-03-10, 0d
    Interim Notebook 3              :milestone, nb3, 2025-03-24, 0d
    FINAL SUBMISSION (All)          :crit, final, 2025-04-09, 1d
```

---

## Expected Deliverables

Submit on Blackboard:

1. **Analysis Report Template** (Word format) -- `[79 Marks]`
2. **Final Python Notebook 1** (.ipynb) -- Data Understanding and Preprocessing -- `[7 Marks]`
3. **Final Python Notebook 2** (.ipynb) -- Classification Modelling & Hyperparameters Tuning -- `[7 Marks]`
4. **Final Python Notebook 3** (.ipynb) -- Regression DT and Ensemble Learners -- `[7 Marks]`

---

## The Real-World Problem

### A) The Domain

The loan approval dataset is a collection of financial records and associated information used to determine individuals' eligibility to obtain loans from a lending institution. It includes various factors such as income, employment status, loan term, and loan amount. This dataset is commonly used in machine learning and data analysis to develop models and algorithms that predict the likelihood of loan approval based on the given features. To maximise the bank's returns, the bank can also estimate the maximum allowed loan amount for those who are approved for a loan; this practice is to maximise lending and minimise risks. There are ethical concerns about such practices, of course, around several factors like affordability.

### B) The Domain Problem

You are working for a company alongside bankers and financial risk analysts who want to automate the consumers' loan eligibility (approval) process based on customer details provided while filling out the online application form. These details are Gender, Marital Status, Education, Number of Dependents, Income, Loan Amount, Credit History and others. To automate this process, they have been given a problem to identify the customer segments, those who are eligible for a loan amount, so that they can specifically target these customers with maximum allowed lending values to maximise interest returns.

### C) Your Role as a Data Scientist

You are hired as a data scientist to work alongside a team of financial risk analysts to:

1. Build predictive machine-learning models for loan approval status.
2. Build predictive machine-learning models to estimate the maximum loan amount lending value.

The company relies on your work to answer the following **two research questions**:

> **(a)** Does your machine learning modelling have the potential to automate the loan approval decisions for the company?

> **(b)** For loan-approved clients, can your machine learning models offer a reliable estimate of the maximum lending value on an approved loan?

---

## Dataset: Data Dictionary

The dataset was obtained from multiple lenders for November 2024; some of the values may have been manually or electronically recorded.

|Attribute|Description|
|---|---|
|ID|Unique identification for each consumer client|
|Sex|The applicant's sex Male (M) or Female (F)|
|Age|A client's age in years|
|Education Qualifications|Highest level of formal certifications a client has completed|
|Income|A client's total annual gross earnings|
|Home Ownership|The status of the client's residential property|
|Employment Length|A client's years of employment|
|Loan Intent|The purpose of borrowing|
|Loan Amount|The value of requested borrowing by the client in GBP|
|Loan Interest Rate|The percentage cost of borrowing money|
|Loan-to-Income Ratio (LTI)|LTI ratio is a loan lending metric that divides the loan amount by the borrower's gross annual earnings|
|Payment Default on File|A default is recorded on your credit report indicating missed payments|
|Credit History Length|The average age of all your debit and credit accounts|
|Loan Approval Status|Indicator of the client's application acceptance or rejection for the requested loan|
|Maximum Loan Amount|The largest sum of money a lender is willing to provide to an approved borrower in GBP|
|Credit Application Acceptance|A lender has agreed to offer you a loan (Yes: 0 and No: 1)|

> [!note] GDPR To comply with GDPR regulations, the data was anonymised, and the clients can no longer be contacted for information.

---

## Data Mining Framework: CRISP-DM

Your data mining tasks are aligned with the CRISP-DM methodology phases but **without the deployment phase**.

```mermaid
flowchart LR
    A[Business Understanding] --> B[Data Understanding]
    B --> C[Data Preparation]
    C --> D[Modelling]
    D --> E[Evaluation]
    E -->|Iterate| A
```

> [!important] You must answer each task chronologically and use the question numbers as headers. You are a logician, a mathematician, a technician, and an analyst -- **be concise and straight to the point**. Focus on the answers needed for each task and provide just enough words for the answer only. You **MUST NOT paste any Python code** in the report **unless specifically asked to**.

---

## Coursework Structure Overview

```mermaid
flowchart TD
    DS[Dataset x1\nBank Clients Loan Applications] --> SUB1[Data Subset 1\nLoan Approval Status\nClassification]
    DS --> SUB2[Data Subset 2\nMaximum Loan Amount\nRegression]

    SUB1 --> CSA[Case Study A\nPredicting Clients Approval Status\n43 Marks]
    SUB2 --> CSB[Case Study B\nPredicting Maximum Loan Amount\n36 Marks]

    CSA --> NB1[Notebook 1\nData Understanding & Prep]
    CSA --> NB2[Notebook 2\nClassification & Hyperparameter Tuning]
    CSA --> NB3a[Notebook 3\nEnsemble Learning]

    CSB --> NB1
    CSB --> NB3b[Notebook 3\nRegression DT & Interpretability]
```

---

## PART 1: Code Reuse Sessions

Three 45-minute in-class sessions during timetabled seminars. Individual, open-web. **Generative AI assistants prohibited.** Communication with others except tutors prohibited.

### Code Reuse Session 1 (Week 3) -- Data Understanding & Preparation

**Date:** Week Starting 02 Feb 2025

You are presented with Python code blocks, libraries, modules, functions, and methods to help you clean and prepare TWO datasets:

- One for **classification** modelling of Loan Approval status
- One for **regression** modelling of Maximum Loan Amount

Your job is to link (match) each data understanding and preparation prompt to the correct Python code block that performs the task.

Full automated feedback provided by end of day Wednesday 4th February 2025.

### Code Reuse Session 2 (Week 5) -- Classification Modelling & Hyperparameter Tuning

**Date:** Week Starting 16 Feb 2025

Build Logistic Regression, Naive Bayes and K-Nearest Neighbour models for Loan Approval status prediction and optimise their hyperparameters.

Full automated feedback provided by end of day Wednesday 19th February 2025.

### Code Reuse Session 3 (Week 9) -- Ensemble Learning & Regression DT

**Date:** Week Starting 16 March 2025

Build a probability-based voting ensemble classifier for Loan Approval status prediction by combining ONLY TWO out of the three base learners (LR, NB, KNN). Also build decision tree regression models to predict Maximum Loan Amount.

Full automated feedback provided by end of day Wednesday 19th March 2025.

---

## PART 2: Code Peer Review Meetings

Three 45-minute peer review meetings during timetabled seminars.

### Peer Review Meeting 1 (Week 4) -- Data Preparation

**Date:** Week Starting 9 Feb 2025

**Before arriving:** You should have done your best to clean and prepare your coursework dataset in Python Notebook 1. Create two datasets: one for Loan Approval status classification, one for regression modelling of Maximum Loan Amount.

**In the meeting:** Demo your code to your group. Get them to test your interim Notebook 1 and gather feedback.

**Blackboard Form Contents:**

- Team Members Names
- Meeting Date/Start Time/Finish Time/Venue
- Attendees and Absentees
- List of Tests/Checks performed (Minimum 3 Tests per notebook)
- Results of tests (Pass/Fail) with evidence
- Summary points of improvement and feedback

### Peer Review Meeting 2 (Week 8) -- Classification & Hyperparameter Tuning

**Date:** Week Starting 9 March 2025

**Before arriving:** Build, evaluate and optimise hyperparameters for THREE classifiers (NB, LR, KNN) to predict Loan Approval status in interim Notebook 2.

### Peer Review Meeting 3 (Week 10) -- Ensemble & Regression

**Date:** Week Starting 23 March 2025

**Before arriving:** Combine TWO out of THREE base learners into a voting ensemble learner. Create and evaluate a fully grown and a pruned regression decision tree to predict Maximum Loan Amount in interim Notebook 3.

---

## Final Python Notebook Specifications

These apply to **all three** final notebooks:

1. Must contain both the Python code **and results**.
2. The relevant results in the Final Analysis Report **must match** the results in the notebooks.
3. Each line of code must have a **comment above it** explaining what the code line does.
4. Each Code Cell must have a **Text Cell above it** mentioning the exact code block leveraged and reused from the Code Reuse Sessions and/or Seminar Sessions -- note the session name correctly.
5. External code is very unlikely to be needed. If used, must be approved by Tutor in peer review session, with tutor's approval noted in text cell plus full Harvard reference.
6. Must have your **name as author**, the **name of the peer reviewer**, and the **date of the review**.

### Notebook-Specific Content

|Notebook|Content|
|---|---|
|**Notebook 1**|Data Understanding, Cleaning and Preparation|
|**Notebook 2**|Loan Approval Status Classifiers, performances, Hyperparameter optimisation|
|**Notebook 3**|Ensemble classifier with base learners + Maximum Loan Amount Regression DTs with graphical representation and performances|

---

## PART 3: Analysis Report Tasks

> [!warning] Report Constraints
> 
> - Maximum **20 pages** including references, figures, and tables
> - Stick to word counts per question
> - Minimum font: **Arial size 10 single-spaced**
> - Minimum **1-inch page margins**
> - Exceeding 20 pages / word limits / wrong font = **automatic 20% penalty**

---

# Case Study (A): Predicting Clients Loan Status

> **Research Question:** Does machine learning have the potential to assist banker and finance analysts in predicting which client can be approved a loan? **Total: 43 Marks**

---

## A - Task 1: Domain Understanding -- Classification `[3 Marks]`

Indicate for each variable whether to **RETAIN** or **DROP** for classification modelling of loan approval status. Justify logically and/or by research (Harvard in-text citation).

|Variable Name|RETAIN or DROP|Brief justification with in-text citation|
|---|---|---|
|ID|||
|Sex|||
|Age|||
|Education Qualifications|||
|Income|||
|Home Ownership|||
|Employment Length|||
|Loan Intent|||
|Loan Amount|||
|Loan Interest Rate|||
|Loan-to-Income Ratio (LTI)|||
|Payment Default on File|||
|Credit History Length|||
|Loan Approval Status|||
|Maximum Loan Amount|||
|Credit Application Acceptance|||

---

## A - Task 2: Exploring and Understanding Your Dataset `[2 Marks]`

With the aid of Notebook 1, for your RETAINED input variables and your class "Target" variable, produce:

1. **Basic descriptive stats** -- paste screenshot of code OUTPUT ONLY
2. **Variable scale type** -- paste screenshot of code OUTPUT ONLY
3. **Plot the distribution of your target variable** -- paste screenshot of code OUTPUT ONLY

---

## A - Task 3: Data Preparation -- Cleaning and Transforming `[8 Marks]`

### Task 3a `[4 Marks]`

Report issues found in retained dataset variables. Suggest fix methods with justification.

|#|Variable Name|Issue Found|Proposed Fix|Justification for Fix|
|---|---|---|---|---|
|1|||||
|2|||||
|3|||||
|...|...|...|...|...|

### Task 3b `[4 Marks]`

Implement fixes from Task 3a. Show evidence **before and after** with screenshots of code **OUTPUTS ONLY** (no code). Annotate the issue and fix in each screenshot.

|Output screenshot BEFORE fix|Output screenshot AFTER fix|
|---|---|

---

## A - Task 4: Classification Modelling of Loan Approval Status `[6 Marks]`

### Task 4a `[3 Marks]`

For each algorithm, note: type (parametric vs non-parametric), learnable parameters, strategic hyperparameters to tune.

|Algorithm|Algorithm Type|Learnable Parameters|Some Strategic Hyperparameters|
|---|---|---|---|
|Naive Bayes (NB)||||
|Logistic Regression (LR)||||
|K-Nearest Neighbour (KNN)||||

### Task 4b `[3 Marks]`

Use training-test split with retained input features and target output to build classification models.

**4b-i.** Screenshot the list of all feature names used and the data shape function output. (Code OUTPUT only, no code.)

**4b-ii.** In less than **150 words**, research and justify your choice of the training-test split ratio with in-text citation.

**4b-iii.** Provide evidence (code block line and code output) that ensures:

1. All models tested on the **same test instances** (clients)
2. The labels ratio of "Accept" to "Reject" is the **same in training and test subsets**

State which `train_test_split` parameters achieve both conditions. In less than **150 words**, research and justify implementing both conditions with in-text citations.

---

## A - Task 5: Evaluating Loan Approval Status Classification Models `[24 Marks]`

### Success Criteria (from finance team)

> _"When evaluating your model's performance, which addresses your first research question (a). The model is expected to misclassify clients' applications. Thus, the model should aim to predict as many "Reject" status for clients as many as possible to decrease the risk of future defaulted loan payments. However, the model should demonstrate that its high "Reject" prediction rate is mainly due to a larger number of correctly detected (predicted) rejected loan applications."_

### Task 5a `[3 Marks]`

For each model (LR, NB, KNN), paste from Notebook 2:

1. **Test confusion matrix** -- title each with algorithm name
2. **Classification report** -- title each with algorithm name
3. **AUC-ROC curve graph** -- title each with algorithm name

### Task 5b `[7 Marks]`

State USE or DO NOT USE for each metric to interpret the success criteria. Justify. Document TEST SCORES.

|Metric|USE / DO NOT USE|Justification (relation to success criteria)|Model|Test Score|
|---|---|---|---|---|
|**Accuracy**|||NB||
||||LR||
||||KNN (k=?)||
|**Recall**|||NB||
||||LR||
||||KNN (k=?)||
|**Precision**|||NB||
||||LR||
||||KNN (k=?)||
|**F1-Score**|||NB||
||||LR||
||||KNN (k=?)||
|**AUC-ROC**|||NB||
||||LR||
||||KNN (k=?)||

### Task 5c `[2 Marks]`

Suggest a **single best model** based on 'USED' metrics from Task 5b. In less than **100 words**, describe how well it satisfies the finance team's needs.

### Task 5d -- Hyperparameter Tuning with GridSearchCV `[5 Marks]`

**5d-i.** Paste the line of code showing the parameters grid and GridSearchCV application. Document the estimated best hyperparameters.

**5d-ii.** Paste the test confusion matrix **before and after** tuning. Document new scores of the 'USED' metrics before and after tuning. Comment on whether tuning improved positive predictive ability in line with success criteria.

### Task 5e -- Criticism and Ethics `[2 Marks]`

1. Criticise your best-performing model
2. State any limitations identified
3. State any ethical issues the model may raise if used for predicting Loan Approval status

### Task 5f -- Ensemble Learner `[5 Marks]`

Combine only **TWO out of THREE** base learners (NB, LR, KNN) into a **probability-based voting ensemble classifier** using Notebook 3.

**5f-i.** Paste the Python code block used to import, declare base learners, and fit ensemble learner.

**5f-ii.** Paste for **each of the TWO base learners**:

1. Test confusion matrices (2x)
2. AUC-ROC curves (2x)
3. Classification reports (2x)

Paste for **the Ensemble Learner**: 4. Test confusion matrix (1x) 5. Classification report (1x) 6. AUC-ROC curve (1x, optional)

7. Use the screenshots to **justify your choice** of the TWO base learners.

**5f-iii.** Comment on:

1. Any improvement in classification performance from ensemble vs individual base learners
2. Decide whether to recommend the ensemble or one of the base learners
3. Justify your recommendation

---

# Case Study (B): Predicting Maximum Loan Amount

> **Research Question:** Does machine learning have the potential to assist bankers in predicting the Maximum Loan Amount offered to clients who were approved a loan each? **Total: 36 Marks**

---

## B - Task 1: Domain Understanding & Designing Regression Experiments `[2 Marks]`

With the aid of Notebook 1 code outputs, paste:

1. The Python code output showing the **dimensions** of your RETAINED data subset
2. The **list of features' names** of your RETAINED data subset for this regression case study

---

## B - Task 2: Modelling -- Build Predictive Regression Models `[12 Marks]`

### Task 2a `[2 Marks]`

In less than **150 words**, explain some added benefits of using a Decision Tree (DT) regressor to this financial prediction problem. Include in-text citations.

### Task 2b `[6 Marks]`

Build TWO DT regression models using training-test split (Notebook 3):

- **DT-1:** Fully grown Decision Tree Regressor
- **DT-2:** Pruned Decision Tree Regressor to **FOUR levels only**

**2b-i.** Insert the Python code blocks used to import, declare, and fit each DT regressor (DT-1 and DT-2).

**2b-ii.** In less than **200 words**, explain:

1. The type of pruning used for DT-2
2. Benefits and disadvantages of the pruning method in the context of bank clients' regression modelling

### Task 2c `[4 Marks]`

Paste high-resolution graphical representations of DT-1 and DT-2 from Notebook 3.

---

## B - Task 3: Evaluating DT Regression Models `[22 Marks]`

### Success Criteria (from finance team)

> _"When evaluating both models' performances, which addresses your research question (b), the model is expected to make some errors in estimating the Maximum Loan Amount. However, since the Maximum Loan Amount offers are made to try to maximise returns and reduce risk of loan defaults, it is important that the selected model deals effectively with errors in Maximum Loan Amount predictions when extreme values are a real concern."_

### Task 3a `[8 Marks]`

State USE or DO NOT USE for each metric to satisfy the success criteria. Justify. Document TEST SCORES.

|Metric|USE / DO NOT USE|Justification (relation to success criteria)|Model|Test Score|
|---|---|---|---|---|
|**MSE**|||DT-1 (Fully Grown)||
||||DT-2 (Pruned)||
|**MAE**|||DT-1 (Fully Grown)||
||||DT-2 (Pruned)||
|**R-Square**|||DT-1 (Fully Grown)||
||||DT-2 (Pruned)||

### Task 3b `[4 Marks]`

1. Suggest a **single best regression model** (DT-1 or DT-2) based on 'USED' metrics
2. Explain how it fulfils the success criteria

### Task 3c `[4 Marks]`

Describe to your finance team any **concerns** about your selected performance metrics used to select your best DT model. Maximum **200 words** with in-text citation.

### Task 3d -- Client Prediction `[6 Marks]`

Client 60256 was Approved a Loan. Use your best DT model from Task 3b to predict the Maximum Loan Amount. State which DT (DT-1 or DT-2) you used. Interpret how the estimated offer was reached.

**Client 60256 Attributes:**

|Variable|Value|
|---|---|
|ID|60256|
|Sex|Female|
|Age|56 Years old|
|Education Qualifications|Unknown|
|Income|57,000|
|Home Ownership|Rent|
|Employment Length|15|
|Loan Intent|Medical|
|Loan Amount|25700|
|Loan Interest Rate|23%|
|Loan-to-Income Ratio (LTI)|10%|
|Payment Default on File|No|
|Credit History Length|35|
|Loan Approval Status|Approved|
|Maximum Loan Amount|**?**|
|Credit Application Acceptance|0|

---

## Critical Notes and Penalties

### Analysis Report Penalties

1. Answers/results that **do not match** submitted Python Notebooks = **zero grade** for the relevant task.
2. Maximum **20 pages**. Exceeding page/word limits or wrong font = **automatic 20% penalty**.
3. Use question numbers as headers; answer in correct chronological order; attempt all tasks.
4. Do not share analysis/answers/results with other students -- investigated for **collusion**, awarded **zero mark**.
5. Some submissions may be invited for a **video-recorded 20-minute viva**.

### Python Notebook Penalties

1. Submitting in any format other than **.ipynb** and/or absence of results = **0% grade** for that notebook and associated report section.
2. Do not share/transfer notebooks to classmates. Do not share with peer reviewer -- only **demo** your code.
3. Face-to-face feedback available from tutor during seminar, by appointment, or from module leader via open door policy.

### Late Submission

- Within 24 hours / 1 working day late: **10 marks deducted** (capped at 40% if mark is 40-49%)
- More than 24 hours / 1 working day late: **zero mark** unless valid Mitigating Circumstances claim accepted

---

## Marks Breakdown Summary

```mermaid
pie title Total Marks Distribution
    "Case Study A - Report" : 43
    "Case Study B - Report" : 36
    "Notebook 1" : 7
    "Notebook 2" : 7
    "Notebook 3" : 7
```

| Component                          | Marks   |
| ---------------------------------- | ------- |
| **Case Study A (Classification)**  | **43**  |
| A-Task 1: Domain Understanding     | 3       |
| A-Task 2: Exploring Dataset        | 2       |
| A-Task 3: Data Preparation         | 8       |
| A-Task 4: Classification Modelling | 6       |
| A-Task 5: Evaluation               | 24      |
| **Case Study B (Regression)**      | **36**  |
| B-Task 1: Domain Understanding     | 2       |
| B-Task 2: Regression Modelling     | 12      |
| B-Task 3: Evaluation               | 22      |
| **Final Python Notebooks**         | **21**  |
| Notebook 1                         | 7       |
| Notebook 2                         | 7       |
| Notebook 3                         | 7       |
| **TOTAL**                          | **100** |