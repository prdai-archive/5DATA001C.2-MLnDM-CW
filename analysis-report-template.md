**Analysis Report Template**

<table>
<colgroup>
<col style="width: 18%" />
<col style="width: 40%" />
<col style="width: 14%" />
<col style="width: 25%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Student Full Name</strong></th>
<th></th>
<th><strong>Student ID No.</strong></th>
<th></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td colspan="4"></td>
</tr>
<tr class="even">
<td colspan="4"><strong>Case Study Title</strong></td>
</tr>
<tr class="odd">
<td colspan="4"><p><strong>Case Study (A): Predicting Clients Loan Status. [Total 43 Marks]</strong></p>
<p><strong>Research Question: Does machine learning have the potential to assist banker and finance analysts in predicting which client can be approved a loan?</strong></p></td>
</tr>
</tbody>
</table>

**Task (1) – Domain Understanding: Classification**

<table>
<colgroup>
<col style="width: 26%" />
<col style="width: 14%" />
<col style="width: 58%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="3">The financial risk analysts decided that classification modelling is required. Indicate in the table below for each of the listed<br />
variables in your data which ones you should RETAIN and can be included in the classification modelling of loan approval status, and the variables you should DROP (REMOVE). Justify your decision logically and/or by research (for any research, include in-text citation using<br />
the Harvard style) <strong>[3 Marks]</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Variable Name</strong></td>
<td><strong>RETAIN or DROP</strong></td>
<td><strong>Brief justification for retention or dropping with in-text citation.</strong></td>
</tr>
<tr class="even">
<td>ID</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Sex</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Age</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Education Qualifications</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Income</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Home Ownership</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Employment Length</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Loan Intent</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Loan Amount</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Loan Interest Rate</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Loan-to-Income Ratio (LTI)</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Payment Default on File</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Credit History Length</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Loan Approval Status</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>Maximum Loan Amount</td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>Credit Application Acceptance</td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td colspan="3">References</td>
</tr>
<tr class="odd">
<td colspan="3"></td>
</tr>
</tbody>
</table>

**Task (2) – Exploring and Understanding Your Dataset**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>With the aid of your <u>Final Python Notebook 1</u>, for your <u>RETAINED input variables</u> <u>and your class “Target” variable</u>, produce 1)<strong>basic descriptive stat</strong>s and 2)<strong>variable scale type, then</strong> 3)p<strong>lot the distribution of your target variable</strong>. (Paste the <u>three screenshots of code OUTPUTS ONLY</u> for evidence of these elements).</p>
<p><strong>[2 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**Task (3) – Data Preparation: Cleaning and Transforming your data**

<table>
<colgroup>
<col style="width: 4%" />
<col style="width: 12%" />
<col style="width: 17%" />
<col style="width: 19%" />
<col style="width: 45%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="5"><p>a) With the aid of your <u>Final Python Notebook 1</u>, when you first explored your <u>retained variables</u> in the loan dataset, you may have found some issues. <strong>1) Report any issues you found in your retained dataset variables</strong>. Based on the issues you found in your data, <strong>2)suggest a suitable possible method to fix each of these issues</strong> and <strong>3)provide your justification for using your suggested fix method</strong>. Use the table below to organise your findings and analysis, and <u>add more rows if needed</u></p>
<p><strong>[4 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
<td>Variable Name</td>
<td>Issue found</td>
<td>Proposed fix</td>
<td>Justification for used fix method</td>
</tr>
<tr class="even">
<td>1</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>2</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>3</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>4</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>5</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>6</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>7</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>8</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>9</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>10</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>11</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>⋮</td>
<td>⋮</td>
<td>⋮</td>
<td>⋮</td>
<td>⋮</td>
</tr>
</tbody>
</table>

**Task (3) – Data Preparation: Cleaning and Transforming your data**

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="2"><p>b) With the aid of Python packages and your <u>Final Python Notebook 1</u>, <u>implement your suggested fixes of issues in the previous Task 3-a in your final Python Notebook1.</u></p>
<p><strong>1) Show evidence (before and after) of implementing your suggested fix to the problems you identified for your dataset in Task 3-a</strong>.</p>
<p>To show your evidence, <u>paste screenshots of your relevant code OUTPUTS ONLY</u> (Do not paste the code).</p>
<p><strong>2) Indicate and annotate the issue and the fix in each of your provided evidence screenshots</strong>.</p>
<p><strong>[4 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Output screenshot of the issue before the fix</strong></td>
<td><strong>Output screenshot after fixing the issue</strong></td>
</tr>
</tbody>
</table>

| **Output screenshot of the issue before the fix** | **Output screenshot after fixing the issue** |
|---------------------------------------------------|----------------------------------------------|

**Task (4) – Classification Modelling of Clients Loan Approval Status**

<table>
<colgroup>
<col style="width: 24%" />
<col style="width: 18%" />
<col style="width: 27%" />
<col style="width: 29%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="4"><p>a) In your <u>Final Python Notebook 2</u>, you built THREE different models to predict loan approval status: Logistic Regression (LR), K Nearest Neighbour (KNN) and Naïve Bayes (NB). These algorithms are a mix of parametric and non-parametric algorithms.</p>
<p><strong>1) Note down the type of each algorithm (parametric vs non-parametric)</strong>,</p>
<p><strong>2) name any learnable parameters</strong>, and</p>
<p><strong>3) list any strategic hyperparameters for each algorithm</strong> which you want to consider tuning. Organise your answer in the table below:</p>
<p><strong>[3 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Algorithm Name</strong></td>
<td><strong>Algorithm Type</strong></td>
<td><strong>Learnable Parameters</strong></td>
<td><strong>Some Strategic Hyperparameters</strong></td>
</tr>
<tr class="even">
<td><strong>Naïve Bayes (NB)</strong></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td><strong>Logistic Regression (LR)</strong></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td><strong>K-Nearest Neighbour (KNN)</strong></td>
<td></td>
<td></td>
<td></td>
</tr>
</tbody>
</table>

**Task (4) – Classification Modelling of Clients Loan Approval Status**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>b) With the aid of your <u>Final Python Notebook 2</u><strong>,</strong> use the training–test split approach with <u>your retained applicable input features only</u> and <u>the target output feature</u> to build your predictive classification models.</p>
<p><strong>[3 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><p>i. Screenshot</p>
<p><strong>1) the list of all feature names used for building your classification models</strong> and the corresponding</p>
<p><strong>2) data shape</strong> <strong>function output</strong>. (<u>Paste screenshots of the relevant code output only</u>; do not paste the Python code).</p></td>
</tr>
</tbody>
</table>

| ii\. In <u>less than 150 words</u>, **research and justify** **(defend) your choice of the training-test split ratio** and <u>provide an in-text citation.</u> |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
|                                                                                                                                                                |
| References                                                                                                                                                     |
|                                                                                                                                                                |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>iii. Provide as evidence <strong>the code block line</strong> and <strong>code output from</strong> your <u>Final Python Notebook 2</u> that ensures two conditions:</p>
<p><strong>1) all your models were tested on the same test instances (clients) in your dataset</strong>;</p>
<p><strong>2) the labels ratio of approval Status “Accept” to “Reject” is the same in the training and test subsets.</strong></p>
<p><strong>3) State the training-test split function parameters in your code line that are responsible for meeting both conditions.</strong></p>
<p><strong>4)</strong> <u>In less than 150 words</u><strong>, research and justify (defend) your decision to implement both conditions</strong> in your <u>Python Notebook 2 notebook</u> with <u>in-text citations where possible</u>.</p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
<tr class="even">
<td><strong>References with in-text citation</strong></td>
</tr>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>Your finance team provided the following <u>success criteria</u> to guide you when evaluating and selecting your best model: <em><strong>“When evaluating your model's performance, which addresses your first research question (a). The model is expected to misclassify clients’ applications. Thus, the model should aim to predict as many “Reject” status for clients as many as possible to decrease the risk of future defaulted loan payments. However, the model should demonstrate that its high “Reject” prediction rate is mainly due to a larger number of correctly detected (predicted) rejected loan applications.”</strong></em></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><p>a) With the aid of <u>Final Python Notebook 2</u>, <u>for each of your models (Logistic Regression LR, Naive Bayes NB and K-Nearest Neighbours KNN)</u></p>
<p><strong>1) paste the test confusion matrix</strong>,</p>
<p><strong>2) the classification report and</strong></p>
<p><strong>3) the AUC-ROC curve graphs</strong></p>
<p>as <u>screenshots from the output</u> of your Python code.</p>
<p><strong>[3 Marks]</strong></p></td>
</tr>
</tbody>
</table>

**1) Screenshot of the test confusion matrix for (NB, LR, and KNN);** make sure you title each matrix with its algorithm name

**2) Screenshot of the classification report for (NB, LR, and KNN);** make sure you title each classification report with its algorithm name

**3) Screenshot of the AUC-ROC Curve for (NB, LR, and KNN);** make sure you title each graph with its algorithm name

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 10%" />
<col style="width: 13%" />
<col style="width: 54%" />
<col style="width: 10%" />
<col style="width: 10%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="5"><p>b) Five different classification evaluation metrics are calculated in your <u>Final Python Notebook 2</u>.</p>
<p><strong>1) State which evaluation metric/metrics to “USE or “DO NOT USE”</strong> to <u>closely interpret the above success criteria</u>.</p>
<p><strong>2) For justification, explain how closely your choice of “USE” or “DO NOT USE” for a metric interprets the given success criteria.</strong></p>
<p>With the aid of your <u>Final Python Notebook 2</u>,</p>
<p><strong>3) document all the TEST SCORES for each built model</strong> in the table below.</p>
<p><strong>[7 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Metric</strong></td>
<td><strong>1) USE or DO NOT USE</strong></td>
<td><strong>2) Justification for choosing “USING” or “NOT USING” this metric in relation to the success criteria</strong></td>
<td><strong>Model</strong></td>
<td><strong>3) Metric Test Score</strong></td>
</tr>
<tr class="even">
<td rowspan="3"><strong>Accuracy</strong></td>
<td rowspan="3"></td>
<td rowspan="3"></td>
<td>NB</td>
<td></td>
</tr>
<tr class="odd">
<td>LR</td>
<td></td>
</tr>
<tr class="even">
<td>KNN (k=?)</td>
<td></td>
</tr>
<tr class="odd">
<td rowspan="3"><strong>Recall</strong></td>
<td rowspan="3"></td>
<td rowspan="3"></td>
<td>NB</td>
<td></td>
</tr>
<tr class="even">
<td>LR</td>
<td></td>
</tr>
<tr class="odd">
<td>KNN (k=?)</td>
<td></td>
</tr>
<tr class="even">
<td rowspan="3"><strong>Precision</strong></td>
<td rowspan="3"></td>
<td rowspan="3"></td>
<td>NB</td>
<td></td>
</tr>
<tr class="odd">
<td>LR</td>
<td></td>
</tr>
<tr class="even">
<td>KNN (k=?)</td>
<td></td>
</tr>
<tr class="odd">
<td rowspan="3"><strong>F1-score</strong></td>
<td rowspan="3"></td>
<td rowspan="3"></td>
<td>NB</td>
<td></td>
</tr>
<tr class="even">
<td>LR</td>
<td></td>
</tr>
<tr class="odd">
<td>KNN (k=?)</td>
<td></td>
</tr>
<tr class="even">
<td rowspan="3"><strong>AUC-Roc</strong></td>
<td rowspan="3"></td>
<td rowspan="3"></td>
<td>NB</td>
<td></td>
</tr>
<tr class="odd">
<td>LR</td>
<td></td>
</tr>
<tr class="even">
<td>KNN (k=?)</td>
<td></td>
</tr>
</tbody>
</table>

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>c) <strong>Suggest a single best approval status classification model</strong> <u>based on the ‘USED’ performance metrics scores you identified in Task (5-b)</u>. <u>In less than 100 words</u>, briefly <strong>describe how well your best model satisfies the needs of your finance team.</strong></p>
<p><strong>[2 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>d) To enhance your selected best model/s performance (from Task 5-c), tune some of its possible hyperparameters, which you indicated in Task (4-a) for that specific algorithm. With the aid of <u>Final Python Notebook 2</u>, <strong>Re-train and test the best algorithm again with GridSearchCV</strong></p>
<p><strong>[5 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><p>i. With the aid of your <u>Final Python Notebook 2</u><strong>,</strong></p>
<p><strong>1) Paste into this report the line of code which shows evidence of specifying a parameters grid and applying the GridSearchCV function to rebuild your selected best model.</strong></p>
<p><strong>2) Then, document the estimated best hyperparameters for the optimised model.</strong></p></td>
</tr>
<tr class="even">
<td></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>ii. With the aid of your <u>Final Python Notebook 2</u><strong>,</strong></p>
<p><strong>1) paste into this report the test confusion matrix for your best model <u>before and after</u> hyperparameter tuning.</strong></p>
<p><strong>2) Also, document the new score/s <u>of the “USED” performance metric/s</u> of your choice to interpret the success criteria indicated in Task (5.b) before and after tuning.</strong></p>
<p><strong>3) Comment on whether the tuning of hyperparameters of your best model improved its positive predictive ability in line with the success criteria.</strong></p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>e) Based on your <u>selected best model</u>, <strong>1) criticise your best-performing model</strong>, and <strong>2) state any limitations you may have identified</strong> and <strong>3) any ethical issues your model may raise</strong> if used for predicting <strong>Loan Approval</strong> status.</p>
<p><strong>[2 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (5) – Evaluating your Loan Approval Status Classification Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>f) With the aid of your <u>Final Python Notebooks 3</u><strong>,</strong> <u>combine only TWO out of the THREE base learners</u> (NB, LR, KNN) that you already built into <u>a probability-based voting ensemble</u> classifier.</p>
<p><strong>[5 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>i. From your <u>Final Python Notebooks 3</u><strong>,</strong> paste the <u>Python code block that you used to</u> <strong>1) import</strong>, <strong>2) declare your base learners</strong>, and <strong>3) fit your ensemble learner</strong>.</td>
</tr>
<tr class="even">
<td></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>ii. In this analysis report,</p>
<p><strong>1) paste the test confusion matrices</strong>, <strong>2) AUC-ROC Curves</strong> and <strong>3) the classification reports</strong> for <u>each of the TWO base learners you chose to combine</u>,</p>
<p>as well as <strong>4) the test confusion matrix, 5) classification report</strong> <strong>for the voting Ensemble Learner</strong> and <strong>6) the AUC-ROC curve for the ensemble learner.</strong></p>
<p><strong>7) Use these screenshots to justify (defend) your choice of the TWO base learners</strong> which you used as base learners for your Ensemble learner.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**1) Paste the test confusion matrices for each base learner (2 x matrices )**

**2) Paste the AUC-ROC for each Base learner (2 x AUC-ROC graphs)**

**3) Paste the Classification report for each base learner (2 x classification reports)**

**4) Paste the test confusion matrix for the ensemble learner (1 x confusion matrix)**

**5) Paste the AUC-ROC for the ensemble learner (optional) (1 x AUC-ROC graph)**

**6) Paste the Classification report for the ensemble learner (1 x classification report)**

**7) Use the above screenshots to justify (defend) your choice of the TWO base learners** which you used as base learners for your Ensemble learner.

| iii\. Comment on **1) any improvement in classification performance** as a result of <u>building an Ensemble Learner compared to the individual TWO base learners</u>. **2) Decide whether to recommend your ensemble learner for approval prediction or one of the TWO base learners; 3) justify your recommendation.** |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|                                                                                                                                                                                                                                                                                                                          |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Case Study Title</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><p><strong>Case Study (B): Predicting Maximum Loan Amount.</strong></p>
<p><strong>Research Question: Does machine learning have the potential to assist bankers in predicting the Maximum Loan Amount offered to clients who were approved a loan each? [Total 36 Marks]</strong></p></td>
</tr>
</tbody>
</table>

**Task (1) – Domain Understanding and Designing Your Regression Experiments**

| The bankers decided that regression modelling is required to predict Maximum Loan Amount <u>for those who are approved a loan.</u> With the aid of your <u>Final Python Notebook 1 code outputs</u>**, 1) paste in this analysis report, the Python code output, which shows the dimensions** and **2) the list of the features’ names of your RETAINED data subset** to use for this regression case study. **\[2 Marks\]** |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

**Task (2) – Modelling: Build Predictive Regression Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>a) Your finance team decided to use a decision tree regression (DT) algorithm to model the Maximum Loan Amount. In less than 150 words, explain some added benefits of using a DT regressor to this financial prediction problem.</p>
<p><strong>[2 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
<tr class="even">
<td><strong>References with in-text citation</strong></td>
</tr>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (2) – Modelling: Build Predictive Regression Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>b) With the aid of your <u>Final Python Notebook 3</u> code blocks, use a training–test split approach to build and test</p>
<p><u>TWO Decision Tree (DT) regression models, DT-1 &amp; DT-2.</u></p>
<p><strong>[6 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>i. <u>DT-1 is a fully grown</u> Decision Tree Regressor, <u>DT-2 is a pruned Decision Tree Regressor to FOUR levels</u> Only. <strong>1) Insert in this analysis report the Python code blocks that you used to import, declare, and fit each DT regressor, DT-1 and DT-2.</strong></td>
</tr>
<tr class="even">
<td></td>
</tr>
<tr class="odd">
<td><p>ii. Explain clearly, in less than 200 words, from your inserted code block in (i), <strong>1) the type of pruning you used for DT-2.</strong></p>
<p><strong>2) Explain some of the benefits and disadvantages of the pruning method you used</strong> in the context of (relation to) your bank clients’ regression modelling.</p></td>
</tr>
<tr class="even">
<td></td>
</tr>
</tbody>
</table>

**Task (2) – Modelling: Build Predictive Regression Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>c) With the aid of your <u>Final Python Notebook 3 code outputs,</u> visualise your regression Decision Trees DT-1 and DT-2.</p>
<p><strong>1) Paste in this analysis report a high-resolution graphical representation of DT-1 and DT-2.</strong></p>
<p><strong>[4 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**Task (3) – Evaluating your Maximum Loan Amount DT Regression Models**

<table>
<colgroup>
<col style="width: 9%" />
<col style="width: 14%" />
<col style="width: 48%" />
<col style="width: 16%" />
<col style="width: 10%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="5"><p>Your finance analysts team provided the following success criteria to guide you when evaluating your DT-1 and DT-2 models.</p>
<p><em>“When evaluating both models’ performances, which addresses your research question (b), the model is expected to make some errors in estimating the Maximum Loan Amount. However, since the Maximum Loan Amount offers are made to try to maximise returns and reduce risk of loan defaults, it is important that the selected model deals effectively with errors in Maximum Loan Amount predictions when extreme values are a real concern”</em></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td colspan="5"><p>a) <u>THREE different regression evaluation metrics</u> are noted in the table below.</p>
<p><strong>1) State which evaluation metric/metrics to USE or NOT USE to closely interpret and satisfy the above success criteria</strong>.</p>
<p><strong>2) Justify (Defend) your choice of USE or DO NOT USE for each metric</strong>.</p>
<p>With the aid of Final Python Notebook 3 code outputs,</p>
<p><strong>3) document each metric’s TEST SCORES for each built model in the table below.</strong></p>
<p><strong>[8 Marks]</strong></p></td>
</tr>
<tr class="even">
<td><strong>Metric</strong></td>
<td><strong>1) USE or DO NOT USE</strong></td>
<td><strong>2) Justification for choosing “USING” or “NOT USING” this metric in relation to the success criteria</strong></td>
<td><strong>Model</strong></td>
<td><strong>3) Metric Test Score</strong></td>
</tr>
<tr class="odd">
<td rowspan="2"><strong>MSE</strong></td>
<td rowspan="2"></td>
<td rowspan="2"></td>
<td>DT-1 (Fully Drown)</td>
<td></td>
</tr>
<tr class="even">
<td>DT-2 (Pruned)</td>
<td></td>
</tr>
<tr class="odd">
<td rowspan="2"><strong>MAE</strong></td>
<td rowspan="2"></td>
<td rowspan="2"></td>
<td>DT-1 (Fully Drown)</td>
<td></td>
</tr>
<tr class="even">
<td>DT-2 (Pruned)</td>
<td></td>
</tr>
<tr class="odd">
<td rowspan="2"><strong>R-Square</strong></td>
<td rowspan="2"></td>
<td rowspan="2"></td>
<td>DT-1 (Fully Drown)</td>
<td></td>
</tr>
<tr class="even">
<td>DT-2 (Pruned)</td>
<td></td>
</tr>
</tbody>
</table>

**Task (3) – Evaluating your Maximum Loan Amount DT Regression Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>b) <strong>1) Suggest a single best regression model (DT-1 or DT-2)</strong> <u>based on your ‘USED’ performance metric/s</u> scores, which you defended in Task (3a). <strong>2) Explain how your suggested model fulfils the success criteria.</strong></p>
<p><strong>[4 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (3) – Evaluating your Maximum Loan Amount DT Regression Models**

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>c) Describe to your finance team <strong>any concerns you have about your selected performance metric/s</strong> that you used to select your best decision tree model, which satisfies the success criteria. [200 words maximum] with in-text citation.</p>
<p><strong>[4 Marks]</strong></p></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
</tr>
<tr class="even">
<td><strong>References with in-text citation</strong></td>
</tr>
<tr class="odd">
<td></td>
</tr>
</tbody>
</table>

**Task (3) – Evaluating your Maximum Loan Amount DT Regression Models**

<table>
<colgroup>
<col style="width: 48%" />
<col style="width: 51%" />
</colgroup>
<thead>
<tr class="header">
<th colspan="2">d) Client 60256 was Approved a Loan. With the aid of your <strong>Python Notebook 3 outputs</strong>, use your selected best DT regression model from Task (3.b) to predict the maximum loan amount offer to the client, you must write down which regression Decision Tree you used (DT-1 or DT-2) to estimate the Maximum Loan Amount, then interpret how the estimated offer was reached to the client. Client 60256 attributes’ values are in the following table: <strong>[6 Marks]</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><table>
<colgroup>
<col style="width: 61%" />
<col style="width: 38%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Variable Name</strong></th>
<th><strong>Value</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>ID</td>
<td><strong>60256</strong></td>
</tr>
<tr class="even">
<td>Sex</td>
<td><strong>Female</strong></td>
</tr>
<tr class="odd">
<td>Age</td>
<td><strong>56 Years old</strong></td>
</tr>
<tr class="even">
<td>Education Qualifications</td>
<td><strong>Unknown</strong></td>
</tr>
<tr class="odd">
<td>Income</td>
<td><strong>57,000</strong></td>
</tr>
<tr class="even">
<td>Home Ownership</td>
<td><strong>Rent</strong></td>
</tr>
<tr class="odd">
<td>Employment Length</td>
<td><strong>15</strong></td>
</tr>
<tr class="even">
<td>Loan Intent</td>
<td><strong>Medical</strong></td>
</tr>
<tr class="odd">
<td>Loan Amount</td>
<td><strong>25700</strong></td>
</tr>
<tr class="even">
<td>Loan Interest Rate</td>
<td><strong>23%</strong></td>
</tr>
<tr class="odd">
<td>Loan-to-Income Ratio (LTI)</td>
<td><strong>10%</strong></td>
</tr>
<tr class="even">
<td>Payment Default on File</td>
<td><strong>No</strong></td>
</tr>
<tr class="odd">
<td>Credit History Length</td>
<td><strong>35</strong></td>
</tr>
<tr class="even">
<td>Loan Approval Status</td>
<td><strong>Approved</strong></td>
</tr>
<tr class="odd">
<td>Maximum Loan Amount</td>
<td><strong>?</strong></td>
</tr>
<tr class="even">
<td>Credit Application Acceptance</td>
<td><strong>0</strong></td>
</tr>
</tbody>
</table></td>
<td></td>
</tr>
</tbody>
</table>
