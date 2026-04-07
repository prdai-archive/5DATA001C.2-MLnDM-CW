## Table of Contents

- [[#Part 1 - Supervised Machine Learning Decision Trees]]
    - [[#What is a Decision Tree]]
    - [[#Decision Stumps]]
    - [[#Components of a Decision Tree]]
    - [[#Binary-Class Outcome Decision Tree Example]]
    - [[#Multi-Class Outcome Decision Tree Example]]
    - [[#Building a Decision Tree Step by Step]]
        - [[#Step 1 - Determine the Root Node]]
        - [[#Step 1a - Build Stumps for Categorical Variables]]
        - [[#Step 1b - Build Stumps for Numerical Variables]]
        - [[#Step 2 - Quantifying Impurity]]
        - [[#Step 3 - Select the Root Decision Node]]
        - [[#Step 4 - Select Subsequent Decision Nodes]]
    - [[#Gini Index]]
    - [[#Entropy]]
    - [[#Decision Trees are Greedy]]
    - [[#Decision Trees are Recursive]]
    - [[#Parametric vs Non-Parametric Models]]
        - [[#Logistic Regression Parameters]]
        - [[#Decision Tree Parameters]]
    - [[#Model Parameters vs Hyperparameters]]
    - [[#Overfitting in Decision Trees]]
    - [[#Pruning Decision Trees]]
        - [[#Pre-Pruning (Forward Pruning)]]
        - [[#Post-Pruning (Backwards Pruning)]]
        - [[#Subtree Replacement]]
        - [[#Subtree Raising]]
        - [[#Benefits of Pruning]]
        - [[#Excessive Pruning Warning]]
    - [[#Decision Tree Hyperparameters]]
    - [[#Decision Tree Algorithms]]
    - [[#Advantages of Decision Trees]]
    - [[#Disadvantages of Decision Trees]]
- [[#Part 2 - End-To-End Automated Machine Learning Pipeline Model Selection and Performance Evaluation]]
    - [[#Performance Evaluation Overview]]
    - [[#PyCaret Overview]]
    - [[#PyCaret Workflow]]
    - [[#Installing PyCaret]]
    - [[#Case Study A - Churn and Retention Analysis for Mobile Network Customers]]
        - [[#A Step 1 - Understanding The Business Problem]]
        - [[#A Step 2 - Data Loading]]
        - [[#A Step 3 - Data Understanding]]
        - [[#A Step 4 - Data Preparation]]
        - [[#A Step 5 - Setting up PyCaret ML Pipeline]]
        - [[#A Step 6 - Examining the PyCaret ML Pipeline]]
        - [[#A Step 7 - Building Candidate ML Classification Models]]
        - [[#A Step 8 - Hyperparameter Tuning]]
        - [[#A Step 9 - Model Selection with Dollar Impact Analysis]]
        - [[#A Step 10 - Predictions on the Test Data]]
        - [[#A Step 11 - Finalize Selected Model for Deployment]]
        - [[#A Step 12 - Predict on the Unseen Dataset]]
        - [[#A Step 13 - Save Your Final Model]]
        - [[#A Step 14 - Loading Your Saved Model]]
    - [[#Case Study B - Predicting Diamonds Prices]]
        - [[#B Step 1 - Understanding The Business Problem]]
        - [[#B Step 2 - Data Loading]]
        - [[#B Step 3 - Data Understanding]]
        - [[#B Step 4 - Data Preparation]]
        - [[#B Step 5 - Setting up PyCaret ML Pipeline]]
        - [[#B Step 6 - Building Candidate ML Regression Models]]
        - [[#B Step 7 - Hyperparameter Tuning with Custom Parameter Grid]]
        - [[#B Step 8 - Plot a Model]]
        - [[#B Step 9 - Predict on Test Sample]]
        - [[#B Step 10 - Finalize Model for Deployment]]
        - [[#B Step 11 - Predict on Unseen Data]]
        - [[#B Step 12 - Saving and Loading the Model]]
    - [[#PyCaret Installation Troubleshooting]]

---

# Part 1 - Supervised Machine Learning Decision Trees

---

## What is a Decision Tree

A decision tree is a flowchart-like structure (Graphical Representation) in which each internal node represents a test on a feature (e.g. whether Outlook is Sunny, Overcast or Raining), each leaf node represents a class label (decision taken after computing all features), and the branches represent conjunctions of features that lead to those class labels.

DT is an **inductive learning task** (Discovers rules in the data) that uses particular facts to make more generalized conclusions. For example, by answering each of these yes/no questions, we then came to a conclusion on how long our commute might take.

A decision tree looks like a sequence of tests and outcomes. It can also be described as a tree, a flow chart, or a graph.

---

## Decision Stumps

A **decision stump** is a machine-learning model consisting of a one-level decision tree. It is a decision tree with one internal node (the root) which is immediately connected to the terminal nodes (its leaves).

A decision stump makes a prediction based on the value of just a single input feature. Sometimes they are also called **1-rules**.

Decision stumps are often called **"weak learners"** or **"base learners"** --- if combined together (perform together) or in other words **ensembled**, they could produce a **strong learner**.

> [!note] Homework Look up **AdaBoost** --- an ensemble method that combines multiple weak learners (decision stumps) into a strong learner.

```mermaid
graph TD
    A["Decision Node<br/>(Root)"] -->|Branch 1| B["Leaf<br/>(Class A)"]
    A -->|Branch 2| C["Leaf<br/>(Class B)"]
```

---

## Components of a Decision Tree

A decision tree has the following components:

- **Decision Node** --- An internal node where a test on a feature is performed
- **Leaf** --- A terminal node representing a class label or decision outcome
- **Branches** --- The connections between nodes representing the conjunctions of features leading to class labels
- **Subtree** --- A portion of the tree below a particular decision node

---

## Binary-Class Outcome Decision Tree Example

Consider three input variables X1, X2 and X3 where:

- X1 is Weather Outlook: {Sunny, Overcast, Raining}
- X2 is Humidity Level: {Normal, High}
- X3 is Windy status: {Yes, No}

Y is the Target Variable: {Go out, Stay indoors}

```mermaid
graph TD
    A["Variable 1: Outlook?"] -->|Sunny| B["Variable 2: Humidity?"]
    A -->|Overcast| C["Go Out"]
    A -->|Raining| D["Variable 3: Windy?"]
    B -->|Normal| E["Go Out"]
    B -->|High| F["Stay Indoors"]
    D -->|Yes| G["Stay Indoors"]
    D -->|No| H["Go Out"]
```

> [!question] Key Question Why did we check the "Outlook" first (Top of the tree)? Why not the "Wind" or the "Humidity"? This is answered by the impurity/purity measures like Gini Index and Entropy discussed below.

---

## Multi-Class Outcome Decision Tree Example

Based on data obtained from 70 London resident students for three variables X1, X2 and X3 where:

- X1 Departure Hour: {7 AM, 8 AM, 9 AM}
- X2 Accident on road: {Yes, No}
- X3 Train delay: {Yes, No}

Y Arrival time (Class): {On time, Late within 20 minutes, Very Late After 20 minutes}

```mermaid
graph TD
    A["Departure Hour?"] -->|7 AM| B["On Time"]
    A -->|8 AM| C["Accident on Road?"]
    A -->|9 AM| D["Train Delay?"]
    C -->|No| E["On Time"]
    C -->|Yes| F["Late within 20 mins"]
    D -->|No| G["Late within 20 mins"]
    D -->|Yes| H["Very Late after 20 mins"]
```

> [!question] Key Question Why did we check the "Departure Hour" first (Top of the tree)? Why not the other variables? Because it provides the highest purity (or lowest impurity) when splitting the target variable.

---

## Building a Decision Tree Step by Step

This walkthrough uses the movie rating example dataset with three features: Age, Had Soft Drink, and Had Popcorn, and a target variable of Rating (thumbs up or thumbs down).

### Step 1 - Determine the Root Node

Which variable should be the root node? Age, Had Soft Drink, or Had Popcorn.

To determine this, take each variable in turns to see which one provides the **highest purity** of the outcome variable rating.

### Step 1a - Build Stumps for Categorical Variables

Build stumps for the categorical variables {Had Soft Drink, Had Popcorn}.

For each categorical variable, create a stump and examine the leaves. A **pure leaf** contains only one class of outcomes. An **impure (mixed) leaf** contains a mixture of outcome classes. An **empty leaf** (denoted as EMPTY O) contains no instances.

The question to answer: Which stump is better at separating (classifying) the positive and negative outcomes? Popcorn or Soft Drink?

### Step 1b - Build Stumps for Numerical Variables

Build stumps for the numerical variable {Age}.

For numerical variables, the process involves:

1. **Sort** the values of the numerical variable
2. Calculate candidate thresholds (midpoints between adjacent sorted values)
3. Build a stump for each candidate threshold
4. Evaluate the purity of each stump

### Step 2 - Quantifying Impurity

How can we quantify impurity in the leaves? Can we calculate a score?

There are multiple methods to quantify purity or impurity in features (variables). Examples include:

- **Gini Index**
- **Entropy**
- **Information Gain Evaluation**
- **Information Gain Ratio**

The **Total Gini Impurity** for a variable is the **Weighted Average** of the Gini Impurities of the leaves.

The calculation follows these steps:

- **(A)** Calculate the Gini Impurity for each individual leaf
- **(B)** Determine the weight of each leaf (proportion of total instances in that leaf)
- **(C)** Calculate the weighted average across all leaves

Example: Popcorn Gini = 0.405

### Step 3 - Select the Root Decision Node

Rank the impurity Gini scores per stump:

|Variable Stump|Gini Impurity Score|
|---|---|
|Soft Drink|0.214|
|Age < 15|0.343|
|Age < 44|0.343|
|Popcorn|0.405|

The variable with the **lowest Gini Impurity** becomes the root node. In this case, **Soft Drink** (Gini = 0.214) is selected as the root decision node.

### Step 4 - Select Subsequent Decision Nodes

After determining the root node, repeat the process for each impure leaf to decide which of the remaining variables (Popcorn or Age) should be used to further purify the data.

This recursive process continues until all leaves are pure or a stopping criterion is met.

```mermaid
graph TD
    A["Had Soft Drink?"] -->|Yes| B["Leaf: Pure"]
    A -->|No| C["Further Split:<br/>Popcorn? Age?"]
    C -->|Option 1| D["Popcorn?"]
    C -->|Option 2| E["Age < threshold?"]
```

---

## Gini Index

The Gini Index is a measure of impurity (or purity) used for determining the best splits in a decision tree.

**Gini Impurity Formula for a single leaf:**

$$Gini = 1 - \sum_{i=1}^{n} p_i^2$$

Where $p_i$ is the probability of class $i$ in the leaf.

- A Gini Impurity of **0** means the leaf is **perfectly pure** (all instances belong to a single class)
- A Gini Impurity of **0.5** (for binary classification) means the leaf is **maximally impure** (instances are evenly split between classes)

**Total Gini Impurity for a variable** is the **Weighted Average** of the Gini Impurities of its leaves:

$$Gini_{total} = \sum_{j=1}^{k} \frac{n_j}{N} \cdot Gini_j$$

Where $n_j$ is the number of instances in leaf $j$, $N$ is the total number of instances, and $Gini_j$ is the Gini Impurity of leaf $j$.

---

## Entropy

Entropy is a measure of **disorder** in the system (node and leaves in a DT), therefore, it can be considered as a measure for impurity.

**Entropy Formula:**

$$Entropy = -\sum_{i=1}^{n} p_i \cdot \log_2(p_i)$$

Where $p_i$ is the probability of class $i$.

- An Entropy of **0** means the node is **perfectly pure**
- An Entropy of **1** (for binary classification) means the node is **maximally impure**

**Total Entropy** for a variable is the **Weighted Average** of the Entropy disorder at the leaves.

The process for building a tree using Entropy:

1. Build stumps for the predictor (independent) variables
2. Quantify disorder in the leaves by calculating an Entropy score
3. Select the variable with the lowest weighted entropy as the root node

Example: Entropy = 0.85 for a particular variable stump

---

## Decision Trees are Greedy

Decision Tree favours **high purity** or **low impurity** to build its nodes and leaves.

Purity/Impurity/Entropy-based methods that determine the best tree splits bias the whole tree model towards the highest purity or lowest impurity of labels, hence called **greedy algorithms**.

This means the tree always makes the locally optimal choice at each node, without considering whether that choice leads to the globally best tree structure.

---

## Decision Trees are Recursive

A Decision Tree involves **repeated applications of a procedure** (Gini impurity calculations or Entropy calculations) to choose the best split.

DT performs multiple tries to find the best attribute (feature) that performs the best at classifying the training data. They may not need to use all variables in the tree.

This process is repeated until a leaf node (successive results) is reached, hence called **recursive binary splitting**.

---

## Parametric vs Non-Parametric Models

### Logistic Regression Parameters

Standard logistic regression is a **parametric model**. The logistic regression model is parametric because it has a **finite set of parameters**. Specifically, the parameters are the regression coefficients. These usually correspond to one for each predictor plus a constant.

In week 2 we learnt that logistic regression has parameters that are estimated during training. For example, with three features, Logistic Regression will have the parameters: $\beta_0, \beta_1, \beta_2, \beta_3$.

When we increase sample records (additional rows, same variables), the **estimated values** of parameters $\beta_0, \beta_1, \beta_2, \beta_3$ may change, but the **count of parameters stays the same**.

### Decision Tree Parameters

A decision tree also has parameters that are estimated during training, but it is a **non-parametric model**.

Standard Decision Trees are non-parametric models because they don't need a predetermined set of parameters before training can start as in parametric models --- rather, the tree fits the data very closely and fits using **as many parameters as required** during training.

When we increase sample records (additional rows, same variables), the decision tree parameters could change **including both their estimated values and their count**. For example:

- For J48 (a variation of DT) with n=7, we may have 2 parameters --- one for Soft Drink and the second for Popcorn
- For J48 with n=15 (more data), we may have entirely new parameters, all for Age

**Why does the number of parameters change when we add new records?**

- The additional records could have changed the original labels' distribution
- Adding new records could have impacted the Entropy/purity/impurity scores
- The DT algorithm has no predefined learnable parameters before training
- The DT calculates its parameters on the go during training on the new data

---

## Model Parameters vs Hyperparameters

|Aspect|Model Parameters (Learnable)|Hyperparameters|
|---|---|---|
|Definition|Configurations of a model which are **internal** to the model|**Explicitly specified** parameters that control the training process|
|Purpose|Essential for **making predictions**|Essential for **optimising the model**|
|Determined by|Learned/estimated **during training**|Set **before training** by the data scientist|
|Examples (DT)|Split variables, split thresholds, leaf class assignments|max_depth, min_samples_split, min_samples_leaf|
|Examples (LR)|Regression coefficients $\beta_0, \beta_1, ...$|Learning rate, regularisation strength|

---

## Overfitting in Decision Trees

A classifier with **high variance** and **low bias** is potentially an overfit model.

As the tree grows freely to full length, it starts creating new parameters (new rules) to reach the best purity at leaves. Thus, it could start to account for a very **small number of instances**.

This means that the classifier attention (shift) starts to account for **individual data points**, leading to high variance and low bias.

A potential problem is creating **one segment (rule) for just one data point**, which means the model is memorising the training data rather than learning general patterns.

The decision tree classifier boundaries may become extremely complex and irregular, perfectly fitting the training data but failing to generalise to new, unseen data.

---

## Pruning Decision Trees

The solution to overfitting is pruning --- simplifying the tree structure. There are two main approaches:

### Pre-Pruning (Forward Pruning)

Pre-pruning involves **stopping the tree before it has completed classifying** the training data. This is also known as **early stopping**.

For example, this is done by putting a **limit on the minimum number of instances per leaf**, which will limit adding more attributes.

If you specified before growing the tree that the minimum number of instances is 4 in a node, then the decision tree will not look for another variable for further purification of that node.

> [!warning] Limitation of Pre-Pruning This may be problematic. Sometimes attributes individually do not contribute much to a decision, but **combined**, they may have a significant impact. Pre-pruning might prevent the tree from discovering these combined effects.

### Post-Pruning (Backwards Pruning)

The post-pruning approach eliminates branches from a **"completely grown" tree**. A tree node is pruned by eliminating its branches. There are two types of post-pruning: **subtree replacement** and **subtree raising**.

### Subtree Replacement

Subtree Replacement replaces the node with a leaf holding the **majority labels**. The entire subtree below a node is removed and replaced with a single leaf that predicts the most common class at that point.

### Subtree Raising

Subtree Raising moves the node **higher up towards the root node** --- the node with a leaf holding the majority labels --- **if the estimated error doesn't get bigger**. This effectively shortens the path in the tree while maintaining or improving accuracy.

### Benefits of Pruning

The clear benefits of pruning Decision Tree models include:

- **Improved Generalisation** --- The pruned tree performs better on unseen data
- **Simplified Model Interpretation** --- A smaller tree is easier to follow in how it has reached its decisions
- **Reduced Computation Requirements** --- A simpler tree requires less processing

> [!tip] Big Data Consideration When modelling Big Data with Decision Trees, **pre-pruning** is strongly recommended for an efficient use of computing resources (Think Sustainability). Pre-pruning prevents the full tree from ever being built, saving significant computational resources compared to growing a full tree and then post-pruning it.

### Excessive Pruning Warning

Pruning simplifies a DT. However, **excessive use of pruning** in a Decision Tree may likely build an **under-fitted model** --- a model with very high bias and very low variance. The model becomes too simple to capture the underlying patterns in the data.

---

## Decision Tree Hyperparameters

Decision Tree growth can be controlled by setting up various hyperparameters before running the decision tree modelling algorithm. Some of these parameters perform post-pruning while others are for pre-pruning.

In all cases, they are there for you to set to **prevent overfitting** your training data with fully-grown trees and **improve the interpretability** of the decision rules in a tree.

Key hyperparameters include:

|Hyperparameter|Description|
|---|---|
|`splitter`|Strategy used to choose the split at each node|
|`max_depth`|Maximum depth of the tree|
|`min_samples_split`|Minimum number of samples required to split an internal node|
|`min_samples_leaf`|Minimum number of samples required to be at a leaf node|
|`min_weight_fraction_leaf`|Minimum weighted fraction of the sum total of weights required to be at a leaf node|
|`max_leaf_nodes`|Maximum number of leaf nodes|
|`min_impurity_decrease`|A node will be split if this split induces a decrease of impurity greater than or equal to this value|
|`ccp_alpha`|Complexity parameter used for Minimal Cost-Complexity Pruning|
|`reduced_validation_error`|Used in some algorithms for post-pruning|
|`confidence_factor`|Used in C4.5 algorithm for post-pruning|

> [!info] Further Reading Understand these hyperparameters in detail: https://python.plainenglish.io/decision-tree-parameters-explanations-tuning-a2b0749976e5

---

## Decision Tree Algorithms

Decision Tree algorithms can be used to predict **categorical class labels** in classification problems. Also, some DT algorithms can be used to predict **numerical labels** (outputs) --- these are called **regression trees**.

Trees used for regression and trees used for classification have some similarities but also some differences, such as the procedure used to determine where to split and the performance metrics used to evaluate them.

Examples of Decision Tree algorithms:

|Algorithm|Notes|
|---|---|
|**ID3**|Iterative Dichotomiser 3 --- uses Information Gain|
|**C4.5**|Successor of ID3 --- uses Gain Ratio|
|**C5.0**|Commercial successor of C4.5|
|**CART**|Classification and Regression Trees --- uses Gini Index|
|**CHAID**|Chi-squared Automatic Interaction Detection|
|**MARS**|Multivariate Adaptive Regression Splines|
|**FDT**|Fuzzy Decision Tree|

---

## Advantages of Decision Trees

- Classification and Regression Trees are an easily **understandable and transparent** method for predicting or classifying new records
- A tree graphical representation of a set of rules makes it easy to **interpret the decisions** behind the predictions
- As trees do not make any assumptions about the data structure, they usually require **large samples**
- Can model **complex boundaries** to solve **non-linear problems**

---

## Disadvantages of Decision Trees

- While decision trees classify quickly, the **time for building a tree may be higher** than another type of classifier
- Decision trees can easily **overfit** training data
- Decision trees suffer from a problem of **errors propagating** throughout a tree. A very serious problem as the number of classes increases
- **Errors in the data** may render the model's interpretability unreliable. For example, how come 7 and 12-year-olds are watching an 18-rated film? Can they even sign up to Netflix?
- A **small change in the data** could cause a **large change** in the parameter estimate (high variance)

---

# Part 2 - End-To-End Automated Machine Learning Pipeline Model Selection and Performance Evaluation

---

## Performance Evaluation Overview

**Performance Evaluation** is an indispensable process in any machine-learning project. Our machine learning process may not always result in an optimal model with the expected accuracy. Hence, performance measurement is needed to evaluate the effectiveness of a trained model in prediction.

There are a great variety of metrics which are used in performance measurement but in general they can be categorised based on the model type:

1. **Classifier** metrics
2. **Regressor** metrics

Seven common performance metrics used in classification projects include metrics such as Accuracy, AUC, Recall, Precision, F1-Score, MCC, and Kappa. There are other classification performance metrics as well that should be explored during free time.

---

## PyCaret Overview

[PyCaret](https://pycaret.gitbook.io/docs/) is an open-source, **low-code machine learning library** in Python that automates machine learning workflows. It is an end-to-end machine learning and model management tool that exponentially speeds up the experiment cycle and makes you more productive.

In comparison with the other open-source machine learning libraries, PyCaret is an alternate low-code library that can be used to replace **hundreds of lines of code with few lines only**. This makes experiments exponentially fast and efficient.

PyCaret is essentially a Python wrapper around several machine learning libraries and frameworks such as **scikit-learn, XGBoost, LightGBM, CatBoost, spaCy, Optuna, Hyperopt, Ray**, and a few more.

The design and simplicity of PyCaret are inspired by the emerging role of **citizen data scientists**. [Citizen Data Scientists](https://www.techtarget.com/searchbusinessanalytics/definition/citizen-data-scientist) are power users who can perform both simple and moderately sophisticated analytical tasks that would previously have required more technical expertise. A citizen data scientist is an individual who does some data science work for an organization but doesn't hold the title of data scientist or have a formal background in advanced analytics, statistics or related disciplines. Citizen data scientists can include business analysts, data-savvy business users, business intelligence (BI) analysts and developers, data engineers and other workers.

---

## PyCaret Workflow

```mermaid
flowchart LR
    A["Getting Data"] --> B["Setting up<br/>Environment"]
    B --> C["Create Model"]
    C --> D["Tune Model"]
    D --> E["Plot Model"]
    E --> F["Predict Model"]
    F --> G["Save / Load<br/>Model"]
```

- **Getting Data:** How to import data from the PyCaret repository
- **Setting up Environment:** How to set up a regression/classification experiment in PyCaret and get started with building models
- **Create Model:** How to create a model, perform cross-validation and evaluate metrics
- **Tune Model:** How to automatically tune the hyperparameters of a model
- **Plot Model:** How to analyze model performance using various plots
- **Predict Model:** How to make predictions on new/unseen data
- **Save / Load Model:** How to save/load a model for future use

---

## Installing PyCaret

```python
# install pycaret
!pip install pycaret
```

> [!note] Some functionalities presented here may not be supported in an earlier used package of Scikit-learn.

---

## Case Study A - Churn and Retention Analysis for Mobile Network Customers

### A Step 1 - Understanding The Business Problem

The primary objective of the customer churn predictive model is to **retain customers at the highest risk of churn** by proactively engaging with them. For example: Offer a gift voucher or any promotional pricing and lock them in for an additional year or two to extend their lifetime value to the company.

We want a customer churn predictive model to predict the churn in advance (let's say one month in advance, three months in advance, or even six months in advance --- it all depends on the use-case). This means that you have to be **extremely careful of the cut-off date** i.e. You shouldn't be using any information after the cut-off date as a feature in the machine learning model, otherwise it will be **leakage**. The period before the cut-off date is known as the **Event**.

**Process flow for using ML for customer retention:**

```mermaid
flowchart LR
    A["Model trained on<br/>customer churn history<br/>(event period for X features,<br/>performance window for target)"] --> B["Every month: active customer<br/>base passed to ML<br/>Predictive Model"]
    B --> C["Returns probability<br/>of churn for<br/>each customer"]
    C --> D{"High probability<br/>of churn?"}
    D -->|Yes| E["Retention teams<br/>engage customer<br/>(promotion/gift card)"]
    D -->|No| F["Happy customer<br/>No action taken"]
```

- A model is trained on customer churn history (event period for X features and performance window for target variable)
- Every month active customer base is passed onto the ML Predictive Model to return the probability of churn for each customer (in business lingo, this is sometimes called a **score of churn**)
- The list will be sorted from highest to lowest probability value (or score as they say it) and the customer retention teams will start engaging with the customer to stop the churn, normally by offering some kind of promotion or gift card to lock in few more years
- Customers that have a very low probability of churn (or essentially model predicts no-churn) are happy customers. No actions are taken on them

### A Step 2 - Data Loading

For this tutorial, we are using a [Telecom Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn) dataset from Kaggle. The dataset already contains the target column that we can use as is.

```python
# Import Data manipulation libraries
import pandas as pd
import numpy as np

# Expand truncated values in pandas data frame
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_columns', 100)
pd.set_option('display.width', 100)

# Load your dataset
dataset = pd.read_csv('/content/Telco-Customer-Churn2.csv')
dataset.head()
```

The dataset contains columns such as: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, and Churn (target).

### A Step 3 - Data Understanding

To investigate the dataset, check the dimensions, data types, and missing data.

```python
# Check dataset dimensions
dataset.shape
# Output: (7043, 21)

# check data types
dataset.info()

# Investigate the portion of missing data values in each feature
dataset.isnull().sum()/len(dataset)*100
```

Intuitively, **contract type**, **tenure** (length of stay of the customer), and **pricing plans** typically provide very important information when it comes to customer churn or retention.

Visualise the relationship in scatter plots:

```python
# Visualise churn in the three types of contracts
import plotly.express as px
fig = px.scatter(x=dataset['tenure'], y=dataset['TotalCharges'],
                 color = dataset['Churn'], template = 'presentation',
                 opacity = 0.5, facet_col = dataset['Contract'],
                 title = 'Customer Churn by Tenure, Charges, and Contract Type',
                 labels = {'x' : 'Customer Tenure', 'y' : 'Total Charges $'})
fig.show()
```

```python
# Visualise churn by monthly charges
import plotly.express as px
fig = px.scatter(x=dataset['tenure'], y=dataset['MonthlyCharges'],
                 color = dataset['Churn'], template = 'presentation',
                 opacity = 0.5, facet_col = dataset['Contract'],
                 title = 'Customer Churn by Tenure, Monthly Charges & Contract Type',
                 labels = {'x' : 'Customer Tenure', 'y' : 'MonthlyCharges $'})
fig.show()
```

> [!important] Observation Most churn can be seen in the contracts that are **"Month-to-Month"**. Also, as the tenure increases so do the total charges. Look at the monthly charges and their effect on customer churning. Think Business!

### A Step 4 - Data Preparation

In order to demonstrate the use of the `predict_model` function on unseen data, a sample of **10%** of customer records has been withheld from the original dataset to be used for predictions. This should not be confused with a train/test split as this particular split is performed to simulate a **real-life scenario**. Another way to think about this is that these 10% records are not available at the time when this machine learning experiment was performed.

The remaining **90%** of the data set will then be divided into **80:20** training and test split. The training data 80% will be folded with **k=5 Cross Validation (CV)** used to build many candidate machine learning models.

The models will be tested on the 20% test set to evaluate each candidate model and produce performance metrics, one candidate model is selected.

```python
data = dataset.sample(frac=0.9, random_state=786)
data_unseen = dataset.drop(data.index)

data.reset_index(drop=True, inplace=True)
data_unseen.reset_index(drop=True, inplace=True)

print('Data for Modeling: ' + str(data.shape))
print('Unseen Data For Predictions: ' + str(data_unseen.shape))
# Output:
# Data for Modeling: (6339, 21)
# Unseen Data For Predictions: (704, 21)
```

```mermaid
flowchart TD
    A["Original Dataset<br/>7043 records"] --> B["90% Data for Modeling<br/>6339 records"]
    A --> C["10% Unseen Data<br/>704 records<br/>(simulates production)"]
    B --> D["80% Training Set<br/>~5071 records"]
    B --> E["20% Test Set<br/>~1268 records"]
    D --> F["k=5 Cross Validation<br/>Train candidate models"]
    F --> G["Evaluate on Test Set"]
    G --> H["Select Best Model"]
    H --> I["Finalize on full 90%"]
    I --> J["Predict on Unseen 10%"]
```

### A Step 5 - Setting up PyCaret ML Pipeline

The **setup** function initializes the environment in PyCaret and creates the **transformation pipeline** to prepare the data for modelling and deployment. `setup` must be called before executing any other function in PyCaret. It takes two **mandatory parameters**: a **pandas data_frame** and the **name of the target column**. All other parameters are optional and are used to customize the pre-processing pipeline.

When setup is executed, PyCaret's inference algorithm will automatically infer the data types for all features based on certain properties. The data type should be inferred correctly but this is not always the case. To account for this, PyCaret displays a table containing the features and their inferred data types after setup function is executed. If all of the data types are correctly identified `enter` can be pressed to continue or `quit` can be typed to end the experiment.

> [!warning] Ensuring that the data types are correct is really important in PyCaret as it automatically performs multiple type-specific preprocessing tasks which are imperative for machine learning models.

Alternatively, you can also use `numeric_features` and `categorical_features` parameters in the setup to pre-define the data types.

```python
from pycaret.classification import *

telecom = setup(data, target = 'Churn',
                max_encoding_ohe = 100,
                fold_strategy = 'kfold',
                fold = 5,
                data_split_stratify = True,
                transformation = False,
                train_size = 0.8,
                ignore_features = ['customerID'],
                ordinal_features = {'Contract' : ['Month-to-month', 'One year', 'Two year']},
                normalize = True,
                normalize_method = 'minmax',
                low_variance_threshold = 0.1,
                numeric_imputation = 'mean',
                categorical_imputation = 'mode',
                session_id = 43)
```

**Explanation of setup parameters:**

|Parameter|Value|Description|
|---|---|---|
|`target`|'Churn'|The target column to predict|
|`max_encoding_ohe`|100|Maximum categories for One-Hot-Encoding|
|`fold_strategy`|'kfold'|Cross-validation strategy|
|`fold`|5|Number of CV folds|
|`data_split_stratify`|True|Maintain class distribution in splits|
|`transformation`|False|No power transformation|
|`train_size`|0.8|80% training, 20% test|
|`ignore_features`|['customerID']|Features to exclude|
|`ordinal_features`|Contract ordering|Define ordinal feature ordering|
|`normalize`|True|Apply normalisation|
|`normalize_method`|'minmax'|Min-Max scaling method|
|`low_variance_threshold`|0.1|Drop features with low variance|
|`numeric_imputation`|'mean'|Impute numeric missing values with mean|
|`categorical_imputation`|'mode'|Impute categorical missing values with mode|
|`session_id`|43|Random seed for reproducibility|

**Key observations after setup:**

- **session_id:** A pseudo-random number distributed as a seed in all functions for later reproducibility. If no session_id is passed, a random number is automatically generated that is distributed to all functions
- **Original Data:** The original shape of data (6339, 21) is transformed into (6339, 39)
- **Transformed Train Set:** The number of features has increased from 19 to 39 due to **categorical encoding**

**Normalisation:**

We studied previously how to normalise features of numeric type using **min-max** and **standardization** scaling methods. In this experiment we specify the use of **min-max** scaling for numeric features. With min-max scaling, the maximum value within a variable will be 1 while the minimum is transformed to 0, the values in between the minimum and maximum are transformed into ratios between 0 and 1.

$$X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$$

**One-Hot-Encoding vs Label Encoding:**

Categorical features can be normalised by bringing all features to the same level of categories.

- **One-Hot-Encoding** can be used to normalise categorical features. For each categorical feature, each category is transformed into a feature with a value of 1 and 0 depending on its occurrence in each instance. One-Hot-Encoding **creates new variables** --- one binary column per category.
    
- **Label Encoding** is used to transform categorical values from text format into numeric code format to maximize compatibility with a wider range of algorithms. Label Encoding **does not create new variables**. It assigns each category a unique integer. Label encoder is used in our experiment to transform the target feature.
    

> [!caution] Do not confuse One-Hot-Encoding with Label Encoding. They serve different purposes and have different effects on the feature space.

### A Step 6 - Examining the PyCaret ML Pipeline

Examining the preprocessing pipeline configuration can be important to ensure that your dataset is prepared adequately. You can use `get_config()` to perform your checks.

```python
# To get a list of all possible checks on configurations
get_config()

# to view the training set X inputs before transformation
get_config('X_train')

# To view the training set X inputs after transformation
get_config('X_train_transformed')

# To view the training set Y target before transformation
get_config('y_train')

# To view the training set Y target after transformation
get_config('y_train_transformed')

# To view the full pipeline
get_config('pipeline')

# To view the full dataset after transformation
get_config('dataset_transformed')
```

### A Step 7 - Building Candidate ML Classification Models

Comparing all candidate models to evaluate performance is the recommended starting point for modelling once the setup is completed (unless you exactly know what kind of model you need, which is often not the case). This function trains all models in the model library and scores them using **k-fold cross-validation** for metric evaluation. The output prints a scoring grid that shows average **Accuracy, AUC, Recall, Precision, F1-Score, MCC and Kappa** across the folds (K = 5) along with the training time each model took.

```python
# compare all models
best_model = compare_models(sort = 'Accuracy')
```

One line of code and we have trained and evaluated over **15 models** using cross-validation. The scoring grid printed highlights the highest performing metric for comparison purposes only. The grid by default is sorted using Accuracy which can be changed by passing the `sort` parameter. For example, `compare_models(sort = 'RMSLE')` will sort the grid by RMSLE (lower to higher since lower is better). By default, `compare_models` returns the best performing model based on default sort order but can be used to return a list of top N models by using the `n_select` parameter.

There are additional classifiers that you can build in PyCaret. Those are non-turbo algorithms which take longer time to build. By default `compare_models` builds Turbo classifiers. To see the full list of classifiers use `models()`. To build a specific classifier use the `create_model` function.

```python
# To view all available algorithms
models()
```

`create_model` is the most granular function in PyCaret and is often the foundation behind most of the PyCaret functionalities. As the name suggests this function trains and evaluates a model using cross-validation that can be set with the `fold` parameter. The output prints a scoring grid that shows the performance metrics by fold.

**Creating a KNN model with k=5 and Manhattan distance:**

```python
# to create a KNN model with k=5
knn = create_model('knn', n_neighbors = 5, metric = 'manhattan')
```

**Evaluating the model:**

One way to analyze the performance of models is to use the `evaluate_model` function which displays a user interface for all of the available plots for a given model. It internally uses the `plot_model` function.

```python
# Graphical plot
evaluate_model(knn)

# You can now compare the KNN model performance to your best_model
# (Gradient Boosting Classifier)
evaluate_model(best_model)
```

The `evaluate_model` function provides access to plots including:

- Confusion Matrix
- Classification Report
- AUC-ROC Curve
- Feature Importance
- And more

### A Step 8 - Hyperparameter Tuning

When a model is created using the `create_model` function it uses the **default hyperparameters** to train the model. In order to tune hyperparameters, the `tune_model` function is used. This function automatically tunes the hyperparameters of a model using **RandomGridSearch** on a pre-defined search space. The output prints a scoring grid that shows classification performance metrics by fold. To use the custom search grid, you can pass the `custom_grid` parameter in the `tune_model` function.

```python
# Tune the KNN model
tuned_knn = tune_model(knn)
```

When comparing both the KNN model before and after tuning, we notice an improvement across all performance metrics. You can also view the KNN hyperparameters before and after tuning using the `print()` function.

```python
# To view the knn hyperparameters before tuning
print(knn)

# To view the knn hyperparameters after tuning
print(tuned_knn)
```

Use the `evaluate_model()` function to assess the performance metrics for the **tuned KNN model** by examining the graphical plots including the confusion matrix and the classification report.

```python
# Graphical plot of tuned KNN
evaluate_model(tuned_knn)
```

**Tuning the best model (Gradient Boosting Classifier):**

```python
# Tune the Gradient Boosting Classifier
tuned_best_model = tune_model(best_model)
```

> [!important] Observation The tuning of the best model hyperparameters resulted in a **slight deterioration** of classification accuracy performance compared to the original GBC model. Therefore, we will stick to our best model performance metrics. Tuning does not always improve performance.

### A Step 9 - Model Selection with Dollar Impact Analysis

In a churn model, often, the reward of _true positives_ is way different from the cost of _false positives_. Let's use the following assumptions:

- GBP 1,000 discount will be offered on the term of the agreement to all the customers identified as churn positive (True Positive + False Positive)
- If we are able to stop a customer leaving (churn), we will gain GBP 5,000 in customer lifetime value

**Gradient Boosting Classifier:**

|Category|Customers|Value|Total|
|---|---|---|---|
|True Positive (Correct churn)|172|$5,000 (Profit)|$860,000|
|True Positive + False Positive|172 + 78 = 250|$1,000 (Discount Loss)|$250,000|
|||**Gross Profit**|**$610,000**|

**Tuned KNN Classifier:**

|Category|Customers|Value|Total|
|---|---|---|---|
|True Positive (Correct churn)|184|$5,000 (Profit)|$920,000|
|True Positive + False Positive|184 + 118 = 302|$1,000 (Discount Loss)|$302,000|
|||**Gross Profit**|**$618,000**|

We can see that the tuned KNN model has generated higher Gross Profit by **$8,000**. However, this additional $8K required spending an additional **$52,000** discounts above the discount value spent in the Gradient Boosting Classifier model. The business will have to decide on which model to go for based on their budget. So, in this case they decided to go with the cheaper model, our **best_model**, GBC.

> [!tip] Key Takeaway Model selection is not always about the highest accuracy. **Business context**, including costs, budgets, and the monetary impact of different types of errors (false positives vs false negatives), plays a critical role in selecting the best model for deployment.

### A Step 10 - Predictions on the Test Data

Before finalizing the model, it is advisable to perform one final check by predicting the test set and reviewing the evaluation metrics. If you look at the information in Step 4 above, you will see that 20% (1268 samples) of the data has been separated out as a test sample. All of the evaluation metrics we have seen above are **cross-validated results based on the training set (80%) only**.

Now, using our selected final model stored in `best_model`, we will predict the test sample and evaluate the metrics to see if they are materially different than the CV results.

```python
# Perform a direct test of the best_model on the test set
predict_model(best_model)
```

The accuracy on the test set is **0.8076** compared to **0.8063** achieved on the best_model CV results (in Step 7). This is not a significant difference. If there is a large variation between the test and CV results, then this would normally indicate **over-fitting** but could also be due to several other factors and would require further investigation. In this case, we will move forward with finalizing the model and predicting on unseen data (the 10% that we had separated in the beginning and never exposed to PyCaret).

### A Step 11 - Finalize Selected Model for Deployment

**Model finalization** is the last step in the experiment. A machine learning workflow in PyCaret starts with the setup, followed by comparing all models using `compare_models` and shortlisting a few candidate models (based on the metric of interest) to perform several modelling techniques such as hyperparameter tuning, ensembling, stacking, etc. This workflow will eventually lead you to the **best model** for use in making predictions on **new and unseen data**.

The `finalize_model` function fits the model onto **the complete dataset** including the test set sample (20% in this case). The purpose of this function is to **train the model on the complete dataset before it is deployed in production**.

```mermaid
flowchart LR
    A["Training Set<br/>80%"] --> B["Test Set<br/>20%"]
    B --> C["Combined<br/>100% of modeling data"]
    C --> D["finalize_model()<br/>Retrain on full dataset"]
    D --> E["Final Model<br/>Ready for Production"]
```

```python
final_best_model = finalize_model(best_model)
print(final_best_model)
```

> [!danger] Warning Once the model is finalized using `finalize_model`, the entire dataset including the test set is used for training. As such, if the model is used for predictions on the test set after `finalize_model` is used, the information grid performance printed will be **misleading** as you are trying to predict on the same data that was used for modelling.

To demonstrate this point:

```python
predict_model(final_best_model)
```

Notice how the accuracy in the `final_best_model` has increased to **0.8289** from **0.8076**, and the AUC increased from **0.8590 to 0.8908** even though the model is the same. This is because the `final_best_model` variable is trained on the complete dataset including the test set.

### A Step 12 - Predict on the Unseen Dataset

The `predict_model` function is used to predict the unseen/new dataset. The only difference from the section above is that this time we will pass the `data_unseen` parameter. `data_unseen` is the variable created at the beginning of the tutorial and contains 10% (704 samples) of the original dataset which was never exposed to PyCaret.

```python
# Predicting on unseen data
unseen_predictions = predict_model(final_best_model, data=data_unseen)
unseen_predictions.head()
```

Save the predictions on the unseen data as a .csv file and download it from Google Colab:

```python
# This will save the dataset without the row indices
unseen_predictions.to_csv(r'/content/unseen_prediction.csv', index=True)
```

### A Step 13 - Save Your Final Model

We have now finished the experiment by finalizing the `best_model` which is now stored in `final_best_model` variable. We have also used the model stored in `final_best_model` to predict `data_unseen`. This brings us to the end of our experiment, but one question is still to be asked: What happens when you have more new data to predict? Do you have to go through the entire experiment again? The answer is **no**, PyCaret's inbuilt function `save_model` allows you to save the model along with the **entire transformation pipeline** for later use.

```python
save_model(final_best_model, 'Final_best_Model(gbc)')
```

### A Step 14 - Loading Your Saved Model

To load a saved model at a future date in the same or an alternative environment, upload your saved model file to your Google Colab environment. Use PyCaret's `load_model` function to easily apply the saved model on new unseen data for prediction.

```python
import pycaret
from pycaret.classification import *
saved_final_best_model = load_model('/content/Final_best_Model(gbc)')
```

Transformation Pipeline and Model Successfully Loaded. Once the model is loaded in the environment, you can simply use it to predict any new data using the same `predict_model` function.

Below we have applied the loaded model to predict new customers data which are in the `New_production_Data.csv` that came from production. The production data does **not** have labels, so our model will predict if these fresh customers are going to churn or not so they can be contacted for retention and offered a discount.

```python
# Load your production dataset
import pandas as pd
new_production_data = pd.read_csv('/content/New_production_Data.csv')
new_production_data.head()
```

The production dataset has the same columns as the training data but **without** the Churn target column: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges.

```python
new_predictions = predict_model(saved_final_best_model, data = new_production_data)
new_predictions.head()
```

---

## Case Study B - Predicting Diamonds Prices

> [!info] This is the **HOMEWORK** case study. It follows the same PyCaret workflow but applies it to a **regression** problem rather than classification.

### B Step 1 - Understanding The Business Problem

We will use the dataset from PyCaret's dataset repository. The data contains **6000 records** for training. Short descriptions of each column are as follows:

|Column|Description|
|---|---|
|**ID**|Uniquely identifies each observation (diamond)|
|**Carat Weight**|The weight of the diamond in metric carats. One carat is equal to 0.2 grams, roughly the same weight as a paperclip|
|**Cut**|One of five values indicating the cut of the diamond in order of desirability: Signature-Ideal, Ideal, Very Good, Good, Fair|
|**Color**|One of six values indicating the diamond's color in order of desirability: D, E, F (Colorless), G, H, I (Near-colorless)|
|**Clarity**|One of seven values: F (Flawless), IF (Internally Flawless), VVS1/VVS2 (Very, Very Slightly Included), VS1/VS2 (Very Slightly Included), SI1 (Slightly Included)|
|**Polish**|One of four values: ID (Ideal), EX (Excellent), VG (Very Good), G (Good)|
|**Symmetry**|One of four values: ID (Ideal), EX (Excellent), VG (Very Good), G (Good)|
|**Report**|One of two values "AGSL" or "GIA" indicating which grading agency reported the diamond qualities|
|**Price**|The amount in USD that the diamond is valued --- **Target Column**|

### B Step 2 - Data Loading

```python
from pycaret.datasets import get_data
dataset = get_data('diamond')
```

### B Step 3 - Data Understanding

```python
# check the dimensions of data
dataset.shape

# check data types
dataset.info()

# Investigate the portion of missing data values in each feature
dataset.isnull().sum()/len(dataset)*100
```

### B Step 4 - Data Preparation

In order to demonstrate the use of the `predict_model` function on unseen data, a sample of **600 records** has been withheld from the original dataset to be used for predictions. This should not be confused with a train/test split as this particular split is performed to simulate a real-life scenario.

```python
data = dataset.sample(frac=0.9, random_state=876)
data_unseen = dataset.drop(data.index)

data.reset_index(drop=True, inplace=True)
data_unseen.reset_index(drop=True, inplace=True)

print('Data for Modeling: ' + str(data.shape))
print('Unseen Data For Predictions: ' + str(data_unseen.shape))
```

### B Step 5 - Setting up PyCaret ML Pipeline

> [!note] For regression, we import from `pycaret.regression` instead of `pycaret.classification`.

```python
from pycaret.regression import *
s = setup(data = data, target = 'Price', session_id=123)
```

### B Step 6 - Building Candidate ML Regression Models

This function trains all models in the model library and scores them using k-fold cross-validation for metric evaluation. The output prints a scoring grid that shows average **MAE, MSE, RMSE, R2, RMSLE, and MAPE** across the folds (10 by default) along with the training time each model took.

```python
best = compare_models(sort='R2')
```

One line of code and we have trained and evaluated over **20 models** using cross-validation. The grid by default is sorted using **R2** (highest to lowest) which can be changed by passing the `sort` parameter. For example, `compare_models(sort = 'RMSE')` will sort the grid by RMSE (lower to higher since lower is better). If you want to change the fold parameter from the default value 10 to a different value then you can use the `fold` parameter. For example `compare_models(fold = 5)` will compare all models on 5 fold cross-validation. Reducing the number of folds will improve the training time. By default, `compare_models` returns the best performing model based on default sort order but can be used to return a list of top N models by using the `n_select` parameter.

There are **25 regressors** available in the model library of PyCaret. To see a complete list:

```python
models()
```

**Creating a K-Nearest Neighbours regression model:**

```python
knn = create_model('knn', n_neighbors=3, fold = 10)
print(knn)
```

**Creating a Multiple Linear Regression model:**

```python
lr = create_model('lr', fold = 10)
print(lr)
```

Notice that the Mean score of all models matches with the score printed in `compare_models`. This is because the metrics printed in the `compare_models` score grid are the **average scores across all CV folds**. Similar to `compare_models`, if you want to change the fold parameter from the default value of 10 to a different value then you can use the `fold` parameter in the `create_model` function. For Example: `create_model('dt', fold = 5)` to create a Decision Tree using 5 fold cross-validation.

### B Step 7 - Hyperparameter Tuning with Custom Parameter Grid

When a model is created using the `create_model` function it uses the **default hyperparameters** to train the model. In order to tune hyperparameters, the `tune_model` function is used. This function automatically tunes the hyperparameters of a model using **RandomGridSearch** on a pre-defined search space.

```python
tuned_knn = tune_model(knn)
print(tuned_knn)
```

**Using a custom search grid:**

```python
import numpy as np
custom_knn_grid = {'n_neighbors': (1,3,5,7,9), 'weights': ('uniform', 'distance')}
custom_tuned_knn = tune_model(knn, custom_grid = custom_knn_grid, fold=10, optimize = 'MAE')
print(custom_tuned_knn)
```

By default, `tune_model` optimizes **R2** but this can be changed using the `optimize` parameter. For example, `tune_model(dt, optimize = 'MAE')` will search for the hyperparameters of a Decision Tree Regressor that results in the lowest MAE instead of highest R2.

> [!tip] Metrics alone are not the only criteria you should consider when finalizing the best model for production. Other factors to consider include training time, the standard deviation of k-folds, etc.

### B Step 8 - Plot a Model

Before model finalization, the `plot_model` function can be used to analyze the performance across different aspects such as Residuals Plot, Prediction Error, Feature Importance, etc. This function takes a trained model object and returns a plot based on the test/hold-out set. There are over 10 plots available.

**Residual Plot:**

```python
plot_model(knn)
plot_model(tuned_knn)
```

**Prediction Error Plot:**

```python
plot_model(knn, plot = 'error')
plot_model(tuned_knn, plot = 'error')
```

Another way to analyze the performance of models is to use the `evaluate_model` function which displays a user interface for all of the available plots for a given model. It internally uses the `plot_model` function.

```python
evaluate_model(tuned_knn)
```

### B Step 9 - Predict on Test Sample

Before finalizing the model, it is advisable to perform one final check by predicting the test/hold-out set and reviewing the evaluation metrics. 30% (1621 samples) of the data has been separated out as a test/hold-out sample. All of the evaluation metrics we have seen above are cross-validated results based on the training set (70%) only.

```python
predict_model(tuned_knn)
```

The R2 on the test/hold-out set is **0.8266** compared to **0.8129** achieved on `tuned_knn` CV results. This is not a significant difference. If there is a large variation between the test/hold-out and CV results, then this would normally indicate over-fitting but could also be due to several other factors and would require further investigation.

### B Step 10 - Finalize Model for Deployment

The `finalize_model` function fits the model onto the **complete dataset** including the test/hold-out sample (30% in this case). The purpose of this function is to train the model on the complete dataset before it is deployed in production.

```python
final_knn = finalize_model(tuned_knn)
print(final_knn)
```

> [!danger] Warning Once the model is finalized using `finalize_model`, the entire dataset including the test/hold-out set is used for training. As such, if the model is used for predictions on the hold-out set after `finalize_model` is used, the information grid printed will be **misleading** as you are trying to predict on the same data that was used for modeling.

To demonstrate this point:

```python
predict_model(final_knn)
```

Notice how the R2 in the `final_knn` has increased to **0.9991** from **0.8266**, even though the model is the same. This is because the `final_knn` variable is trained on the complete dataset including the test/hold-out set.

### B Step 11 - Predict on Unseen Data

```python
unseen_predictions = predict_model(final_knn, data=data_unseen)
unseen_predictions.head()
```

The **Label** column is added onto the `data_unseen` set. The label is the predicted value using the `final_knn` model. If you want predictions to be rounded, you can use the `round` parameter inside `predict_model`. You can also check the metrics on this since you have an actual target column Price available. To do that we will use the `pycaret.utils` module.

### B Step 12 - Saving and Loading the Model

**Saving:**

```python
save_model(final_knn, 'Final knn Model 29052024')
```

**Loading:**

```python
saved_final_knn = load_model('Final knn Model 29052024')
```

Once the model is loaded in the environment, you can simply use it to predict any new data using the same `predict_model` function.

```python
new_prediction = predict_model(saved_final_knn, data=data_unseen)
new_prediction.head()
```

Notice that the results of `unseen_predictions` and `new_prediction` are **identical**.

---

## PyCaret Installation Troubleshooting

If PyCaret installation gives errors, you may try to install the latest version of it that is compatible with Colab:

```python
!pip install -U pip setuptools wheel

!pip install -U "git+https://github.com/pycaret/pycaret.git@master"
```

Then **Restart Colab session** [Runtime -> Restart Session].

Check if PyCaret installation is done now:

```python
import sys
print(sys.version)

from pycaret.classification import *
```

If no errors here, it means PyCaret is successfully installed. You can run the code in the tutorial notebook now.

---

> [!summary] Week 05 Key Concepts Summary
> 
> - **Decision Trees** are non-parametric, greedy, recursive supervised learning models that use impurity measures (Gini Index, Entropy) to determine optimal splits
> - **Pruning** (pre and post) is essential to prevent overfitting in decision trees
> - **Parameters** are learned during training; **Hyperparameters** are set before training to control the learning process
> - **PyCaret** provides a low-code automated ML pipeline: setup -> compare_models -> create_model -> tune_model -> evaluate_model -> finalize_model -> predict_model -> save_model
> - **Model selection** should consider business impact (dollar analysis) not just metrics
> - Always validate on a **held-out test set** before finalizing, and keep truly **unseen data** separate to simulate production
> - **finalize_model** retrains on the complete dataset --- never evaluate on the same data after finalizing