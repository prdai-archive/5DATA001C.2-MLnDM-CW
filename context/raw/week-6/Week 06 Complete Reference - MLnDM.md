## Table of Contents

- [[#Part 1 - Ensemble Learning]]
    - [[#Recap - Strong vs Weak Learners]]
    - [[#What is a Random Classifier]]
    - [[#What is Ensemble Learning]]
    - [[#Condorcets Jury Theorem]]
    - [[#Applying Condorcets Jury Theorem in ML]]
    - [[#Model Complexity and Bias-Variance Tradeoff]]
    - [[#The Source of a Classifiers Error]]
    - [[#Categories of Ensemble Learners]]
    - [[#The Choice of Weak Learners]]
    - [[#Methods of Combining Weak Learners]]
    - [[#1 - Bootstrap Aggregation BAGGING]]
        - [[#Why BAGGING Needs a Lot of Data]]
        - [[#Bootstrapping]]
        - [[#BAGGING Process]]
        - [[#BAGGING Prediction Aggregation]]
        - [[#BAGGING Ensemble Example - Random Forest]]
    - [[#2 - Boosting]]
        - [[#Boosting Sequential Training Advantage]]
        - [[#Boosting Sequential Training Process]]
        - [[#Boosting Prediction Aggregation]]
        - [[#Boosting Ensemble Example - AdaBoost]]
    - [[#3 - Stacking]]
        - [[#Stacking Example]]
        - [[#Stacking Steps]]
        - [[#Stacking with Cross Training]]
    - [[#Other Ensemble Learning Methods]]
    - [[#Advantages and Disadvantages of Ensemble Learning]]
- [[#Part 2 - Decision Tree Algorithms In-Depth]]
    - [[#What Is A Decision Tree Algorithm]]
    - [[#How Does The Decision Tree Algorithm Work]]
    - [[#Attribute Selection Measures ASM]]
        - [[#Information Gain]]
        - [[#Gain Ratio]]
        - [[#Gini Index]]
    - [[#Decision Tree Hyperparameters in Scikit-learn]]
- [[#Part 3 - Tutorial - Modelling With Decision Trees]]
    - [[#Tutorial Overview]]
    - [[#The Loan Approval Dataset]]
    - [[#Part 3A - Separating Data for Classification and Regression]]
    - [[#Part 3B - Decision Tree Classification of Loan Approval Status]]
        - [[#Loading the Classification Dataset]]
        - [[#Defining Inputs and Target]]
        - [[#Building a Fully Grown Decision Tree Classifier]]
        - [[#Saving Tree Graphs]]
        - [[#Building a Pruned Decision Tree Classifier]]
        - [[#Evaluating Classification Models]]
        - [[#Understanding Macro vs Weighted Average]]
        - [[#Hyperparameter Tuning with GridSearchCV]]
        - [[#Evaluating the Optimised Classifier]]
    - [[#Part 3C - Decision Tree Regression of Maximum Loan Amount (Homework)]]
        - [[#Loading the Regression Dataset]]
        - [[#Building a Fully Grown Regression Tree]]
        - [[#Building a Pruned Regression Tree]]
        - [[#Evaluating Regression Models]]
        - [[#Hyperparameter Tuning for Regression]]

---

# Part 1 - Ensemble Learning

---

## Recap - Strong vs Weak Learners

|Learner Type|Definition|Characteristics|Desirability|
|---|---|---|---|
|**Strong Learner**|A classifier for which the classification error can be made arbitrarily small|A model with a good bias-variance trade-off; a model that generalises on external data; a model with high test prediction accuracy; a model with small test prediction error|We are always looking for such models|
|**Weak Learner**|A classifier which is just better than random guessing|A model with high bias (underfit model)|We do not desire such models on their own|

> [!question] Quiz - Which classifier (model) is considered weak? A model with **high bias** --- an underfit model. A weak learner underfits the data because it is too simple to capture the underlying patterns.

> [!question] Quiz - Which classifier (model) is considered strong? All of the following describe a strong model: a model with small prediction error, a model with high prediction accuracy, a model that generalises on external data, and a model with a good bias-variance trade-off.

---

## What is a Random Classifier

A binary random classifier has a test accuracy of **50%**. More generally, for a K-class problem, a random classifier has an accuracy of **1/K** where K is the number of classes.

> [!question] Quiz - What is the test accuracy of a binary random classifier? **50%** --- A binary random classifier guesses between two classes at random, achieving 50% accuracy on average.

---

## What is Ensemble Learning

"Ensemble learning is a machine learning technique where **multiple models are combined** to solve the same problem."

"Ensemble learning utilizes the advantages of **multiple weak learners** (these are called base models or base learners) to **compensate each model's weakness**."

```mermaid
graph TD
    A["Training Data"] --> B["Weak Learner 1"]
    A --> C["Weak Learner 2"]
    A --> D["Weak Learner 3"]
    A --> E["Weak Learner N"]
    B --> F["Ensemble Learner<br/>(Combined Decision)"]
    C --> F
    D --> F
    E --> F
    F --> G["Final Prediction"]
```

---

## Condorcets Jury Theorem

Condorcet's jury theorem is a political science theorem about the relative probability of a given group of individuals arriving at a correct decision. The theorem was first expressed by the Marquis de Condorcet in his 1785 work.

Imagine that a group of people must select between two decisions (from which only one is correct).

- They vote **independently**, and the probability that they vote correctly is **p**
- The votes are combined by the **majority rule**
- Let **M** denote the probability that the majority vote is correct
- If **p > 0.5**, then **M approaches 1** if the number of votes goes to infinity
- This means that **the crowd is more clever than the individuals** under relatively weak assumptions
- Each individual must be correct with **p > 0.5** (better than random guessing) when making **independent decisions**

---

## Applying Condorcets Jury Theorem in ML

In Ensemble Learning, instead of creating one strong classifier, we create **many sets of weak classifiers**, and then we **combine their outputs** (decision) into one final decision.

According to Condorcet's theorem, we can expect that the ensemble model can attain an **error rate that is arbitrarily close to zero**.

We hope that creating a lot of weak classifiers is a **much easier task** than creating one independent strong classifier.

---

## Model Complexity and Bias-Variance Tradeoff

The relationship between model complexity, bias, and variance:

```mermaid
graph LR
    A["Very Simple Model<br/>(Underfit)"] --> B["Optimal Complexity<br/>(Good Fit)"]
    B --> C["Very Complex Model<br/>(Overfit)"]
```

|Model Type|Training Error|Testing Error|Bias|Variance|
|---|---|---|---|---|
|**Very Simple (Underfit)**|Very High|Very High|High Bias|Low Variance|
|**More Complex**|Lower Error|Lower Error|Lower Bias|Higher Variance|
|**Optimal Complexity (Good Fit)**|Low|Low|Optimal Bias-Variance Tradeoff|Optimal Bias-Variance Tradeoff|
|**Very Complex (Overfit)**|Very Low|Very High|Low Bias|High Variance|

---

## The Source of a Classifiers Error

Classifiers (models) can make errors (wrong predictions) based on two basic issues:

- **An error due to "Bias":** The classifier bias measures the **basic capacity of a learning approach to fit the task**. High bias means the model is too simple and underfits the data.
    
- **An error due to "Variance":** The classifier's variance measures the **extent to which different hypotheses trained using a learning approach will vary based on initial conditions, training set, etc.** High variance means the model is too sensitive to the specific training data and overfits.
    

---

## Categories of Ensemble Learners

Ensemble learning can be categorized into two types based on the choice of weak learners:

1. **Homogeneous ensembles** --- Use the same type of base learner (e.g., all decision trees). Examples: Bagging, Boosting.
2. **Heterogeneous ensembles** --- Use different types of base learners (e.g., DT + KNN + SVM). Example: Stacking.

---

## The Choice of Weak Learners

When combining base (weak) learners, the choice should be **coherent with the way we combine these learners**.

|Weak Learner Characteristics|Combination Goal|Method|
|---|---|---|
|**Low bias, high variance**|Reduce the **variance**|BAGGING|
|**High bias, low variance**|Reduce the **bias**|Boosting|

---

## Methods of Combining Weak Learners

There are three popular methods to combine weak learners into ensemble learners:

|Method|Learner Type|Focus|Training|
|---|---|---|---|
|**BAGGING**|Homogeneous (same algorithms)|Reducing **variance**|Parallel (independent)|
|**Boosting**|Homogeneous (same algorithms)|Reducing **bias**|Sequential (dependent)|
|**Stacking**|Heterogeneous (different algorithms)|Combining strengths|Multi-level|

Different methods of combining weak learners mean different sequences of training the learners and different methods of combining their independent decisions. For example, given 6 learners making individual predictions (e.g., N, N, Y, Y, N, N, N), the combined decision would be determined by the combination method (in this case, majority vote yields N).

---

## 1 - Bootstrap Aggregation BAGGING

The BAGGING method aims to produce an ensemble model that has **less variance** than its individual weak models.

1. Train many **homogeneous** (same base learner) weak learners (models) with **high variance** and focus on **reducing the variance**
2. Combine (Aggregate) their decisions by some **"averaging" process**

> [!question] Quiz - A fully grown Decision Tree is likely to be an example of a model with... **High Variance** --- A fully grown decision tree overfits the training data, leading to high variance. It memorises the training data and creates complex decision boundaries that don't generalise well.

### Why BAGGING Needs a Lot of Data

To build so many weak learners means we need a lot of data to train them individually. Data is scarce. Where or how can we get so much data to train them?

The answer: Use a method called **bootstrapping**.

### Bootstrapping

**Bootstrapping** is a method of extracting sample datasets from the original dataset **with replacement**.

To create a bootstrap dataset, we **randomly select samples** from the initial data; assuming that the size of bootstrapped datasets are the **same size** as the initial dataset.

Key characteristics:

- Samples are drawn **with replacement**, meaning the same instance can appear multiple times in a single bootstrap dataset
- Some instances from the original dataset will be **randomly duplicated** in each bootstrap set
- Some instances will be **left out** of each bootstrap set
- This process is repeated until we create a bootstrapped dataset for **every weak learner**

### BAGGING Process

```mermaid
flowchart TD
    A["Original Dataset"] --> B["Bootstrap Set 1<br/>(random sample with replacement)"]
    A --> C["Bootstrap Set 2<br/>(random sample with replacement)"]
    A --> D["Bootstrap Set 3<br/>(random sample with replacement)"]
    B --> E["Train Model 1"]
    C --> F["Train Model 2"]
    D --> G["Train Model 3"]
    E --> H["Aggregate Predictions"]
    F --> H
    G --> H
    H --> I["Final Ensemble Prediction"]
```

Note that in BAGGING, all models are trained **in parallel** (independently of each other).

### BAGGING Prediction Aggregation

There are different aggregation strategies depending on the problem type:

**For a Regression Problem:** The output of individual models can be literally **averaged** to obtain the output of the ensemble model.

$$\hat{y}_{ensemble} = \frac{1}{N} \sum_{i=1}^{N} \hat{y}_i$$

**For a Classification Problem --- Hard Voting:** The classification prediction by each weak model can be seen as a **vote**. The class that receives the **majority votes** is returned by the ensemble model.

**For a Classification Problem --- Soft Voting:** We can also consider the **probabilities** of each class predicted by all the models, then **average these probabilities** and keep the class with the **highest average probability**.

### BAGGING Ensemble Example - Random Forest

**Random Forest:** In this algorithm, multiple **deep decision trees** with high variance are trained on bootstrapped datasets, and then combined to produce an ensemble model with **low variance**.

Random Forests: not only randomly selects subsets of **instances** from the initial dataset but also selects random subsets of **features** for training the weak learners.

```mermaid
flowchart TD
    A["Original Dataset"] -->|"Bootstrap + Random Feature Selection"| B["Deep DT 1<br/>(High Variance)"]
    A -->|"Bootstrap + Random Feature Selection"| C["Deep DT 2<br/>(High Variance)"]
    A -->|"Bootstrap + Random Feature Selection"| D["Deep DT 3<br/>(High Variance)"]
    A -->|"Bootstrap + Random Feature Selection"| E["Deep DT N<br/>(High Variance)"]
    B --> F["Aggregate<br/>(Voting/Averaging)"]
    C --> F
    D --> F
    E --> F
    F --> G["Random Forest<br/>(Low Variance)"]
```

> [!question] Quiz - Random Forests is an ensemble classifier designed to have a reduced __________ as compared to its individual base learners **Variance** --- Random Forest reduces variance through bagging (bootstrap aggregation) of multiple high-variance decision trees.

---

## 2 - Boosting

Unlike BAGGING, the Boosting method aims to produce an ensemble model that has **less Bias** than its individual weak models.

1. Train many **homogeneous** (same base learner) weak learners (models) with **high bias** and focus on **reducing the bias**
2. While in BAGGING the models are trained in **parallel** (independently), Boosting trains the models **sequentially**
3. In boosting, the training of one model at a given step **depends on the trained model on the previous step**

```mermaid
flowchart LR
    subgraph BAGGING ["BAGGING (Parallel)"]
        direction TB
        B1["Train Model 1"]
        B2["Train Model 2"]
        B3["Train Model 3"]
    end
    subgraph BOOSTING ["BOOSTING (Sequential)"]
        direction LR
        S1["Train Model 1"] --> S2["Train Model 2"] --> S3["Train Model 3"]
    end
```

> [!question] Quiz - A Decision Stump is likely to be an example of a model with... **High Bias** --- A decision stump is a one-level decision tree (weak learner) that underfits the data, leading to high bias and low variance.

### Boosting Sequential Training Advantage

A) Each model in the training sequence gives **more importance (attention)** to the samples in the dataset that were **poorly handled (predicted)** by the previous model.

B) This makes each model focus its efforts on learning the **most difficult samples to predict**.

### Boosting Sequential Training Process

```mermaid
flowchart LR
    A["Original Dataset"] -->|Train| B["Model 1"]
    B -->|"Update dataset<br/>(increase weight of<br/>misclassified samples)"| C["Updated Dataset 1"]
    C -->|Train| D["Model 2"]
    D -->|"Update dataset<br/>(increase weight of<br/>misclassified samples)"| E["Updated Dataset 2"]
    E -->|Train| F["Model 3"]
    F -->|"..."| G["Repeat until<br/>criteria is met"]
```

The process is repeated until a criteria is met (i.e. reaching the total number of weak learners to train).

### Boosting Prediction Aggregation

There are several ways to aggregate the multiple models in boosting. The **weighted sum** of the weak learners is a popular method. Models that perform better on the training data receive **higher weights** in the final aggregation.

### Boosting Ensemble Example - AdaBoost

**Adaptive Boosting (AdaBoost):** In this algorithm, multiple **single-level decision trees (stumps)** with high bias are trained on boosted datasets, and then aggregated to produce an ensemble model with **low bias**.

Other popular boosting algorithms include **Gradient Boosting** and **XGBoost**.

```mermaid
flowchart TD
    A["Original Dataset"] -->|Train| B["Stump 1<br/>(High Bias)"]
    B -->|"Update weights<br/>(misclassified get more weight)"| C["Train Stump 2<br/>(High Bias)"]
    C -->|"Update weights"| D["Train Stump 3<br/>(High Bias)"]
    D -->|"..."| E["Train Stump N<br/>(High Bias)"]
    B --> F["Weighted Sum"]
    C --> F
    D --> F
    E --> F
    F --> G["AdaBoost Ensemble<br/>(Low Bias)"]
```

> [!question] Quiz - AdaBoost is an ensemble classifier designed to have a reduced __________ as compared to its individual base learners **Bias** --- AdaBoost reduces bias by sequentially training stumps that focus on the hardest-to-classify samples, building a strong learner from many weak high-bias learners.

---

## 3 - Stacking

Unlike BAGGING and Boosting methods, stacking combines **heterogeneous** weak learners. Stacking combines the base models using a **meta-model**. BAGGING and Boosting use an averaging process.

To build a stacking model we need:

- The **base algorithms** for weak learners
- The **meta-model** to combine the weak learners

### Stacking Example

For a classification problem, we can select three weak base learners: Decision Tree (DT), K Nearest Neighbours (KNN), and Support Vector Machine (SVM).

For a meta-model, we can use an Artificial Neural Network (ANN) to take the outputs of the three weak learners as inputs. The meta-model will learn to return the final prediction based on the three models.

```mermaid
flowchart TD
    A["Input Data"] --> B["DT Base-Learner"]
    A --> C["KNN Base-Learner"]
    A --> D["SVM Base-Learner"]
    B -->|"DT Output"| E["Meta-Learner<br/>(e.g. ANN)"]
    C -->|"KNN Output"| E
    D -->|"SVM Output"| E
    E --> F["Final Classification Output"]

    subgraph Weak_Learners ["Weak Learners (Level 1)"]
        B
        C
        D
    end
    subgraph Meta ["Meta-Learner (Level 2)"]
        E
    end
```

### Stacking Steps

```mermaid
flowchart TD
    A["Training Data"] -->|Split| B["Fold 1: Train Base Learners"]
    A -->|Split| C["Fold 2: Generate Meta-Features"]
    B --> D["Train KNN"]
    B --> E["Train SVM"]
    B --> F["Train DT"]
    D -->|"Test on Fold 2"| G["KNN Predictions"]
    E -->|"Test on Fold 2"| H["SVM Predictions"]
    F -->|"Test on Fold 2"| I["DT Predictions"]
    G --> J["Train Meta-Learner<br/>on Base Learner Outputs"]
    H --> J
    I --> J
    J --> K["Ensemble Learner"]
```

### Stacking with Cross Training

Instead of splitting the data into 2 folds, you may also use **K-Fold Cross Training** (similar to K-Fold CV but without validation).

In K-fold Cross Training, **K - 1 folds** are used to train the (weak) base learners and the **remaining fold** is used to train the meta-learner. The process is repeated iteratively.

Incorporating Validation in the process of tuning the meta-learner produces another type of ensemble learning similar to stacking, known as **Blending**.

---

## Other Ensemble Learning Methods

In addition to the three advanced methods above, there are other basic ensemble methods:

**Max Voting:** For a classification problem, multiple models can be used to make predictions for individual data points (instances). Each prediction from every model is taken as a 'vote'. The final prediction will be determined by the majority of models. Another variation of this technique is the **weighted voting** ensemble technique, where based on the predictions of each model, the corresponding weights are assigned to that model.

**Averaging:** For a regression problem, multiple models can be used to make predictions for individual data points (instances). The average of predictions from all the models is taken and used to make the final prediction. Another variation of this technique is the **weighted average** ensemble technique, where based on the prediction of each model, the corresponding weights are assigned to that model.

---

## Advantages and Disadvantages of Ensemble Learning

|Advantages|Disadvantages|
|---|---|
|Improved prediction accuracy over single models|Increased computational cost and training time|
|Reduced overfitting (especially bagging)|Reduced model interpretability ("black box")|
|Reduced underfitting (especially boosting)|More complex to implement and tune|
|More robust and stable predictions|Requires more memory and storage|
|Can capture complex patterns in data|Risk of overfitting if not properly regularised (especially boosting)|

---

# Part 2 - Decision Tree Algorithms In-Depth

---

## What Is A Decision Tree Algorithm

A decision tree is a flowchart-like tree structure where an **internal node** represents a feature (or attribute), the **branch** represents a decision rule, and each **leaf node** represents the outcome.

The topmost node in a decision tree is known as the **root node**. It learns to partition on the basis of the attribute value. It partitions the tree in a recursive manner called **recursive partitioning**. This flowchart-like structure helps you make decisions. Its visualisation is like a flowchart diagram, which easily mimics human-level thinking. That is why decision trees are easy to understand and interpret.

```mermaid
graph TD
    A["Root Node<br/>(Best Feature)"] -->|"Decision Rule 1"| B["Internal Node<br/>(Next Best Feature)"]
    A -->|"Decision Rule 2"| C["Leaf Node<br/>(Outcome)"]
    B -->|"Decision Rule 3"| D["Leaf Node<br/>(Outcome)"]
    B -->|"Decision Rule 4"| E["Leaf Node<br/>(Outcome)"]
```

A Decision Tree is a **white box** type of ML algorithm. It shares internal decision-making logic, which is unavailable in **black-box** algorithms such as Artificial Neural Networks (discussed in later tutorials). Its training time is faster compared to the neural network algorithm. The time complexity of decision trees is a function of the number of records and the number of attributes in the given data. Decision trees can handle high-dimensional data with good accuracy.

---

## How Does The Decision Tree Algorithm Work

The basic idea behind any decision tree algorithm is as follows:

1. Select the **best attribute** to split the instances using **Attribute Selection Measures (ASM)**
2. Make that attribute (feature) a **decision node** and break the dataset into **smaller subsets**
3. Start tree building by **repeating this process recursively** for each child until one of the conditions will match:
    - All the tuples belong to the same attribute value
    - There are no more remaining attributes
    - There are no more instances

```mermaid
flowchart TD
    A["Training Data"] --> B["Select Best Attribute<br/>using ASM"]
    B --> C["Create Decision Node"]
    C --> D["Split Dataset<br/>into Subsets"]
    D --> E{"Stopping<br/>Condition Met?"}
    E -->|"No"| B
    E -->|"Yes"| F["Create Leaf Node"]
    F --> G["Trained Decision Tree"]
    G --> H["New Test Data"] --> I["Traverse Tree"] --> J["Prediction"]
```

---

## Attribute Selection Measures ASM

Attribute selection measure is a **heuristic** for selecting the splitting criterion that partitions data into the best possible manner. It is also known as **splitting rules** because it helps us to determine breakpoints for tuples on a given node. ASM provides a **rank** to each feature (or attribute) by explaining the given dataset. The best score attribute will be selected as a splitting attribute. In the case of a continuous-valued attribute, split points for branches also need to be defined.

The most popular selection measures are **Information Gain**, **Gain Ratio**, and **Gini Index**.

### Information Gain

Shannon invented the concept of **entropy**, which measures the impurity of the input set. In physics and mathematics, entropy is referred to as the randomness or the impurity in the system. In information theory, it refers to the impurity in a group of examples.

**Information gain** is the **decrease in entropy**. Information gain computes the difference between entropy before the split and average entropy after the split of the dataset based on given attribute values. The attribute A with the **highest information gain**, Gain(A), is chosen as the splitting attribute at node N.

$$Information\ Gain(A) = Entropy(before\ split) - Entropy(after\ split)$$

### Gain Ratio

Information gain is **biased** for the attribute with many outcomes. It means it prefers the attribute with a large number of distinct values. For instance, consider an attribute with a unique identifier, such as `client_ID`, that has zero info(D) because of the pure partitioning --- this maximises the information gain and creates **useless partitioning**.

**C4.5**, an improvement of ID3, uses an extension to information gain known as the **gain ratio**. The gain ratio handles the issue of bias by **normalising the information gain** using Split Info.

$$Gain\ Ratio(A) = \frac{Information\ Gain(A)}{Split\ Info(A)}$$

### Gini Index

Another decision tree algorithm, **CART** (Classification and Regression Tree), uses the Gini method to create split points. The Gini Index considers a **binary split** for each attribute. You can compute a **weighted sum of the impurity** of each partition. If a binary split on attribute A partitions data D into D1 and D2, the Gini index of D is computed.

In the case of a **discrete-valued attribute**, the subset that gives the **minimum gini index** for that chosen is selected as a splitting attribute. In the case of **continuous-valued attributes**, the strategy is to select each pair of adjacent values as a possible split-point and the point with a **smaller gini index** is chosen as the splitting point. The attribute with a **minimum Gini index** is chosen as the splitting attribute.

---

## Decision Tree Hyperparameters in Scikit-learn

Decision trees can be optimised with the hyperparameter tuning function, **GridSearchCV**. Some of the hyperparameters which you could search are:

|Hyperparameter|Type|Default|Description|
|---|---|---|---|
|`criterion`|string|`"gini"`|Attribute selection measure. Supported: `"gini"` for Gini index, `"entropy"` for information gain, `"log_loss"`|
|`splitter`|string|`"best"`|Split strategy. `"best"` chooses the best split, `"random"` chooses the best random split|
|`max_depth`|int or None|None|Maximum depth of the tree. If None, nodes are expanded until all leaves contain less than `min_samples_split` samples. Higher value causes **overfitting**, lower value causes **underfitting**|
|`min_samples_split`|int|2|Minimum number of samples required to split an **internal node**|
|`min_samples_leaf`|int|1|Minimum number of samples required to be at a **leaf node**|

> [!important] Interaction Between min_samples_split and min_samples_leaf If `min_samples_split = 5`, and there are 7 samples at an internal decision node, then the split is allowed. But if the split results in two leaves, one with 1 sample and another with 6 samples, and `min_samples_leaf = 2`, then the split **won't be allowed** (even if the internal node has 7 samples) because one of the resulting leaves will have less than the minimum number of samples required to be at a leaf node.

In Scikit-learn, optimisation of the decision tree classifier is performed by only **pre-pruning**. The maximum depth of the tree can be used as a control variable for pre-pruning. Other than pre-pruning parameters, you can also try other attribute selection measures such as entropy.

---

# Part 3 - Tutorial - Modelling With Decision Trees

---

## Tutorial Overview

In this tutorial, we learn Decision Tree Classification, attribute selection measures, and how to build and optimise Decision Tree Classifiers using the Python Scikit-learn package. The topics covered are:

- Decision Tree Algorithm
- How does the Decision Tree algorithm work?
- Attribute Selection Measures: Information Gain, Gain Ratio, Gini index, etc.
- Visualising Decision Trees
- Optimising Decision Tree Performance
- Classifier Building in Scikit-learn
- Pros and Cons

---

## The Loan Approval Dataset

As a bank manager (finance provider), you must identify risky loan applications to achieve a lower loan default rate. This process of classifying customers into a group of approved and declined customers or safe or risky loan applications is known as a **classification problem**.

Classification is a two-step process: the **learning step** and the **prediction step**. In the learning step, the model is developed based on the training data. In the prediction step, the model predicts the response to a given test data. Decision Tree is one of the easiest and most popular classification algorithms to understand and interpret. It can be utilised for both classification and regression problems.

The dataset is a collection of financial records and associated information used to determine individuals' eligibility to obtain loans from a lending institution. It includes various factors such as income, employment status, loan term, loan amount, etc. This dataset is commonly used in machine learning and data analysis to develop models and algorithms that predict the loan approval and declines based on the given features.

> [!warning] This is a demo subset. Do NOT use for your Coursework.

The dataset contains 19,625 records and 7 columns:

|Column|Description|
|---|---|
|`income`|Applicant's income|
|`employment_length`|Length of employment|
|`loan_amount`|Requested loan amount|
|`loan_interest_rate`|Interest rate on the loan|
|`credit_history_length`|Length of credit history|
|`max_allowed_loan`|Maximum allowed loan amount (regression target)|
|`loan_approval_status`|Loan approval: 0 = Approved, 1 = Declined (classification target)|

To maximise the bank's returns and mitigate risk, the bank can also estimate the **maximum allowed loan amount** for those who are **approved for a loan**; this practice is to maximise lending and minimise risks. There are ethical concerns about such practices, of course, around several factors like affordability.

We have two modelling problems:

1. **Classification:** Predict `loan_approval_status` (approve {0} or decline {1})
2. **Regression:** Predict `max_allowed_loan` for approved applicants only

---

## Part 3A - Separating Data for Classification and Regression

**1) Import all required Python libraries:**

```python
# To manipulate your data, load the following two libraries
import pandas as pd
import numpy as np

# To transform your features into new values
from sklearn import preprocessing

# Import train_test_split function
from sklearn.model_selection import train_test_split

# To construct and plot decision trees
from sklearn import tree
from matplotlib import pyplot as plt

# Import Decision Tree Classifier to predict loan approval status
from sklearn.tree import DecisionTreeClassifier

# Import Decision Tree Regressor to predict maximum loan amount
from sklearn.tree import DecisionTreeRegressor

# To optimise the Decision Tree model's hyperparameters
from sklearn.model_selection import GridSearchCV

# Import scikit-learn metrics module for classification and regression performance metrics
from sklearn import metrics

# To create and plot the confusion matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# To produce the classification metrics report
from sklearn.metrics import classification_report

# To create, calculate and plot the RoC curve
from sklearn.metrics import RocCurveDisplay
```

**2) Load the prepared dataset and explore basic stats:**

```python
# Load your prepared dataset as df
df = pd.read_csv('/content/Loan_approval_demo_data.csv')
df.describe(include="all").transpose()
```

Observe that you have **two target variables**, one will be used for classification and the other will be used for regression with decision trees. The scientific notation is making it hard to read the actual values. So, change pandas options to present the values without any decimal points:

```python
# Suppress scientific notation by setting float_format
pd.options.display.float_format = '{:.0f}'.format
```

**3) Separate the classification dataset by removing the regression target:**

```python
# Keep the target for classification and drop only the regression target max_allowed_loan
df.drop('max_allowed_loan', axis=1, inplace=True)
df.head()
```

**4) Save the classification dataset:**

```python
# Save your classification dataset under the name loan_approval_status_data
df.to_csv(r'/content/loan_approval_status_data.csv', index=False)
```

**5) Download the classification dataset from the Colab environment.**

**6) Load the full prepared dataset again for the regression set:**

```python
# Load your fully prepared dataset as df2
df2 = pd.read_csv('/content/Loan_approval_demo_data.csv')
df2.shape
# Output: (19625, 7)
```

**7) Filter only approved applicants for regression modelling:**

To model the `max_allowed_loan` for the approved loan applicants {0}, we need to drop all the declined applicants {1} from the prepared original dataset. Therefore, we apply a filter to the classification target variable `loan_approval_status`: {0, 1} to only keep status 0.

```python
# Filter approved applicants (loan_approval_status for status = 0)
approved_loan_applicants = df2[(df2.loan_approval_status < 1)]

# Check the basic stats to observe only approved applicants remain
approved_loan_applicants.describe().transpose()
```

**8) Drop the now useless loan_approval_status variable:**

```python
# Drop the loan_approval_status variable from the data frame
approved_loan_applicants.drop('loan_approval_status', axis=1, inplace=True)
approved_loan_applicants.head()
```

**9) Save the regression dataset:**

```python
approved_loan_applicants.to_csv(r'/content/loan_max_amount_data.csv', index=False)
```

**10) Ensure you downloaded all dataset files:**

- `Loan_approval_demo_data.csv` --- The clean full dataset
- `loan_approval_status_data.csv` --- For classification modelling
- `loan_max_amount_data.csv` --- For regression modelling

```mermaid
flowchart TD
    A["Full Prepared Dataset<br/>19625 x 7<br/>Loan_approval_demo_data.csv"] -->|"Drop max_allowed_loan"| B["Classification Dataset<br/>19625 x 6<br/>loan_approval_status_data.csv<br/>Target: loan_approval_status"]
    A -->|"Filter status=0<br/>Drop loan_approval_status"| C["Regression Dataset<br/>(approved only) x 6<br/>loan_max_amount_data.csv<br/>Target: max_allowed_loan"]
```

---

## Part 3B - Decision Tree Classification of Loan Approval Status

### Loading the Classification Dataset

```python
df_loan_status = pd.read_csv('/content/loan_approval_status_data.csv')
df_loan_status.head()
```

### Defining Inputs and Target

```python
# The inputs are all the variables in the data assigned to X except the target, hence dropped
X = df_loan_status.drop(['loan_approval_status'], axis=1)

# The target output is assigned to y
y = df_loan_status['loan_approval_status']

# Split the dataset in 80% Training and 20% Test with class stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     random_state=43, stratify=y)
```

> [!note] The `stratify=y` parameter ensures that the class distribution in the target variable is maintained in both the training and test sets.

### Building a Fully Grown Decision Tree Classifier

```python
# Build a fully grown decision tree clf
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# To make predictions on the test set, use the predict method:
y_pred_clf = clf.predict(X_test)

# You can size your plot then plot the fully grown classification tree
Unpruned_Tree_figure = plt.figure(figsize=(200,200))
DT_Graph = tree.plot_tree(clf, feature_names=list(X_train.columns),
                          class_names = ['0','1'], filled=True)
```

As you can see, the fully grown tree is very complex to follow its rules and decisions to conclude the final outcome; this is known as a **model interpretability problem**.

```python
# To find the full depth of the decision tree
print(clf.tree_.max_depth)
# Output: 28
```

### Saving Tree Graphs

You can save your tree graph as a `.png` image, or for high resolution, you can save the tree images as a vector image `.svg`. Vector images can be scaled up or down without losing any of its resolution. They may require sophisticated software to access them, such as Adobe packages.

```python
# To save the DT graph
Unpruned_Tree_figure.savefig("fully_grown_decistion_tree.svg")
```

### Building a Pruned Decision Tree Classifier

```python
# Create Decision Tree classifier object
clf_pruned = DecisionTreeClassifier(max_depth = 4)

# Train Decision Tree Classifier
clf_pruned = clf_pruned.fit(X_train, y_train)

# Predict the response for test dataset
y_pred_clf_pruned = clf_pruned.predict(X_test)

# You can size your plot then plot the pruned classification tree
pruned_Tree_figure = plt.figure(figsize=(200,200))
DT_Graph = tree.plot_tree(clf_pruned, feature_names=list(X_train.columns),
                          class_names = ['0','1'], filled=True)

# To save the pruned DT graph
pruned_Tree_figure.savefig("pruned_decistion_tree.png")
```

### Evaluating Classification Models

**Fully Grown Tree Evaluation:**

```python
# Construct and plot the confusion matrix for the fully-grown tree (clf model)
clf_cm_test = confusion_matrix(y_test, y_pred_clf, labels=clf.classes_)
disp = ConfusionMatrixDisplay(clf_cm_test, display_labels=clf.classes_)
disp.plot(values_format = '.0f')  # value_format = .0f expands the scientific notation

# Produce the classification report for the fully-grown tree (clf model)
print("clf fully grown tree report \n", classification_report(y_test, y_pred_clf))

# Plot the ROC curve for the fully-grown tree
clf_Roc = RocCurveDisplay.from_estimator(clf, X_test, y_test)
```

**Pruned Tree Evaluation:**

```python
# Construct and plot the confusion matrix for the pruned tree (clf_pruned model)
clf_pruned_cm_test = confusion_matrix(y_test, y_pred_clf_pruned, labels=clf_pruned.classes_)
disp = ConfusionMatrixDisplay(clf_pruned_cm_test, display_labels=clf_pruned.classes_)
disp.plot(values_format = '.0f')

# Produce the classification report for the pruned tree (clf_pruned model)
print("clf_pruned tree report \n", classification_report(y_test, y_pred_clf_pruned))

# Plot the ROC curve for the pruned tree
clf_pruned_Roc = RocCurveDisplay.from_estimator(clf_pruned, X_test, y_test)
```

The decision tree has the same accuracy after pruning but with higher recall; however, this higher recall is due to improvement identifying more Approved and Declined Loan applications correctly.

### Understanding Macro vs Weighted Average

There is a difference between the **macro average** (the arithmetic average) and the **weighted average**. The weighted average takes into account the **number of instances per class** (support).

**Macro average for recall:**

$$Macro\ average\ for\ recall = \frac{Recall\ (Class\ 0) + Recall\ (Class\ 1)}{2} = \frac{0.95 + 0.87}{2} = 0.91$$

**Weighted average for recall:**

$$Weighted\ average\ for\ recall = \frac{Class\ 0\ support}{Total\ Support} \times Recall\ (Class\ 0) + \frac{Class\ 1\ support}{Total\ Support} \times Recall\ (Class\ 1)$$

$$Weighted\ average\ for\ recall = \frac{2950}{3925} \times 0.95 + \frac{975}{3925} \times 0.87 = 0.93$$

> [!tip] The weighted average is more representative when classes are **imbalanced**, as it accounts for the number of instances in each class.

### Hyperparameter Tuning with GridSearchCV

You can perform hyperparameter tuning on the fully grown tree with **GridSearchCV** to find out the best combinations of hyperparameter values for the tree, including the splitting criterion, the maximum depth, and the splitter.

```python
# Create new a Decision Tree model
clf = DecisionTreeClassifier()

# Create a dictionary of all values we want to test
param_grid = {'max_depth': np.arange(1, 24), 'criterion': ['gini', 'entropy', 'log_loss']}

# Use GridSearchCV to test all values
clf_gscv = GridSearchCV(clf, param_grid, cv=5, scoring = 'f1')

# Fit model to data
clf_gscv.fit(X_train, y_train)

# Display the best parameters from the hyperparameter tuning process
clf_gscv.best_params_
# Output: {'criterion': 'entropy', 'max_depth': 7}
```

> [!question] Why did we choose to optimise the model to achieve the best f1 score? The **F1 score** is the harmonic mean of precision and recall. It is particularly useful when dealing with **imbalanced classes** or when both false positives and false negatives carry significant costs. In loan approval, we want to balance correctly identifying risky applicants (recall) with not incorrectly declining good applicants (precision).

### Evaluating the Optimised Classifier

```python
# Predict the response for test dataset
y_pred_clf_gscv = clf_gscv.predict(X_test)

# Print the new classification report
print(classification_report(y_test, y_pred_clf_gscv))

# Construct and plot the confusion matrix
clf_gscv_cm = confusion_matrix(y_test, y_pred_clf_gscv, labels=clf_gscv.classes_)
disp = ConfusionMatrixDisplay(clf_gscv_cm, display_labels=clf_gscv.classes_)
disp.plot(values_format = '.0f')

# Plot the ROC curve
clf_gscv_Roc = RocCurveDisplay.from_estimator(clf_gscv, X_test, y_test)
```

> [!question] Which model do you prefer, the fully grown DT model or the optimal DT model? Why? Consider factors like: accuracy, recall, precision, F1-score, model interpretability, computational cost, and generalisation ability. The optimal DT model typically offers better generalisation and interpretability while maintaining comparable or better performance metrics.

To recreate the model with the optimal hyperparameters and plot it:

```python
# Create Decision Tree classifier with best parameters
clf_optimal = DecisionTreeClassifier(max_depth=7, criterion='entropy')
clf_optimal.fit(X_train, y_train)

# Plot the optimised tree
optimal_Tree_figure = plt.figure(figsize=(200,200))
DT_Graph = tree.plot_tree(clf_optimal, feature_names=list(X_train.columns),
                          class_names=['0','1'], filled=True)
```

---

## Part 3C - Decision Tree Regression of Maximum Loan Amount (Homework)

A maximum loan amount, or loan limit, describes the total amount of money that an applicant is authorised to borrow. Maximum loan amounts are used for standard loans, credit cards, and line-of-credit accounts.

### Loading the Regression Dataset

```python
df_loan_max = pd.read_csv('/content/loan_max_amount_data.csv')
df_loan_max.head()
```

### Building a Fully Grown Regression Tree

```python
# Define inputs and target
X = df_loan_max.drop(['max_allowed_loan'], axis=1)
y = df_loan_max['max_allowed_loan']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1,
                                                     random_state=10)

# To train the algorithm use fit method
regressor = DecisionTreeRegressor()
regressor.fit(X_train, y_train)

# To make predictions on the test set, use the predict method:
y_pred = regressor.predict(X_test)

# Display the full tree depth
print("The full Regression Decision Tree Levels: ", regressor.tree_.max_depth)
```

### Building a Pruned Regression Tree

```python
# Limit the tree growth to 4 levels
pruned_regressor = DecisionTreeRegressor(max_depth=4)
pruned_regressor.fit(X_train, y_train)

# To make predictions on the test set, use the predict method:
y_pred_pruned = pruned_regressor.predict(X_test)

# Plot the regression DT
pruned_Tree_model = plt.figure(figsize=(50,50))
pruned_Tree_model_Graph = tree.plot_tree(pruned_regressor,
                                          feature_names=list(X_train.columns), filled=True)

# To save the DT graph as a png image
pruned_Tree_model.savefig("pruned_reg_decision_tree.png")
```

### Evaluating Regression Models

**Fully Grown Regression Tree Metrics:**

```python
# Calculating the regression metrics for the fully grown regression decision Tree
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
print('R2:', metrics.r2_score(y_test, y_pred))
```

**Pruned Regression Tree Metrics:**

```python
# Calculating the regression metrics for the pruned regression decision Tree
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred_pruned))
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred_pruned))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred_pruned)))
print('R2:', metrics.r2_score(y_test, y_pred_pruned))
```

> [!important] Observation By looking at the regression metrics after pruning, we observe a **large increase in the error** compared to the fully grown regression tree. This indicates a **loss of important information** as a result of **excessive tree pruning**. Using hyperparameter tuning with GridSearchCV will help estimate the best pruning hyperparameters.

### Hyperparameter Tuning for Regression

```python
# Create new a Decision Tree model
regressor_optimise = DecisionTreeRegressor()

# Create a dictionary of all values we want to test
param_grid = {'max_depth': np.arange(1, 22), 'criterion': ['squared_error'],
              'splitter': ['best', 'random']}

# Use gridsearch to test all values
regressor_gscv = GridSearchCV(regressor_optimise, param_grid, cv=5, scoring = 'r2')

# Fit model to data
regressor_gscv.fit(X_train, y_train)

# Get the best parameters
regressor_gscv.best_params_
```

Now, retrain the decision tree regressor with the new hyperparameters. Replace the `value` placeholders with the best parameters found:

```python
# Create Decision Tree regressor object with optimal hyperparameters
regressor_optimal = DecisionTreeRegressor(max_depth = value, criterion = 'value',
                                           splitter = 'value')

# Train Decision Tree Regressor
regressor_optimal = regressor_optimal.fit(X_train, y_train)

# Predict the response for test dataset
y_pred_regressor_optimal = regressor_optimal.predict(X_test)

# Print the new performance metrics
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred_regressor_optimal))
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred_regressor_optimal))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred_regressor_optimal)))
print('R2:', metrics.r2_score(y_test, y_pred_regressor_optimal))
```

---

> [!summary] Week 06 Key Concepts Summary
> 
> - **Weak learners** are models just better than random guessing (high bias); **strong learners** have low error and good generalisation
> - **Ensemble Learning** combines multiple weak learners to produce a strong learner, supported by **Condorcet's jury theorem**
> - **BAGGING** (e.g. Random Forest): trains homogeneous models in parallel on bootstrapped data, reduces **variance**
> - **Boosting** (e.g. AdaBoost, Gradient Boosting, XGBoost): trains homogeneous models sequentially, each focusing on previous errors, reduces **bias**
> - **Stacking**: combines heterogeneous models using a meta-learner
> - **Attribute Selection Measures**: Information Gain (biased towards many outcomes), Gain Ratio (normalised), Gini Index (binary splits)
> - In Scikit-learn, DT optimisation uses **pre-pruning** via hyperparameters like `max_depth`, `min_samples_split`, `min_samples_leaf`
> - **GridSearchCV** automates hyperparameter tuning by testing all combinations with cross-validation
> - Always compare **fully grown**, **manually pruned**, and **GridSearchCV-optimised** models
> - **Macro average** treats all classes equally; **weighted average** accounts for class support (imbalance)
> - Decision Trees can perform both **classification** (`DecisionTreeClassifier`) and **regression** (`DecisionTreeRegressor`)
