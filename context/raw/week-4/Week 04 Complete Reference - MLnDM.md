# Week 04 Complete Reference - MLnDM
## Table of Contents
- [[#1. Evaluating Machine Learning Models|1. Evaluating Machine Learning Models]]
- [[#2. Training and Testing Phases|2. Training and Testing Phases]]
- [[#3. Classification Performance Metrics|3. Classification Performance Metrics]]
    - [[#3.1 Confusion Matrix|3.1 Confusion Matrix]]
    - [[#3.2 Interpreting the Confusion Matrix (TP, FP, FN, TN)|3.2 Interpreting the Confusion Matrix]]
    - [[#3.3 Accuracy|3.3 Accuracy]]
    - [[#3.4 Recall (Sensitivity / True Positive Rate)|3.4 Recall]]
    - [[#3.5 Precision (Positive Predictive Value)|3.5 Precision]]
    - [[#3.6 F1-Score|3.6 F1-Score]]
    - [[#3.7 Specificity (True Negative Rate)|3.7 Specificity]]
    - [[#3.8 AUC-ROC|3.8 AUC-ROC]]
- [[#4. Regression Performance Metrics|4. Regression Performance Metrics]]
    - [[#4.1 Mean Squared Error (MSE)|4.1 MSE]]
    - [[#4.2 Root Mean Squared Error (RMSE)|4.2 RMSE]]
    - [[#4.3 Mean Absolute Error (MAE)|4.3 MAE]]
    - [[#4.4 R-Squared Coefficient of Determination|4.4 R-Squared]]
    - [[#4.5 Adjusted R-Squared|4.5 Adjusted R-Squared]]
- [[#5. k-Nearest Neighbours (kNN)|5. k-Nearest Neighbours (kNN)]]
    - [[#5.1 How kNN Works|5.1 How kNN Works]]
    - [[#5.2 Practical - Network Intrusion Detection with kNN|5.2 Practical - Network Intrusion Detection with kNN]]
- [[#6. Naive Bayes Classifier|6. Naive Bayes Classifier]]
    - [[#6.1 Types of Naive Bayes Classifiers|6.1 Types of Naive Bayes Classifiers]]
    - [[#6.2 Practical - Cancer Detection with Gaussian Naive Bayes|6.2 Practical - Cancer Detection with Gaussian NB]]
- [[#7. Hyperparameter Tuning with GridSearchCV|7. Hyperparameter Tuning with GridSearchCV]]

---

## 1. Evaluating Machine Learning Models

The evaluation steps come after the candidate model(s) is/are built (fitted).

You test the models and measure their performance on **unseen (test) data**, and use metrics to evaluate differences.

Having compared the difference between actual labels and predicted labels, if a difference is found, this is a **prediction error**. You can fine-tune the model to reduce the errors.

Or send it to the _deployment_ phase where end users can generate predictions on live data (production data).

The deployed model must be continuously **monitored and tested** on production data to make sure that it is adequate for the current reality. The performance metrics can be applied here too to track the possible degradation of the model and capture any harmful changes so that you can **re-train** it on new data.

**Machine learning performance metrics** help you quantify the performance of a machine learning model once it is already trained. The metrics values (measurements) give you an answer to the question, **"Is my model doing well (generalise well)?"**

There are quite a few metrics out there to evaluate ML models in different applications. Most of them can be put into two categories based on the types of predictions in ML models: **Classification or Regression performance metrics**.

---

## 2. Training and Testing Phases

### Classification Training

During classification training, you feed the algorithm with training data consisting of examples (instances), attributes (features), and labels (class values). The algorithm (e.g., Decision Tree, KNN, SVM) learns from this data and produces a trained **model** -- an intelligent entity with fitted parameters.

```mermaid
flowchart LR
    A[Training Data<br/>Examples + Attributes + Labels] --> B[Algorithm<br/>DT / KNN / SVM]
    B --> C[Trained Model<br/>With Fitted Parameters]
```

### Classification Testing

During the testing phase, the trained model receives **unseen test data** and generates predictions. These predictions are then compared to the actual labels to evaluate the model.

```mermaid
flowchart LR
    A[Test Data<br/>Examples + Attributes + Labels] --> B[Trained Model<br/>DT / KNN / SVM]
    B --> C[Prediction Results<br/>Actual vs Predicted]
    C --> D[Evaluation<br/>Performance Metrics]
```

|Test Instance|Actual Class Label|Predicted Class Label|Classification Error|
|---|---|---|---|
|IN-1|0|0|Match|
|IN-2|1|2|**Error**|
|IN-3|1|1|Match|
|IN-4|0|0|Match|
|IN-5|2|2|Match|
|IN-6|0|0|Match|
|IN-7|0|1|**Error**|

### Regression Training and Testing

In regression, the labels are continuous values ($y_1, y_2, \ldots, y_n$) rather than discrete classes. Algorithms such as Regression Trees and SVM Regressors are used. During testing, the error for each instance is calculated as:

$$\text{Error}_n = y_n - \hat{y}_n$$

where $y_n$ is the actual value and $\hat{y}_n$ is the predicted value.

---

## 3. Classification Performance Metrics

The popular classification metrics covered in this module are:

```mermaid
graph TD
    A[Classification Metrics] --> B[Confusion Matrix]
    A --> C[Accuracy]
    A --> D[Precision]
    A --> E[Recall]
    A --> F[F1-Score]
    A --> G[AUC-ROC]
    A --> H[Specificity]
```

---

### 3.1 Confusion Matrix

Many of the classification performance metrics are derived from a common table known as the **Confusion Matrix**, AKA **Error Matrix** or the **Match Matrix**.

If you are from the business domain, it is similar to a contingency table. If you are a statistician, it is similar to a cross tabulation.

The confusion matrix is a table that shows the **count of correct predictions and incorrect ones**. In other words, it shows the count of the correct classifications and **misclassifications** (errors). The counts are done per class.

> **The number of rows = The number of columns = The number of classes**

#### Building a Confusion Matrix -- Perfect Predictions (No Errors)

|Test Instance|Actual|Predicted|Error or Match|
|---|---|---|---|
|IN-1|0|0|Match|
|IN-2|1|1|Match|
|IN-3|1|1|Match|
|IN-4|0|0|Match|
|IN-5|2|2|Match|
|IN-6|0|0|Match|
|IN-7|0|0|Match|
|IN-8|0|0|Match|
|IN-9|1|1|Match|
|IN-10|2|2|Match|
|IN-11|1|1|Match|
|IN-12|2|2|Match|

Resulting Confusion Matrix (perfect model):

||Predicted Class 0|Predicted Class 1|Predicted Class 2|
|---|---|---|---|
|**Actual Class 0**|==5==|0|0|
|**Actual Class 1**|0|==4==|0|
|**Actual Class 2**|0|0|==3==|

All values lie on the diagonal -- this is a perfect classifier.

#### Building a Confusion Matrix -- With Errors

|Test Instance|Actual|Predicted|Error or Match|
|---|---|---|---|
|IN-1|0|0|Match|
|IN-2|1|2|**Error**|
|IN-3|1|1|Match|
|IN-4|0|1|**Error**|
|IN-5|2|2|Match|
|IN-6|0|0|Match|
|IN-7|0|2|**Error**|
|IN-8|0|0|Match|
|IN-9|1|2|**Error**|
|IN-10|2|0|**Error**|
|IN-11|1|0|**Error**|
|IN-12|2|2|Match|

Resulting Confusion Matrix:

||Predicted Class 0|Predicted Class 1|Predicted Class 2|
|---|---|---|---|
|**Actual Class 0** (5 members)|==3==|1|1|
|**Actual Class 1** (4 members)|1|==1==|2|
|**Actual Class 2** (3 members)|1|0|==2==|

- Predicted Class 0 members = 5
- Predicted Class 1 members = 2
- Predicted Class 2 members = 5

---

### 3.2 Interpreting the Confusion Matrix (TP, FP, FN, TN)

Using the confusion matrix above:

||Predicted Class 0|Predicted Class 1|Predicted Class 2|
|---|---|---|---|
|**Actual Class 0**|3|1|1|
|**Actual Class 1**|1|1|2|
|**Actual Class 2**|1|0|2|

#### True Positives (TP)

The count of correctly predicted instances in each class. The term "POSITIVE" often refers to the addition (+) of a predicted instance to your class of interest, while the term "True" indicates correct addition. These are the values on the **diagonal**.

- $TP(\text{Class 0}) = 3$
- $TP(\text{Class 1}) = 1$
- $TP(\text{Class 2}) = 2$

#### False Positives (FP)

The count of instances that actually do not belong to the class but were admitted (added '+') into the class of interest due to incorrect (FALSE) prediction. These are found by summing the **column** of the class of interest, **excluding the diagonal**.

- $FP(\text{Class 0}) = 1 + 1 = 2$
- $FP(\text{Class 1}) = 1 + 0 = 1$
- $FP(\text{Class 2}) = 1 + 2 = 3$

#### False Negatives (FN)

The count of instances that actually belong to the class but were omitted (Negated '-') from the class of interest due to incorrect (False) prediction. These are found by summing the **row** of the class of interest, **excluding the diagonal**.

- $FN(\text{Class 0}) = 1 + 1 = 2$
- $FN(\text{Class 1}) = 1 + 2 = 3$
- $FN(\text{Class 2}) = 1 + 0 = 1$

#### True Negatives (TN)

The count of correctly predicted instances not belonging to the class of interest (correctly negated from the class of interest). These are found by summing **all cells that are NOT in the row or column** of the class of interest.

- $TN(\text{Class 0}) = 1 + 2 + 0 + 2 = 5$
- $TN(\text{Class 1}) = 3 + 1 + 1 + 2 = 7$
- $TN(\text{Class 2}) = 3 + 1 + 1 + 1 = 6$

#### Binary Confusion Matrix Layout

For a 2-class problem, the confusion matrix simplifies to:

**When Class 0 is of interest:**

||Predicted Class 0|Predicted Class 1|
|---|---|---|
|**Actual Class 0**|TP|FN|
|**Actual Class 1**|FP|TN|

**When Class 1 is of interest:**

||Predicted Class 0|Predicted Class 1|
|---|---|---|
|**Actual Class 0**|TN|FP|
|**Actual Class 1**|FN|TP|

#### Multi-class Confusion Matrix -- The "Lock on Target" Trick

The more classes you have the more confusing it becomes, hence the name. The trick is to **lock on target** -- your class of interest. When you lock on a class:

- **TP** = the diagonal cell for that class
- **FP** = the rest of that class's **column** (other rows, same column)
- **FN** = the rest of that class's **row** (same row, other columns)
- **TN** = everything else (all cells not in that row or column)

```mermaid
graph TD
    subgraph "Lock on Class of Interest"
        A["TP = Diagonal cell of the class"]
        B["FP = Rest of the class column"]
        C["FN = Rest of the class row"]
        D["TN = All remaining cells"]
    end
```

---

### 3.3 Accuracy

**What does it show?** The portion of predictions our model got right from all predictions. It is the ratio of all TP predictions to the full count of instances.

$$Accuracy = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}} = \frac{TP + TN}{TP + TN + FP + FN}$$

**Why use it?** Being one of the most common classification metrics, accuracy is very easy to implement. It ranges from 0 to 100 percent or 0 to 1. If you deal with simple modeling cases, accuracy may be helpful.

**Any Caveat?** While being intuitive, the accuracy metric heavily relies on data specifics. It can be **misleading on imbalanced datasets**. For example, if 95% of data belongs to one class, a model that always predicts that class achieves 95% accuracy but is completely useless for the minority class.

---

### 3.4 Recall (Sensitivity / True Positive Rate)

**What does it show?** The Recall shows a proportion of correct positive predictions out of all actual positives a model could have made. It is also known as **Sensitivity**, **Hit-Rate** and **True Positive Rate**.

$$RECALL = \frac{\text{Number of correct positive predictions}}{\text{Total number of actual positives}} = \frac{TP}{TP + \textcolor{red}{FN}}$$

**Why use it?** In a diagnostic model, you want to find all sick people, so it is okay if the model diagnoses some healthy people as sick. They would probably be sent to take extra tests, which is annoying but not critical.

But it is much worse if the model diagnoses some sick people as healthy and sends them home with no treatment. The recall metric does the job here as it increases the number of people with illnesses being predicted correctly and receiving treatment.

> **High Recall = Fewer missed positives (fewer False Negatives)**

---

### 3.5 Precision (Positive Predictive Value)

**What does it show?** Precision shows what proportion out of all positive predictions was correct. Precision is also known as **Positive Predictive Value (PPV)**.

$$Precision = \frac{\text{Number of correct positive predictions}}{\text{Total number of all predictions}} = \frac{TP}{TP + \textcolor{red}{FP}}$$

**Why use it?** In a diagnostic model, the precision metric shows the model that incurs more costs related to additional tests being done. The higher the precision, the less FP are made.

The recall metric does better than precision in medical diagnosis cases as it increases the number of people with illnesses being predicted correctly and receiving their treatment.

> **High Precision = Fewer false alarms (fewer False Positives)**

---

### 3.6 F1-Score

**What does it show?** It shows the **harmonic mean** of Precision and Recall. The harmonic mean is a type of numerical average. It is calculated by dividing the number of observations, or entries in the series, by the reciprocal of each number in the series. The F1 Score tries to find the balance between precision and recall by calculating their harmonic mean. It is a measure of a test's accuracy where the highest possible value is 1. This indicates perfect precision and recall.

$$F1\ SCORE = \frac{2}{\frac{1}{Recall} + \frac{1}{Precision}} = \frac{2 \times Precision \times Recall}{Precision + Recall} = \frac{2TP}{2TP + \textcolor{red}{FP} + \textcolor{red}{FN}}$$

**Why use it?** To balance precision and recall, we can simply opt for the average of the results. While this can be a way, there is a decent chance of getting a false prediction accuracy. The F1 Score is a more intricate metric that allows you to get results closer to reality on imbalanced classification problems.

**Caveat:** High F1 means we likely have high precision and recall on a large portion of the decision (which is informative). With low F1, it is unclear what the problem is (low precision or low recall?), and whether the model suffers from FP or FN error.

---

### 3.7 Specificity (True Negative Rate)

**What does it show?** Specificity, AKA True Negative Rate, is the proportion of actual negatives that the model has correctly identified as such out of all negatives. The True Negative Rate (TNR) is calculated as all True Negatives divided by the sum of True Negatives and False Positives in the dataset.

$$Specificity = \frac{\text{Number of correct negative predictions}}{\text{Total number of actual negatives}} = \frac{TN}{TN + \textcolor{red}{FP}}$$

**Why use it?** Specificity should be your metric of choice if you must cover all true negatives and you cannot tolerate any false positives in the result.

Say, you are making a homicide (murder) detection model based on fingerprints, in which all people whose fingerprint matches those on the murder weapon has been flagged as (positive) will immediately go to jail. Of course, you do not want to put any innocent person behind bars, meaning false positives here are unacceptable. This is where you demand high Specificity models.

---

### 3.8 AUC-ROC

**What does it show?** Better known as AUC-ROC score. It makes use of true positive rates (TPR) and false positive rates (FPR). Intuitively it corresponds to the proportion of positive data points that are correctly considered as positive, with respect to all positive data points. In other words, the higher the TPR, the fewer positive data points we will miss.

**Why use it?** High ROC simply means that the probability of a randomly chosen positive example is indeed positive.

**How good is an AUC?**

|AUC Range|Interpretation|
|---|---|
|0.5|No discrimination (random guessing)|
|0.7 - 0.8|Acceptable|
|0.8 - 0.9|Excellent|
|> 0.9|Outstanding|

**Caveat:** ROC curves are not a good choice when your problem has a huge class imbalance. The reason for this is not straightforward but can be intuitively seen using the formulas.

---

## 4. Regression Performance Metrics

The popular regression metrics covered are:

```mermaid
graph TD
    A[Regression Metrics] --> B[Mean Squared Error - MSE]
    A --> C[Root Mean Squared Error - RMSE]
    A --> D[Mean Absolute Error - MAE]
    A --> E["R-Squared Coefficient of Determination"]
    A --> F[Adjusted R-Squared]
```

For regression, the error is computed per instance as:

|Test Instance|Actual Label|Predicted Label|Error|
|---|---|---|---|
|IN-1|$y_1$|$\hat{y}_1$|$y_1 - \hat{y}_1$|
|IN-2|$y_2$|$\hat{y}_2$|$y_2 - \hat{y}_2$|
|...|...|...|...|
|IN-N|$y_n$|$\hat{y}_n$|$y_n - \hat{y}_n$|

---

### 4.1 Mean Squared Error (MSE)

$$MSE = \frac{\sum_{n=1}^{N}(y_n - \hat{y}_n)^2}{N}$$

**What does it show?** This is the most common metric for regression problems. MSE or Mean Squared Error of prediction aims at finding the average squared error between the actual values and predicted values. The smaller the MSE value, the higher the accuracy of the prediction model for describing the data.

**Why use it?** MSE is good for optimising the model and is easy to compute. The MSE number is an indicator for data scientists who want to improve the predictive power of the model as they can compare the MSE of each iteration, choosing the equation that generates the smallest error in the predictions. (Remember Gradient Descent for Backpropagation?)

**Attention:** Due to squaring errors, the model can be **penalised more** if it makes predictions that greatly differ from the corresponding actual value. If the model deals with tasks where extreme outliers must be noticed, it is a good idea to choose MSE as a metric because it will definitely notice them.

---

### 4.2 Root Mean Squared Error (RMSE)

$$RMSE = \sqrt{\frac{\sum_{n=1}^{N}(y_n - \hat{y}_n)^2}{N}}$$

**What does it show?** RMSE or Root Mean Squared Error is the extension of MSE that allows you to get rid of the squared error by calculating the square root of the MSE result.

**Why use it?** Sometimes we have issues with MSE because of the squared units. For example, if you build a model that predicts the temperature C degrees in a building, the MSE error score will have the unit **squared temperature (C degrees)^2**. This may affect the effectiveness of the model performance interpretation. RMSE, on the other hand, will have the unit "temperature C degrees" just like the target variable by taking the square root of MSE.

**Attention:** A perfect RMSE value is 0.0 or close to it, which means that all predictions matched the expected values exactly. But that is rarely the case. Besides, it also is not robust for outliers.

---

### 4.3 Mean Absolute Error (MAE)

$$MAE = \frac{\sum_{n=1}^{N}|y_n - \hat{y}_n|}{N}$$

**What does it show?** MAE or Mean Absolute Error is the average of the difference between the actual values and predicted values. It simply provides the measure of how far the predictions made by a model were from the actual output.

**Why use it?** Since MAE does not square the error, it does not give more and less weight to larger errors vs smaller errors, unlike MSE or RMSE. In cases when larger errors do not play a significant role in a result, MAE can be a great solution. For example, for a retailer, having ordered 10 additional products because the model forecasted 10 products, and less than that was sold is not a big problem.

**Attention:** With MAE, we get the average absolute error across all values. Since absolute is a math function that simply makes a number positive, the difference between actual and predicted -- whether positive or negative -- is always forced to be positive when calculating the MAE. Just like MSE and RMSE, its result is from 0 to infinity. A perfect MAE value is 0.0 or close to it, which means that all predictions matched the expected values exactly.

---

### 4.4 R-Squared Coefficient of Determination

$$R^2 = 1 - \frac{\sum_{n=1}^{N}(\hat{y}_n - y_n)^2}{\sum_{n=1}^{N}(\bar{y}_n - y_n)^2}$$

**What does it show?** The point of calculating this coefficient is to answer the question "How much (what %) of the total variation in Y (target) is explained by the variation in X?"

**Why use it?** If the sum of the Squared Error of the regression line is small, then R-squared will be close to 1 (Ideal), meaning the regression was able to capture 100% of the variance in the target variable. Conversely, if the sum of the squared error of the regression line is high, then R-squared will be close to 0, meaning the regression was not able to capture any variance in the target variable.

**Attention:** You might think that the range of R-squared is (0, 1) but it is actually ($-\infty$, 1) because the ratio of squared errors of the regression line and mean can surpass the value 1 if the squared error of the regression line is too high (> squared error of the mean).

---

### 4.5 Adjusted R-Squared

$$R^2_{Adjusted} = 1 - \frac{(1 - R^2)(N - 1)}{(N - p - 1)}$$

Where:

- $R^2$ : Sample R Square
- $p$ : Number of Predictors
- $N$ : Total Sample Size

**What does it show?** Adjusted R-squared is always lower than R-squared, as it adjusts for the increasing predictors and only shows improvement if there is a real improvement.

**Why use it?** The Vanilla R-squared method suffers from some demons, like misleading the data analyst into believing that the model is improving when the score is increasing but in reality, the learning is not happening. This can happen when a model overfits the data, in that case the variance explained will be 100% but the learning has not happened. To rectify this, R-squared is adjusted with the number of independent variables.

---

## 5. k-Nearest Neighbours (kNN)

### 5.1 How kNN Works

k-Nearest-Neighbours (k-NN) is a supervised machine learning model. Supervised learning is when a model learns from data that is already labelled. A supervised learning model takes in a set of input objects and output values. The model then trains on that data to learn how to map the inputs to the desired output so it can learn to make predictions on unseen data.

k-NN models work by taking a data point and looking at the **'k' closest labelled data points**. The data point is then assigned the label of the majority of the 'k' closest points. For example, if k = 5, and 3 of the points are 'green' and 2 are 'red', then the data point in question would be labelled 'green', since 'green' is the majority.

```mermaid
flowchart TD
    A[New Data Point] --> B{Find k Nearest Neighbours}
    B --> C[Count majority class<br/>among k neighbours]
    C --> D[Assign majority class<br/>label to new point]
```

---

### 5.2 Practical - Network Intrusion Detection with kNN

This tutorial demonstrates building a kNN model using Scikit-learn for detecting cyber-attacks. This fundamental model demonstrates the machine learning capability of detecting malicious network traffic carrying a cyber-attack, AKA network intrusion detection, to build Intrusion Detection and Prevention Systems (IDS and IPS).

#### Step 1: Load Your Dataset

The Network_Intrusion_Dataset contains 4998 rows (potential network intrusion incidents) and 33 columns (31 input features and 2 possible target outputs). The possible target outputs are:

- **Traffic_Type**: a binary target (Normal / Intrusion)
- **Intrusion_Traffic_Type**: a multiclass target (Normal, PortScan, etc.)

```python
import pandas as pd
# Read in the data using pandas
df = pd.read_csv('/content/Network_Intrusion_Dataset.csv')
# Check a sample of the dataset
df.head()
```

#### Step 2: Understand Your Dataset

List all feature names and call the 'shape' function to see how many rows and columns there are. The rows indicate the number of examined network traffic for intrusion, and the columns indicate the number of features (ports, traffic load, rates, etc.) in the dataset.

```python
list(df.columns)
```

```python
# Check the number of rows and columns in the dataset
df.shape
```

Visualise the frequency distribution for each target output to understand the possible predictions produced by the new IDS system built with kNN.

```python
import plotly.express as px
# Construct a bar graph for Traffic_Type target variable
Traffic_Type_fig = px.bar(df, x='Traffic_Type', title="Traffic Types")

# Construct a bar graph for Intrusion_Traffic_Type target variable
Intrusion_Traffic_Type_fig = px.bar(df, x='Intrusion_Traffic_Type', title="Attacks Types")

# Construct a bivariate bar graph for both target variables
Intrusion_Types_Per_Traffic_fig = px.bar(
    df, x='Traffic_Type', color='Intrusion_Traffic_Type',
    title="Attack Types In Intrusion Traffic",
    color_discrete_sequence=px.colors.qualitative.Vivid
)

# Remove the bar outline
Traffic_Type_fig.update_traces(dict(marker_line_width=0))
Intrusion_Traffic_Type_fig.update_traces(dict(marker_line_width=0))
Intrusion_Types_Per_Traffic_fig.update_traces(dict(marker_line_width=0))

# Plot all constructed bar graphs
Traffic_Type_fig.show()
Intrusion_Traffic_Type_fig.show()
Intrusion_Types_Per_Traffic_fig.show()
```

Now, ensure that your variables hold the correct/expected data type to avoid any misleading interpretation of stats. If these are correct, examine the basic summary stats for your features; you should look for useless or unnecessary features to be dropped. Useless features are those which have no change in their values; unnecessary features are those that do not impact the target output directly (modifier variable) and/or do not influence any of the input features (confounder variable).

```python
df.info()
```

```python
df.describe().transpose()
```

You will notice some values are written in Python scientific notation, which is a way of writing a large or a small number in powers of 10. Any number can be written in its scientific notation form by multiplying the number between 1 and 10 by a power of 10. Scientific notation reduces the format of the number representation.

For example, for very small numbers, like 0.0000000000001752, a negative exponent is used. The scientific notation would be 1.752 x 10^-13, and the E-notation would be 1.752e-13. A negative exponent means to move the decimal place to the left instead of the right. On the other hand, for very large numbers, like 17520000000000, a positive exponent is used: 1.752e+13.

To expand the scientific notation:

```python
# To expand e scientific notation
pd.set_option('display.float_format', '{:.2f}'.format)
```

Now, rerun the summary statistics code and produce the summary stats in the new format without the pandas scientific notation.

```python
df.describe().transpose()
```

#### Step 3: Prepare Your Dataset

From the basic stats, you should notice instantly 11 useless variables whose values do not change by simply examining the minimum and maximum values for each input feature. Remove all useless features from your dataset. We can drop the columns in a range since there are so many of them, using the drop function while applying the `loc[]` method. This is called slicing the data frame.

```python
df = df.drop(columns=df.loc[:, 'Packets_Rx_Dropped':'Packets_Tx_Errors'].columns)
df = df.drop(columns=df.loc[:, 'Delta_Packets_Rx_Dropped':'Delta_Packets_Tx_Errors'].columns)
df = df.drop(['Is_Valid', 'Table_ID', 'Max_Size'], axis=1)
df.describe(include="all").transpose()
```

Examine the portion of missing values in your dataset for each feature and observe there are no missing data values in the data frame for all input and output features.

```python
df.isna().sum() / len(df) * 100
```

#### Step 4: Save Your Prepared Dataset

Once the prepared dataset is saved in .csv format, ensure you download it to your local machine.

```python
df.to_csv(r'/content/Prepared_Network_Intrusion_Dataset.csv', index=False)
```

#### Step 4 (continued): Load Prepared Dataset and Assign Inputs and Target Output

Start by assigning your input features to the environment and the target output which you want to model. In this tutorial, we try to model the Traffic_Type binary outcome. For homework, you can try to repeat all the next steps to model the multi-class target output Intrusion_Traffic_Type.

```python
df_prepared = pd.read_csv('/content/Prepared_Network_Intrusion_Dataset.csv')
```

```python
df_prepared.head()
```

```python
# Create a dataframe with all training data except the target column
X = df_prepared.drop(columns=['Traffic_Type', 'Intrusion_Traffic_Type'])
# Here, we select one target variable to model, Traffic_Type
y = df_prepared['Traffic_Type']
# Check that the list of inputs and the target variable
list(X)
```

```python
# Check that the list of target variable
y.head()
```

#### Step 5: Split the Dataset into Train and Test Data Subsets

Now, we will split the dataset into training data and testing data. The training data is the data that the model will learn from. The testing data is the data we will use to see how well the model performs on unseen data. Scikit-learn has a function we can use called `train_test_split` that makes it easy for us to split our dataset into training and testing data.

```python
from sklearn.model_selection import train_test_split
# Split dataset into train and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=14, stratify=y
)

# This is to show the number of instances and input features in the training and test sets
print('X_train Instances', X_train.shape)
print('X_test Instances', X_test.shape)
```

`train_test_split` takes in 5 parameters. The first two parameters are the input and target data we split up earlier. Next, we will set `test_size` to 0.2. This means that 20% of all the data will be used for testing, which leaves 80% of the data as training data for the model to learn from. Setting `random_state` to 1 ensures that we get the same split each time so we can reproduce our results.

Setting `stratify` to y makes our training split represent the proportion of each value in the y variable. For example, in our dataset, if 47% of Network Traffic has intrusion and 57% is normal, setting `stratify` to y will ensure that the random split has 47% of Network Traffic instances with intrusion and 57% without intrusion in each data subset, training and test.

#### Step 6: Building and Training the kNN Model

First, we will create a new k-NN classifier and set `n_neighbors` to 9. To recap, this means that if at least 5 out of the 9 nearest points to a new data point represent normal traffic without an attack, then the new data point will be labelled as 'normal' and vice versa. In other words, a new data point is labelled with the majority from the 9 nearest points.

We have set `n_neighbors` to 9 as a starting point. We will go into more detail below on how to better select a value for `n_neighbors` so that the model can improve its performance.

Next, we need to train the model. To train our new model, we will use the `fit` function and pass in our training data as parameters to fit our model to the training data.

```python
from sklearn.neighbors import KNeighborsClassifier
# Create a KNN classifier
knn = KNeighborsClassifier(n_neighbors=9)
# Fit the classifier to the data
knn.fit(X_train, y_train)
```

#### Step 7: Testing the kNN Model

Once the model is trained, we can use the `predict` function on our model to make predictions on our test data. As seen when inspecting 'y' earlier, "Normal" indicates that the traffic does not have an attack, and "Intrusion" indicates that the network traffic has an embedded attack. To see a comparison between both actual and predicted labels, we can also build a comparison data frame in pandas.

```python
# Perform predictions on the test data
y_pred = knn.predict(X_test)

# Create a dataframe for comparing the actual vs predicted results by kNN model
compare_results_knn_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
compare_results_knn_df.to_csv(r'/content/knn_pred_comparison.csv', index=True)
compare_results_knn_df
```

#### Step 8: Evaluate the kNN Model's Test Results

Here, you should look at the confusion matrix and the classification report for your first kNN model with k=9. Also, plot the roc_auc to establish how well the model discriminates between normal and intrusion traffic.

To produce a classification report, we use the `classification_report` method from `sklearn.metrics` package.

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

```python
# Import the packages for constructing the confusion matrix
from sklearn.metrics import confusion_matrix

# Import the packages for plotting the confusion matrix
from sklearn.metrics import ConfusionMatrixDisplay

# Construct the confusion matrix based on comparing actual values (y_test) vs predicted (y_pred)
cm_knn = confusion_matrix(y_test, y_pred, labels=knn.classes_)

# Plot the confusion matrix
disp_knn_cm = ConfusionMatrixDisplay(cm_knn, display_labels=knn.classes_)
disp_knn_cm.plot()
```

```python
# Import and plot the roc_auc curve
from sklearn.metrics import RocCurveDisplay
knn_roc = RocCurveDisplay.from_estimator(knn, X_test, y_test)
```

From the classification report, the roc_auc is high at 94%, indicating very good discrimination between intrusion and normal traffic; notice that the model's accuracy is high at 87%; from the confusion matrix, you can see there are false alarms -- these are False Positives (FP), but more worrying is to see real attacks or "intrusions" without any alarms because the system thinks they are normal traffic; these are known False Negatives (FN).

#### Step 9: Improving the kNN Model with a Different k Value

Let us try to amend the value of the hyperparameter k and see if any improvement can be made to the above metrics. For that, we create a loop to create multiple kNN models with different values of k.

```python
# Calculating error for K values between 1 and 40
error = []
import numpy as np
import matplotlib.pyplot as plt

for i in range(1, 40):
    knn2 = KNeighborsClassifier(n_neighbors=i)
    knn2.fit(X_train, y_train)
    pred_i = knn2.predict(X_test)
    error.append(np.mean(pred_i != y_test))

plt.figure(figsize=(12, 6))
plt.plot(range(1, 40), error, color='red', linestyle='dashed', marker='o',
         markerfacecolor='blue', markersize=10)
plt.title('Error Rate K Value')
plt.xlabel('K Value')
plt.ylabel('Mean Error')
```

Before building any KNN model, we start without having any prediction errors. As we build kNN models with different k values and test them, we should decide to use the k value which produces the lowest prediction error.

It seems that the lowest average error is produced when k=1; therefore, rebuild your kNN model with k=1 and observe any improvement in the evaluation results. Name your new model kNN1.

```python
from sklearn.neighbors import KNeighborsClassifier
# Create KNN classifier
knn1 = KNeighborsClassifier(n_neighbors=1)
# Fit the classifier to the data
knn1.fit(X_train, y_train)
```

```python
# Perform predictions on the test data
y_pred = knn1.predict(X_test)
```

```python
# Import and construct the confusion matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm_knn1 = confusion_matrix(y_test, y_pred, labels=knn1.classes_)
# Plot the confusion matrix
disp_knn1_cm = ConfusionMatrixDisplay(cm_knn1, display_labels=knn1.classes_)
disp_knn1_cm.plot()
```

```python
# Calculate the classification metrics in the report
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

```python
# Plot the roc-auc curve
from sklearn.metrics import RocCurveDisplay
knn_roc = RocCurveDisplay.from_estimator(knn1, X_test, y_test)
```

From the classification reports, the roc_auc has slightly improved to 95%, indicating excellent discrimination between intrusion and normal traffic; notice that the model's accuracy has improved to 95%; from the confusion matrix, you can see a reduction in false alarms, the False Positives (FP). It is less worrying to see a reduction in undetected real attacks or "intrusions" without any alarms; therefore, we have a reduction in False Negatives (FN).

---

## 6. Naive Bayes Classifier

### 6.1 Types of Naive Bayes Classifiers

There are three types of Naive Bayes Classifiers:

**Gaussian Naive Bayes** -- This classifier is used when the predictors' values are continuous, and it is assumed that they follow Gaussian distribution.

**Bernoulli Naive Bayes** -- This classifier is used when the predictors are Boolean in nature, and it is assumed they follow the Bernoulli distribution.

**Multinomial Naive Bayes** -- This classifier uses multinomial distribution and is mostly used for document or text classification problems.

```mermaid
graph TD
    A[Naive Bayes Classifiers] --> B[Gaussian NB<br/>Continuous predictors<br/>Gaussian distribution]
    A --> C[Bernoulli NB<br/>Boolean predictors<br/>Bernoulli distribution]
    A --> D[Multinomial NB<br/>Multinomial distribution<br/>Text classification]
```

---

### 6.2 Practical - Cancer Detection with Gaussian Naive Bayes

In this section, we build a Gaussian Naive Bayes classifier using the Breast Cancer (BC_Data) dataset. We will be using the Gaussian Naive Bayes function of Sklearn, i.e. `GaussianNB()`.

#### Step 1: Import the Required Python Libraries

```python
import numpy as np
import pandas as pd
import plotly.express as px
```

#### Step 2: Load Your Dataset

Now we will upload the cancer detection dataset that we have obtained from Kaggle for performing our Naive Bayes classification.

```python
dataset = pd.read_csv('/content/BC_Data.csv')
```

#### Step 3: Understand and Explore Your Dataset

Let us take an initial look into the dataset with the help of the `head()` function.

```python
dataset.head()
```

Next, we will explore the columns present in the dataset through the `info()` function.

```python
dataset.info()
```

You can visualise your dataset with `plotly.express` package. Let us visualise the malignant and benign tumours by looking at the mean radius and mean texture of these tumours. To visualise the dataset, we will first split the scatter plot into two parts. The first part contains information about patients who have a malignant (dangerous) tumour and the other half data for benign (safe) tumours.

```python
fig = px.scatter(
    dataset, x="radius_mean", y="texture_mean",
    color="diagnosis", width=800, height=800
)
fig.show()
```

#### Step 4: Prepare and Preprocess Your Dataset

From the above information, the id and Unnamed:32 columns are not useful, so we can remove them.

```python
dataset = dataset.drop(["id"], axis=1)
dataset = dataset.drop(["Unnamed: 32"], axis=1)
```

We now break our data frame into X and y. The X contains all the independent predictor variables, and y contains the prediction of diagnosis.

```python
X = dataset.drop(["diagnosis"], axis=1)
y = dataset['diagnosis']
```

Let us perform **Minimum -- Maximum Normalisation**. Here we scale all the input features values between 0 and 1:

```python
# Perform Minimum - Maximum Normalization:
X1 = (X - np.min(X)) / (np.max(X) - np.min(X))
```

Now, with the help of the sklearn library `train_test_split` module, we will split the dataset into training and testing parts.

```python
from sklearn.model_selection import train_test_split
X1_train, X1_test, y_train, y_test = train_test_split(
    X1, y, test_size=0.3, random_state=42
)
```

#### Step 5: Build a Naive Bayes Model for Cancer Tumour Prediction

Now, we will import the Gaussian Naive Bayes module of Sklearn `GaussianNB` and create an instance of it. We can pass `X1_train` and `y_train` to fit the model.

```python
from sklearn.naive_bayes import GaussianNB
nb = GaussianNB()
nb.fit(X1_train, y_train)
y_pred = nb.predict(X1_test)
```

#### Step 6: Evaluate Your Naive Bayes Model for Cancer Tumour Prediction

The following classification report on the test data shows how well our Sklearn Gaussian Naive Bayes model has performed for predicting cancer. The accuracy is 94%. And you can also plot the confusion matrix for the predictions on the test dataset.

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

```python
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
nb_cm = confusion_matrix(y_test, y_pred, labels=nb.classes_)
nb_cm = ConfusionMatrixDisplay(nb_cm, display_labels=nb.classes_)
nb_cm.plot()
```

```python
from sklearn.metrics import RocCurveDisplay
nb_roc = RocCurveDisplay.from_estimator(nb, X1_test, y_test)
```

---

## 7. Hyperparameter Tuning with GridSearchCV

### What is Hyperparameter Tuning?

When building our initial k-NN model, we set the parameter `n_neighbors` to 9 as a starting point with no real logic behind that choice. Hyper tuning parameters is when you go through a process to find the optimal combination of parameters for your model to improve accuracy, for example.

### GridSearchCV (Nested Cross-Validation)

GridSearchCV works by training our model multiple times on a range of parameters that we specify. That way, we can test our model with each parameter and figure out the optimal values to get the best accuracy results.

```mermaid
flowchart TD
    A[Define Parameter Grid<br/>n_neighbors: 1-24<br/>metric: euclidean, manhattan] --> B[GridSearchCV<br/>cv=5, scoring=roc_auc]
    B --> C[Train model with<br/>every combination]
    C --> D[Evaluate with<br/>5-fold cross-validation]
    D --> E[Select best<br/>parameter combination]
    E --> F[Return best_params_]
```

For our model, we will specify a range of values for k `n_neighbors` in order to see which value works best for our model, in combination with the best distance metrics that can be used to measure the distance between points. To do this, we will create a dictionary called Parameter Grid, setting `n_neighbors` as the key and using the numpy package to create an array of values from 1 to 24.

Our new model using grid search will take in a new k-NN classifier, our `param_grid` and a cross-validation value of 5 to find the optimal combination for the `n_neighbors` value and `distance` method (Euclidean vs Manhattan).

```python
from sklearn.model_selection import GridSearchCV
import numpy as np

# Create new a knn model
knn = KNeighborsClassifier()

# Create a dictionary of all values we want to test for n_neighbors and distances
param_grid = {
    'n_neighbors': np.arange(1, 25),
    'metric': ['euclidean', 'manhattan']
}

# Use gridsearch to test all values for n_neighbors
knn_gscv = GridSearchCV(knn, param_grid, cv=5, scoring='roc_auc')

# Fit model to data
knn_gscv.fit(X, y)
```

After training, we can check which of our values for `n_neighbors` in combination with `metric distance` performed the best. To do this, we will call `best_params_` on our model.

```python
# Check top performing n_neighbors' value
knn_gscv.best_params_
```

Perform predictions on the test dataset with the newly formed hyper-tuned model, then evaluate its performance. Observe any improvements in detecting intrusion traffic and reduction in false alarms.

```python
# Perform testing on test dataset
y_pred = knn_gscv.predict(X_test)

# Construct a confusion matrix
cm_knn_gscv = confusion_matrix(y_test, y_pred, labels=knn_gscv.classes_)
disp_knn_gscv_cm = ConfusionMatrixDisplay(cm_knn_gscv, display_labels=knn_gscv.classes_)
disp_knn_gscv_cm.plot()

# Display the classification report
print(classification_report(y_test, y_pred))
```

```python
from sklearn.metrics import RocCurveDisplay
knn_gscv_roc = RocCurveDisplay.from_estimator(knn_gscv, X_test, y_test)
```

When comparing the outputs from step 8 and step 10, **with hyperparameter tuning we successfully reduced the number of false alarms significantly down from 55 to just 8. Also reduced the undetected attacks from 84 to 8.**

---

## Quick Reference: Metrics Summary

### Classification Metrics at a Glance

|Metric|Formula|When to Use|
|---|---|---|
|**Accuracy**|$\frac{TP + TN}{TP + TN + FP + FN}$|Balanced datasets, simple cases|
|**Recall**|$\frac{TP}{TP + FN}$|Minimise missed positives (e.g., disease detection)|
|**Precision**|$\frac{TP}{TP + FP}$|Minimise false alarms (e.g., spam filters)|
|**F1-Score**|$\frac{2TP}{2TP + FP + FN}$|Balance precision and recall; imbalanced data|
|**Specificity**|$\frac{TN}{TN + FP}$|Must not tolerate false positives (e.g., criminal justice)|
|**AUC-ROC**|Area under TPR vs FPR curve|Overall discriminative ability|

### Regression Metrics at a Glance

|Metric|Formula|Key Property|
|---|---|---|
|**MSE**|$\frac{1}{N}\sum(y - \hat{y})^2$|Penalises large errors more; good for outlier detection|
|**RMSE**|$\sqrt{MSE}$|Same unit as target variable|
|**MAE**|$\frac{1}{N}\sum\|y - \hat{y}\|$|Equal weight to all errors; robust to outliers|
|**R-Squared**|$1 - \frac{SS_{res}}{SS_{tot}}$|Proportion of variance explained; range ($-\infty$, 1]|
|**Adjusted R-Squared**|Adjusts R-Squared for number of predictors|Prevents overfitting illusion|

### Key sklearn Imports

```python
# Data splitting
from sklearn.model_selection import train_test_split

# Models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Metrics
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import RocCurveDisplay

# Hyperparameter tuning
from sklearn.model_selection import GridSearchCV
```