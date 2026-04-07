## 1. Building a Model and The Data Problem

A goal of supervised learning is to build a model that performs well on new data. This ability is called **Generalisation**. To establish a good fit, it is a good idea to see how your model performs on new data (unseen data). The problem is that you may not have new data, but you can simulate this experience (pretend to have new data) with a procedure like train test split. Finding additional real-world data is expensive in both time and money. To understand how good is the fitting of the built model, we must test it on new data from the real world which was not used in training (unknown to the model).

---

## 2. Understanding Training, Testing and Predicting

### 2.1 Training and Testing

A predictive model is built using historical data, this is called **TRAINING**. A goal of a predictive model (supervised learning) is to build a model that performs well on new data from the real world, this data which the model did not learn before (unseen data), this assessment of the model on unseen data is called **TESTING**. If you have new data, it is a good idea to see how your model performs on it. The problem is that you may not have new data, getting new additional data from the real world is expensive, additional real-world data costs both time and money. Therefore, there is a workaround, we can pretend to have new unseen data! Or in other words, you can simulate this experience (having new data) with a procedure like Train Test Split.

When building a machine learning model, we use a dataset known as the training dataset to train the algorithm. However, to understand how good is the fitting of the built model, we must test it on new data from the real world which was not used in training (unknown to the model).

Remember that the original dataset has a number of input features known as **Independent Variables (IV)**, these are called the **X-Columns**. The original dataset also has one output feature known as **Dependent Variable (DV)**, this is known as the **y-Column**.

### 2.2 Splitting the Data

To pretend that we have new data for testing, before training the algorithm, we intentionally remove/hide away some of the records (the rows AKA instances) from the original dataset. We group these isolated (hidden) subset records aside and pretend that these records are a new dataset to test the predictive model after it is built, this is the **Test Set**. The algorithms must never learn the data in the test set. The remaining records only can be used for building the model (training the algorithm), these remaining records are called the **Training Set**.

```mermaid
flowchart TD
    A["Original Dataset<br>(X-Columns + y-Column)"] --> B["Train-Test Split"]
    B --> C["Training Set<br>(X_Train + y_Train)"]
    B --> D["Test Set<br>(X_Test + y_Test)"]
    C --> E["Train the Algorithm<br>(Fit Parameters)"]
    E --> F["Trained Model"]
    F --> G["Predict on Test Set<br>(y_Pred)"]
    G --> H["Compare y_Pred vs y_Test<br>(Evaluate Performance)"]
```

The Training set will have its own X-columns and a y-column. Since both belong to the Training set these are called **X_Train** and **y_Train**. Similarly, the test set will have its own X-Columns and a y-Column. Since both belong to the Test set these are called **X_Test** and **y_Test**.

Training the algorithm estimates its parameters to create a model. The test set assesses the model if it produces predicted output values (**y_Pred**) that are the same or close to the actual output values (**y_Test**) which we have hidden. We evaluate the model by comparing y_Pred values produced by machine learning to y_Test values which are the actual values recorded for y in the test dataset.

To perform this comparison, we use simple mathematics. For one instance (individual or row) with a numeric output variable, if the predicted output value is 5 and the actual output value (recorded in the test set) is 9, then the error is the difference 4. Therefore, if the Error is ZERO, this means there is no difference between the predicted and actual output values, the prediction is accurate in this case. Depending on the type of output values, we can calculate performance metrics such as Mean Square Error (MSE), Mean Absolute Error (MAE), coefficient of determination (R2), Accuracy, Recall, Precision and others.

### 2.3 Predicting

This is the stage when we deploy machine learning in the real-world to estimate future values for us that have not happened yet! But we only deploy the model if stakeholders are satisfied with its test performance. This satisfaction is translated into **Meeting Success Criteria** for the machine learning project.

After assessing the model, if the business stakeholders are satisfied with its Test performance, this model can be deployed in real life to predict new values. Unlike testing, the model will be given a new set of input feature values (measurements) for an individual (instance), which at that point of time the output has not happened (is truly unknown), thus, the machine learning model will try to predict the output value for them. These predicted values by machine learning have not yet occurred but they will certainly occur sometime in the future.

For example, machine learning can predict if a person may die of cancer in the future after a number of months while the person is still alive now. This prediction can be inaccurate or accurate to a degree.

### 2.4 Partitioning the Data in Scikit-Learn

Partitioning (splitting) our historical data into a train set and a test set means the following:

- **Train Set** -- a subset of our entire historical dataset which is used to train and build the model.
- **Test Set** -- a subset of the entire historical dataset which is used after we have trained our model for the purpose of making predictions to evaluate the model's performance.

Scikit-learn's `test_train_split` method will randomly split our data into train and test subsets.

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.3)
```

It is important to set the `random_state` parameter to a fixed value. This will ensure that you will get the same train and test sets every time you do a train-test split on the same dataset. The `test_size` parameter here is set to 0.3. This means that the test data will be about 30% of the entire dataset, while the remaining portion 70% becomes the train set.

---

## 3. Regression Predictive Model -- Can Crickets Tell the Temperature?

We all know the evening sound of a cricket. Did you know that the number of cricket chirps reports the temperature? Crickets are cold-blooded and take on the temperature of their surroundings. In 1897, a scientist named Amos Dolbear published an article titled "The Cricket as a Thermometer" that noted the correlation between the ambient temperature and the rate at which crickets chirp. The insects' muscles contract to produce chirping based on chemical reactions. The warmer the temperature, the easier the cricket's muscles activate, so the chirps increase. The cooler the temperature, the slower the reaction rate, and the less frequent the chirps are, the lower the chirp rate. Chirping is a cricket's way of communicating. Male crickets use chirping to attract females, scare off other males, or warn of danger.

**TASK:** Build an SLR model to predict outdoor temperature based on chirps' rate.

### 3.1 Load the Dataset

The `slr.csv` dataset contains two columns: `chirps per second` (input feature X) and `temperature (F)` (output feature y).

```python
import pandas as pd
data = pd.read_csv('/content/slr.csv')
data.head()
```

### 3.2 Define Features and Target

We define our historical input feature X: the chirps per second and the output feature y: temperature (F) in pandas as follows:

```python
X = data[['chirps per second']]
y = data['temperature (F)']
```

> [!note] The double brackets around `'chirps per second'` are there because scikit-learn expects a 2-D array for X (it can take any number of predictor features).

### 3.3 Split into Training and Test Sets

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.25)
```

You can check the size of your whole data and the size of training and test sets using the shape function:

```python
print('Whole Data shape', data.shape)
print('X_train shape', X_train.shape)
print('X_test shape', X_test.shape)
```

### 3.4 Instantiate the Model

The first step towards building our Simple Linear Regression (SLR) model is to instantiate it. This creates a blank model object (algorithm) which is much like an empty template ready to be filled (fitted) with our training data.

```python
from sklearn.linear_model import LinearRegression
slr_model = LinearRegression()
```

### 3.5 Fit the Model on the Training Set

We feed our train data into the `slr_model` template and let the model "fit itself" to the training data. This is the step where the model is "learning". What this means is that the template `slr_model` learns the intricacies of our data and it adjusts itself to it so that when the model sees data like this in the future, it will recognize the most salient patterns in the data and will make its predictions accordingly in a more "informed" way. In other words, the parameter values for this algorithm are estimated at this stage to create a model.

```python
slr_model.fit(X_train, y_train)
```

Now let us look up the slope and the y-intercept for our model:

```python
slope = slr_model.coef_
y_intercept = slr_model.intercept_
print('Slope', slope)
print('Intercept', y_intercept)
```

### 3.6 Make Predictions on the Training Set

This prediction step is equivalent to plugging in X values to our equation and calculating the corresponding y values. This is done on the training dataset to assess how good the learning on the training data is.

```python
y_pred_train = slr_model.predict(X_train)
```

### 3.7 Evaluate on the Training Set

To evaluate the model's learning, we compare our actual y from the train set (y_train) to the predicted values of y (y_pred_train) by making use of the R2 metric and the MSE metric. Here we are asking the question: **How well did the model learn the training data?**

```python
from sklearn.metrics import r2_score, mean_squared_error
r2_train = r2_score(y_train, y_pred_train)
mse_train = mean_squared_error(y_train, y_pred_train)
print('Training R2 score', r2_train)
print('Training MSE', mse_train)
```

The training R2 value of 0.70 means that the model explains about 70% of the variability in our data. The training MSE of 13.77 means our predictions on average deviate from the true values of y by about 3.71 degrees of Fahrenheit (the square root of MSE gives the actual error in the same units as y).

### 3.8 Make Predictions on the Test Set

It is critical to understand the purpose of the train set and the test set. We use the test set to gain insight on how generalisable the model is to future data. Here we are asking the question: **How well is the model going to perform if I use it to make predictions on new unseen data?**

```python
y_pred_test = slr_model.predict(X_test)
```

### 3.9 Evaluate on the Test Set

```python
r2_test = r2_score(y_test, y_pred_test)
mse_test = mean_squared_error(y_test, y_pred_test)
print('Test R2 score', r2_test)
print('Test MSE', mse_test)
```

### 3.10 Compare Actual vs Predicted

To compare the actual values of temperature to the predicted values of temperature for the test data, you can create a data frame:

```python
Comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_test})
Comparison_df.to_csv(r'/content/Comparison_df.csv', index=True)
Comparison_df
```

---

## 4. Classification Predictive Model -- Can We Predict Diabetes Status?

Here, we build a diabetes prediction model using Logistic Regression Classifier on the Pima Indian Diabetes dataset.

There are multiple types of Logistic Regression algorithms:

- **Binary Logistic Regression:** The target variable has only two possible outcomes, such as Spam or Not Spam, Cancer or No Cancer.
- **Multinomial Logistic Regression:** The target variable has three or more nominal categories, such as predicting the type of Wine.
- **Ordinal Logistic Regression:** The target variable has three or more ordinal categories, such as restaurant or product rating from 1 to 5.

**TASK:** Build a Logistic Regression (LR) model to predict patient's diabetes diagnoses.

### 4.1 Load the Dataset

The `diabetes.csv` dataset contains features like Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, and an Outcome column (1 = diabetic positive, 0 = diabetic negative).

```python
import pandas as pd
pima = pd.read_csv('/content/diabetes.csv')
pima.head()
```

### 4.2 Select Features and Target

You need to divide the given columns into two types of variables: dependent (target variable) and independent variable (feature variables).

```python
feature_cols = ['Pregnancies', 'Insulin', 'Age', 'Glucose', 'BMI', 'DiabetesPedigreeFunction']
X = pima[feature_cols]  # Features
y = pima.Outcome        # Target variable
```

### 4.3 Scale Input Variables

Notice there is a difference in magnitude in the dataset, this can impact the logistic regression performance. Use standardization to scale your input features.

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X1 = scaler.fit_transform(X)
```

### 4.4 Split into Training and Test Sets

The dataset is broken into two parts in a ratio of 75:25. It means 75% data will be used for model training and 25% for model testing.

```python
from sklearn.model_selection import train_test_split
X1_train, X1_test, y_train, y_test = train_test_split(X1, y, test_size=0.25, random_state=0)
print('Whole Data shape', pima.shape)
print('X1_train shape', X1_train.shape)
print('X1_test shape', X1_test.shape)
```

### 4.5 Instantiate, Fit and Predict

The first step towards building our Logistic Regression (LR) classification model is to instantiate it. This creates a blank model object (algorithm), which is much like an empty template ready to be filled (fitted) with our training data. Import the Logistic Regression module and create a Logistic Regression classifier object using the `LogisticRegression()` function. Then, fit your model on the train set using `fit()` and perform prediction on the test set using `predict()`.

```python
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(X1_train, y_train)
y_pred = logreg.predict(X1_test)
```

### 4.6 View Predictions

To view the predicted values for diabetes for the test dataset, simply view the array of values created by applying the `predict()` function; these are stored in `y_pred`. Remember, 1 indicates diabetic positive and 0 is diabetic negative.

```python
y_pred
```

### 4.7 Compare Actual vs Predicted

To make a visual comparison between the predicted diabetic diagnoses and the actual diabetic values recorded for each patient:

```python
Comparison_df = pd.DataFrame({'Actual Diabetic Diagnoses': y_test, 'Predicted': y_pred})
Comparison_df.to_csv(r'/content/Diagnoses_Comparison_df.csv', index=True)
Comparison_df
```

To expand the display options in pandas so that you can view all predictions without truncation:

```python
pd.set_option('display.max_rows', 200)
pd.set_option('display.max_columns', 200)
pd.set_option('display.width', 200)
```

### 4.8 Model Evaluation Using Confusion Matrix

There are three types of classification evaluation metrics: fundamental, combined and graphical. A confusion matrix is a fundamental table used to evaluate a classification model's performance. The fundamental of a confusion matrix is the number of correct and incorrect predictions that are summed up class-wise.

```python
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred, labels=logreg.classes_)
disp = ConfusionMatrixDisplay(cm, display_labels=logreg.classes_)
disp.plot()
```

### 4.9 Accuracy Score

Test Accuracy is the ratio of predictions made by the model that match the actual diagnoses to the total number of instances in the test dataset.

```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print('The Logistic Regression Model Accuracy:', accuracy)
```

### 4.10 Classification Report

This report calculates more sophisticated classification performance metrics known as combined metrics. These combined metrics -- Accuracy, Recall, Precision and F-Score -- are calculated from the confusion matrix and displayed in a report.

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

### 4.11 ROC Curve

The Receiver Operating Characteristic (ROC) curve is a graphical classification metric plot of the true positive rate against the false positive rate. It shows the trade-off between sensitivity and specificity.

```python
from sklearn.metrics import RocCurveDisplay
Logreg_roc = RocCurveDisplay.from_estimator(logreg, X1_test, y_test)
```

---

## 5. Naive Bayes Classifier

### 5.1 What is a Ham Email?

"Ham" is e-mail that is not Spam. In other words, "non-spam", or "good mail". Emails are classified based on keywords they contain. A spam filter examines keywords present in emails and classifies them as either HAM (inbox folder) or SPAM (junk folder).

### 5.2 Email Keywords Data Table

Consider the following training dataset of 12 emails classified as either HAM or SPAM based on the presence of four keywords: Dear, Friend, Lunch, and Money.

|Email|Dear|Friend|Lunch|Money|Filter (Class)|
|---|---|---|---|---|---|
|Sender (A)|Yes|Yes|||HAM|
|Sender (B)|Yes||Yes||HAM|
|Sender (C)|Yes|Yes||Yes|HAM|
|Sender (D)|Yes||Yes||HAM|
|Sender (E)|Yes|Yes|||HAM|
|Sender (F)|Yes|Yes|Yes||HAM|
|Sender (G)|Yes||||HAM|
|Sender (H)|Yes|Yes|||HAM|
|Sender (I)||||Yes|SPAM|
|Sender (J)|Yes|||Yes|SPAM|
|Sender (K)|Yes|||Yes|SPAM|
|Sender (L)||Yes||Yes|SPAM|

Total HAM emails: **8**, Total SPAM emails: **4**, Total emails: **12**

### 5.3 Naive Bayes Email Filter -- Training (Calculating Likelihoods)

Conditional probability is known as the possibility of an event or outcome happening, based on the existence of a previous event or outcome. These probability calculations are for nominal (categorical) variables, and we can also say that these are the **Likelihood** calculations.

**Likelihoods given HAM (total keyword appearances in HAM = 17):**

|Keyword|Count in HAM|P(Keyword given HAM)|
|---|---|---|
|Dear|8|8/17 = 0.47|
|Friend|5|5/17 = 0.29|
|Lunch|3|3/17 = 0.18|
|Money|1|1/17 = 0.06|

**Likelihoods given SPAM (total keyword appearances in SPAM = 7):**

|Keyword|Count in SPAM|P(Keyword given SPAM)|
|---|---|---|
|Dear|2|2/7 = 0.29|
|Friend|1|1/7 = 0.14|
|Lunch|0|0/7 = 0.00|
|Money|4|4/7 = 0.57|

### 5.4 Naive Bayes Email Filter -- Prediction

**Prior Probabilities:**

$$P(H) = \frac{8}{8+4} = 0.67$$

$$P(S) = \frac{4}{8+4} = 0.33$$

These are called the **prior probability**. They represent the overall proportion of each class in the training data.

**Q: You received an email containing "Dear" and "Friend", is this HAM or SPAM?**

Using the Naive Bayes formula (proportional form):

$$P(\text{"Dear Friend"} | H) \propto P(H) \times P(\text{Dear} | H) \times P(\text{Friend} | H)$$ $$P(\text{"Dear Friend"} | H) \propto 0.67 \times 0.47 \times 0.29 = 0.09$$

$$P(\text{"Dear Friend"} | S) \propto P(S) \times P(\text{Dear} | S) \times P(\text{Friend} | S)$$ $$P(\text{"Dear Friend"} | S) \propto 0.33 \times 0.29 \times 0.14 = 0.01$$

Since $0.09 > 0.01$, the email "Dear Friend" is classified as **HAM**.

```mermaid
flowchart LR
    A["New Email:<br>Dear + Friend"] --> B["Calculate P(HAM)<br>0.67 x 0.47 x 0.29 = 0.09"]
    A --> C["Calculate P(SPAM)<br>0.33 x 0.29 x 0.14 = 0.01"]
    B --> D{"Compare"}
    C --> D
    D --> E["0.09 > 0.01<br>Classify as HAM"]
```

### 5.5 Naive Bayes -- The Serious Problem (Zero Probability)

**Q: You received an email containing "Lunch", "Money", "Money", "Money" and "Money" -- is this HAM or SPAM?**

$$P(\text{"Lunch Money Money Money Money"} | H) \propto 0.67 \times 0.18 \times (0.06)^4 = 0.000002$$

$$P(\text{"Lunch Money Money Money Money"} | S) \propto 0.33 \times 0.00 \times (0.57)^4 = 0$$

Since $P(\text{Lunch} | S) = 0$, the entire SPAM probability becomes zero. The model classifies this as HAM, which is clearly wrong -- an email repeating "Money" four times is very likely SPAM. This happens because the word "Lunch" never appeared in any SPAM email in our training data, making its conditional probability zero, which zeroes out the entire product.

### 5.6 Naive Bayes -- The Solution (Laplace Smoothing)

**Workaround:** We add one to the count of each word, this is called the **alpha (a)**. In this case, we used a=1 but this value can be changed. Thus, $P(\text{Lunch} | S) \neq 0$.

> [!important] Adding an additional count does not mean adding a new email (instance) to the data, hence the prior probability remains the same.

**Recalculated Likelihoods with Laplace Smoothing (a=1):**

For HAM (denominator becomes 17 + 4 = 21):

$$P(\text{Lunch} | H) = \frac{3+1}{17+4} = \frac{4}{21} = 0.19$$

$$P(\text{Money} | H) = \frac{1+1}{17+4} = \frac{2}{21} = 0.1$$

For SPAM (denominator becomes 7 + 4 = 11):

$$P(\text{Lunch} | S) = \frac{0+1}{7+4} = \frac{1}{11} = 0.09$$

$$P(\text{Money} | S) = \frac{4+1}{7+4} = \frac{5}{11} = 0.45$$

Now recalculating:

$$P(\text{"Lunch Money Money Money Money"} | H) \propto 0.67 \times 0.19 \times (0.1)^4 = 0.00001$$

$$P(\text{"Lunch Money Money Money Money"} | S) \propto 0.33 \times 0.09 \times (0.45)^4 = 0.0012$$

Since $0.0012 > 0.00001$, the message is correctly classified as **SPAM**.

```mermaid
flowchart TD
    A["Problem: P(Lunch|SPAM) = 0"] --> B["Entire SPAM probability = 0"]
    B --> C["Misclassification!"]
    C --> D["Solution: Laplace Smoothing (alpha=1)"]
    D --> E["Add 1 to every word count"]
    D --> F["Add number_of_words to denominator"]
    E --> G["P(Lunch|SPAM) = 1/11 = 0.09"]
    F --> G
    G --> H["Now SPAM probability is non-zero"]
    H --> I["Correct classification as SPAM"]
```

---

## 6. K-Nearest Neighbour (KNN) Learner

### 6.1 Core Concept

The KNN algorithm assumes that similar things exist in close proximity. In other words, similar instances are near to each other. It simply calculates the distance of a new unlabelled data point to all other training data points. There are many ways of calculating distance. However, the straight-line distance (also called the Euclidean distance) is a popular choice.

### 6.2 KNN Mechanism

The KNN mechanism works as follows:

1. Calculate the distance from the new data point to all training data points.
2. Sort the distances.
3. Pick the top K nearest neighbours.
4. Take a majority vote among the K nearest neighbours.
5. Assign the class with the most votes.

```mermaid
flowchart TD
    A["New Data Point (Unknown Class)"] --> B["Calculate Distance to ALL Training Points"]
    B --> C["Sort Distances (Smallest to Largest)"]
    C --> D["Select K Nearest Neighbours"]
    D --> E["Majority Vote Among K Neighbours"]
    E --> F["Assign Most Frequent Class"]
```

There are many ways to evaluate the distance function such as **Euclidean**, **Manhattan** and **Minkowski** functions.

### 6.3 Choosing the Value of K

What is the best value of K for a dataset? A common starting point is $K = \sqrt{m}$ where the dataset has $n$ instances and $m$ features.

As we decrease the value of K to 1, our predictions become less stable. As we increase the value of K, our predictions become more stable due to majority voting and thus, more likely to make more accurate predictions (up to a certain point). Eventually, we begin to witness an increasing number of errors. It is at this point we know we have pushed the value of K too far.

> [!tip] "Choose an odd value of K, to allow a tie breaker"

### 6.4 Disadvantages of K-Nearest Neighbours

- Classifying unknown records is relatively expensive.
- Lazy learner; must compute distance over k neighbours.
- Large data sets mean expensive calculation.
- Accuracy is severely degraded by noisy or irrelevant functions/data.

### 6.5 Lazy Learner vs Eager Learner

**Lazy learning** (e.g., instance-based learning): The model training is fast. Simply stores training data and waits until it is given a test tuple. There are no pre-calculations in training. However, the testing is so slow -- it calculates the distance and takes a vote on the nearest k neighbours. KNN is a lazy learner.

The opposite of Lazy learner is **Eager Learner**. Eager learners, like Naive Bayes, Logistic Regression and Linear Regression, perform calculations in the training phase to create a mathematical model (function).

```mermaid
flowchart LR
    subgraph Lazy["Lazy Learner (KNN)"]
        L1["Training: FAST<br>(Just store data)"] --> L2["Testing: SLOW<br>(Compute distances)"]
    end
    subgraph Eager["Eager Learner (NB, LR, SLR)"]
        E1["Training: SLOW<br>(Build mathematical model)"] --> E2["Testing: FAST<br>(Apply model)"]
    end
```

---

## 7. Training and Testing Strategies

### 7.1 Overview of Testing Options

There are four main strategies for training and testing a model:

```mermaid
flowchart TD
    A["Training & Testing Strategies"] --> B["Use Training Set"]
    A --> C["Supplied Test Set"]
    A --> D["Percentage Split"]
    A --> E["K-Fold Cross Validation"]
    B --> B1["Test on same data used for training.<br>Not very accepted because the model<br>can just memorize training instances."]
    C --> C1["Use an external (new) dataset file<br>to test your trained model.<br>This can be expensive!"]
    D --> D1["Splits the data and separates<br>x% for training and the rest for testing."]
    E --> E1["Fold the data in k-folds and repeat k-times.<br>Use k-1 folds for training and leave<br>1 fold out for testing.<br>Every time leave a different fold."]
```

### 7.2 What Happens in Training?

In ML training, the **parameters** of a ML algorithm are adjusted to produce the best prediction. This process is known as **fitting**.

In ML, the training process fits the algorithm's parameters around the training examples to become a model. The final adjusted parameters define the signal in the training data.

$$\text{THE MODEL} = \text{ALGORITHM} + \text{TRAINING DATA}$$

The unadjusted knobs are **parameters**. The adjusted knobs are **fitted parameters**.

### 7.3 The Problem of Overfitting

Fitting the parameters only according to the training dataset could make the model only specific to the training sample pattern which was used to build it. This could result in a problem known as **Over Fitting**, because other data out there differ from the training data.

Making a ML model suitable to predict data points other than training unlocks the model from being specific to the training data, becoming a **General** model.

### 7.4 Achieving Generalisation

One way to a generalised model is to estimate how well the model will do on other data. The estimation is done by carrying out training and testing on different datasets. In the process the parameters will be adjusted multiple times (**Tuned**) to estimate a final model with average adjusted parameters.

```mermaid
flowchart LR
    A["Dataset 1"] --> M1["MODEL(1)"]
    B["Dataset 2"] --> M2["MODEL(2)"]
    C["Dataset 3"] --> M3["MODEL(3)"]
    M1 --> F["FINAL AVERAGED MODEL<br>with averaged parameter adjustment"]
    M2 --> F
    M3 --> F
```

### 7.5 K-Fold Cross Validation -- What Does It Do?

In K-Fold Cross Validation (e.g., K=10), the data is divided into K equal folds. The process runs K times. In each run, one fold is used as the test set and the remaining K-1 folds are used for training. Each fold gets to be the test set exactly once. After all K runs, a final averaged model is produced.

```mermaid
flowchart TD
    subgraph CV["10-Fold Cross Validation"]
        R1["Run 1: Train on Folds 2-10, Test on Fold 1 -> MODEL(1)"]
        R2["Run 2: Train on Folds 1,3-10, Test on Fold 2 -> MODEL(2)"]
        R3["..."]
        R10["Run 10: Train on Folds 1-9, Test on Fold 10 -> MODEL(10)"]
    end
    CV --> F["FINAL AVERAGED MODEL"]
```

---

## 8. Validation vs Testing

### 8.1 The Difference

A **Validation set** is a set of examples used for tuning the parameters of a classifier (estimating best parameters). This is what happens inside K-Fold Cross Validation.

A **Test set** is a set of examples used only to assess the performance of a fully-fitted classifier (How well will it do on predicting new real-world data). This is done using a Supplied Test Set or a Percentage Split.

> [!important] Validation is for tuning/optimising the model. Testing is for final performance assessment on unseen data.

---

## 9. Parameters vs Hyperparameters

### 9.1 Definitions

**Model's Learnable Parameters (or simply "parameters")** are the configurations of a model which are internal to the model. They are estimated/learned during training. Parameters are essential for making predictions.

**Hyperparameters** are the explicitly specified parameters by the data scientist that control the training process. Hyperparameters are essential for optimising the model. They are set before training begins and are not learned from the data.

### 9.2 Examples

**Logistic Regression:**

- **Learnable Parameters:** The coefficients (betas) in the logistic regression equation: $\hat{P} = \frac{e^{(\beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_3)}}{1 + e^{(\beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_3)}}$
- **Hyperparameter:** The regularization penalty term **C**. Logistic Regression can sometimes suffer from overfitting and poor generalisation to new data. Regularization is a technique that can help mitigate these issues and improve the performance of LR models. Regularization adds a penalty term C. By adding a penalty term to the objective function, regularization helps to reduce the complexity of the model and prevent it from fitting the training data too closely. A high value of C tells the model to give more weight to the training data. A lower value of C will indicate the model to give complexity more weight at the cost of fitting the data.

**K-Nearest Neighbours:**

- KNN needs to know how many neighbours to take a majority vote from. The term **K** in KNN is a hyperparameter that controls the prediction process. A low value of K tells the model to give more weight to smaller portions of training data. A higher value of K indicates the model has more complexity and more weight to a larger portion of the training dataset. Changing the value of K can improve or deteriorate the performance of the KNN model. Setting the correct K prevents the model from fitting the training data too closely.
- Also, choosing the type of distance calculated in K-Nearest Neighbours is called a **"metric" hyperparameter**.

**KNN Hyperparameters include:** The value of K, the distance weight, the type of distance used, and applying data scaling (Y/N).

---

## 10. Hyperparameter Tuning with Nested Cross-Validation

### 10.1 Why Nested Cross-Validation?

Nested cross-validation (CV) is often used to train a model in which hyperparameters also need to be optimised. Nested CV estimates the generalisation error of the underlying model and its (hyper)parameter search, e.g., GridSearchCV.

### 10.2 How It Works

The **outer cross-validation** is performed to estimate predictability of the data. In each iteration, data are divided into training and test sets. Before training, another (**inner**) cross-validation loop is used to optimise hyperparameters.

```mermaid
flowchart TD
    subgraph Outer["Outer CV (K=10) -- Estimates Performance"]
        O1["Outer Fold 1: Test on Fold 1, Train on Folds 2-10"]
        O2["Outer Fold 2: Test on Fold 2, Train on Folds 1,3-10"]
        O10["...Outer Fold 10"]
    end
    subgraph Inner["Inner CV (K=5) -- Tunes Hyperparameters"]
        I1["Inner Fold 1"]
        I2["Inner Fold 2"]
        I3["Inner Fold 3"]
        I4["Inner Fold 4"]
        I5["Inner Fold 5"]
    end
    O1 --> Inner
    Inner --> BP["Best Hyperparameters"]
    BP --> O1
```

In regular K-Fold Cross Validation, the data is split into K outer folds. In Nested Cross-Validation, within each outer fold's training data, an additional inner K-Fold Cross Validation is performed to find the best hyperparameters. The outer loop then evaluates the model with those best hyperparameters on the outer test fold. This provides an unbiased estimate of the model's generalisation performance including the hyperparameter selection process.

---

## 11. Summary of Key Concepts

|Concept|Description|
|---|---|
|Training|Using historical data to fit model parameters|
|Testing|Evaluating model on unseen data|
|Predicting|Deploying model to estimate future unknown values|
|Overfitting|Model is too specific to training data, poor generalisation|
|Generalisation|Model performs well on new unseen data|
|Parameters|Internal model values learned during training (e.g., betas)|
|Hyperparameters|External settings specified before training (e.g., K, C)|
|Cross-Validation|Repeatedly train/test on different folds to estimate performance|
|Nested CV|Inner CV for hyperparameter tuning, outer CV for performance estimation|
|Naive Bayes|Probabilistic classifier using Bayes theorem with independence assumption|
|Laplace Smoothing|Adding alpha to counts to avoid zero probability problem|
|KNN|Lazy learner that classifies based on majority vote of K nearest neighbours|
|Lazy Learner|Stores data, computes at prediction time (KNN)|
|Eager Learner|Builds model at training time (NB, LR, SLR)|
