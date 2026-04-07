## 1. Algorithms vs Models

An algorithm is a procedure used for solving a problem or performing a computation. Algorithms act as an exact list of instructions that conduct specified actions step by step in either hardware- or software-based routines.

Models are well-defined computations formed as a result of an algorithm that takes some value, or set of values, as input and produces some value, or set of values as output.

> [!important] Key Distinction
> 
> - An **algorithm** is the procedure/recipe.
> - A **model** is the result of running that algorithm on data (i.e., the algorithm with its parameters estimated/fitted).
> - Assigning (estimating) the algorithm's parameters results in a model. This is also called **fitting**, **training**, or **learning**.

---

## 2. Solving Real-World Problems with Data Science

To solve a real-world problem with data science, the following are needed:

1. A **purpose or problem Y** -- called the **dependent variable** because its solution depends on $X_1, X_2, X_3, \ldots, X_n$ which are called **independent variables**.
2. An **algorithm** to build a model to solve the problem.
3. **Historical observations** (previous knowledge) -- in other words, **recorded DATA** -- for the algorithm to learn from.

The process of assigning (estimating) the algorithm's parameters results in a model. This is also called **fitting** or **training** the algorithm, or **learning**.

---

## 3. Learning Types Based on Outcome Data

### 3.1 Classification

When the dependent variable Y has **categorical values** (e.g., Y = {Sick, Healthy}), the purpose is to train an algorithm to predict which **class** (group) a new observation belongs to. This is **classification learning**.

**Examples of Classification Algorithms:**

- Logistic Regression (LR)
- K-Nearest Neighbours (KNN)
- Support Vector Machines (SVM)
- Naive Bayes (NB)
- Decision Tree Classification (DT)
- Random Forest Classification (RF)

**Real-world example:** Email Spam Detection -- the model is trained on millions of emails on different parameters, and whenever it receives a new email, it identifies whether the email is spam or not.

Classification is a process of finding a function which helps in dividing the dataset into classes (groups) based on different parameters. The task of the classification algorithm is to find the mapping function to map the input (x) to the **discrete** output (y).

### 3.2 Regression

When the dependent variable Y has **continuous values** (e.g., Y = viral load in copies, Y = [10, 100]), the purpose is to train an algorithm to predict continuous numeric output. This is **regression learning**.

**Examples of Regression Algorithms:**

- Linear Regression
- Multiple Linear Regression
- Support Vector Regressor
- Regression Trees
- Random Forest Regressor

**Real-world example:** Sales forecasting -- the model is trained on past data, and once the training is completed, it can predict sales for future days.

Regression is a process of finding the associations between dependent and independent variables. It helps in predicting continuous variables such as market trends, house prices, etc. The task of the Regression algorithm is to find the mapping function to map the input variable (x) to the **continuous** output variable (y).

### 3.3 Classification vs Regression Summary

Both Regression and Classification algorithms are **Supervised Learning** algorithms. Both are used for prediction in Machine Learning and work with **labelled datasets**.

|Feature|Classification|Regression|
|---|---|---|
|Output type|Categorical/Discrete (Nominal or Ordinal)|Continuous/Numeric|
|Examples of output|Male/Female, True/False, Spam/Not Spam|Price, Salary, Age|
|Model name|Classifier|Regressor|

```mermaid
graph TD
    A[Supervised Learning] --> B[Classification]
    A --> C[Regression]
    B --> D[Categorical Y]
    C --> E[Continuous Y]
    D --> F["e.g. Sick/Healthy, Spam/Not Spam"]
    E --> G["e.g. Price, Salary, Viral Load"]
```

---

## 4. Supervised Learning

It is called **supervised** because fitting the model's parameters depends on Y. This means that Y **governs (supervises)** the fitting of data (learning).

### 4.1 Training Phase (Learning)

```mermaid
graph LR
    A[Training Data<br>with Labels Y] -->|Fit| B[Algorithm<br>Learner]
    B -->|Set Parameters| C[Model]
    
    subgraph Classification
    A1[Training Data + Categorical Y] -->|Fit| B1[Classification Algorithm]
    B1 -->|Set Parameters| C1[Classification Model<br>Classifier]
    end
    
    subgraph Regression
    A2[Training Data + Continuous Y] -->|Fit| B2[Regression Algorithm]
    B2 -->|Set Parameters| C2[Regression Model<br>Regressor]
    end
```

### 4.2 Prediction Phase (Testing)

Once the model is trained, it can be used to make predictions on **new, unseen test data**.

```mermaid
graph LR
    subgraph Classification Prediction
    T1[New Test Data<br>no Y column] -->|Test| M1[Classification Model<br>Classifier]
    M1 --> P1[Predicted Y<br>Health Status]
    end
    
    subgraph Regression Prediction
    T2[New Test Data<br>no Y column] -->|Test| M2[Regression Model<br>Regressor]
    M2 --> P2[Predicted Y<br>Viral Load]
    end
```

---

## 5. Overfitting, Underfitting, and Generalisation

### 5.1 Key Definitions

- **Signal:** The true underlying pattern of the data that helps the ML model to learn from the data.
- **Noise:** Unnecessary and irrelevant data that reduces the model's performance.
- **Bias:** How assumptive the model is when making predictions. It is the difference between predicted values and actual values. High bias = oversimplifying the algorithm.
- **Variance:** How much the model accounts for smaller changes in the data. High variance = the model is memorising the training data.

### 5.2 Overfitting

Overfitting occurs when a machine learning model tries to cover all the data points, or more than the required data points present in the given dataset.

- The model starts capturing **noise** and inaccurate values, which reduces efficiency and accuracy.
- The overfitted model has **low bias** and **high variance**.
- The more we train our model, the more chances of overfitting.
- Overfitting is the main problem that occurs in **supervised learning**.

**Symptom:** Very high accuracy on training data, poor predictions on unseen test data.

### 5.3 Underfitting

Underfitting occurs when the model is too simple and cannot capture the underlying pattern in the data.

- The underfitted model has **low variance** and **high bias**.

**Symptom:** Low prediction accuracy on training data AND poor predictions on unseen test data.

### 5.4 Generalisation (Good Fit / Optimal Fitting)

The main goal of each machine learning model is to **generalise well**. Generalisation defines the ability of an ML model to provide a suitable output by adapting to a given set of unknown input. After providing training on the dataset, it can produce reliable and accurate output.

Underfitting and overfitting are the two terms that need to be checked for the model's performance and whether the model is generalising well or not.

```mermaid
graph LR
    subgraph Model Fitting Spectrum
    A[Underfitting<br>Too Simple<br>High Bias, Low Variance] --- B[Optimal Fitting<br>Good Generalisation<br>Balance of Bias and Variance] --- C[Overfitting<br>Too Complex<br>Low Bias, High Variance]
    end
```

---

## 6. Simple Linear Regression Algorithm

One independent variable **X** is used to model the dependent (continuous) variable **Y**.

### 6.1 The Equation

$$Y_i = \beta_0 + \beta_1 X_i$$

Where:

- $Y_i$ = **Dependent Variable** (what you are trying to predict)
- $\beta_0$ = **Constant / Intercept** (the point where the straight line crosses the Y-axis)
- $\beta_1$ = **Slope / Coefficient** (determines how a one-unit change in X affects Y)
- $X_i$ = **Independent Variable** (the variable that affects Y)

### 6.2 Understanding the Components

**The dependent variable (DV):** The variable you try to understand (predict) in terms of its dependence on another variable.

- Example: How is your body fat level affected by how many hours you jog every week? (Body fat = DV)
- Example: How does your GPA change in relation to studying hours? (GPA = DV)

**The independent variable (IV):** The variable that affects the dependent variable.

- In the examples above: jogging hours and studying hours are the IVs.

**The constant $\beta_0$:** The point where the straight line intersects (crosses) the Y-axis. It represents the value of Y when X = 0.

- Example: In a salary-experience model, $\beta_0$ = 30k means that with zero experience, starting salary is $30,000.

**The coefficient $\beta_1$:** Determines how a one-unit change in the IV can affect the DV. It acts as a middleman between the DV and IV because the rate of change in the IV can often not be in proportion to the change in the DV.

- Example: $\beta_1$ is the rate of increase in salary with every additional year of experience.

### 6.3 Example: Salary and Experience

$$\text{Salary} = \beta_0 + \beta_1 \times \text{Experience}$$

With the constant at 30k: when you start off without any experience, the salary starts at $30,000. This is the basic point from which the changes take place.

### 6.4 Finding the Best Fitting Line (Least Squares)

The "best fitting" line is found by minimising the sum of squared residuals:

$$\sum (y_i - \hat{y}_i)^2 \rightarrow \text{min}$$

Where:

- $y_i$ = actual observed value
- $\hat{y}_i$ = predicted value from the model (point on the line)

The difference between the actual observation and the model's prediction is called the **residual**. You measure each residual, square them all, sum them up, and then find the line that minimises this sum.

### 6.5 Predicting with the Model

To predict salary for a given experience:

1. Mark the experience value on the X-axis.
2. Link it to the regression line.
3. Project horizontally to the Y-axis to derive the predicted salary.

---

## 7. Multiple Linear Regression Algorithm

Multiple independent variables $X_1, X_2, X_3, \ldots, X_N$ are used to model the dependent (continuous) variable **Y**.

### 7.1 The Equation

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \ldots + \beta_i X_i$$

Where:

- $Y$ = Dependent variable
- $\beta_0$ = Intercept
- $\beta_i$ = Slope for $X_i$
- $X_i$ = Independent variable

### 7.2 Example: MPG Prediction

$$\text{MPG} = \beta_0 + \beta_1 \times \text{Weight} + \beta_2 \times \text{Horsepower}$$

We use the multiple linear regression model when dealing with a dependent variable affected by more than one factor. For example, petrol consumption (MPG) can be affected by the load weight of the vehicle and the horsepower of the engine. In this case, multiple linear regression draws a **surface** (plane) instead of a line.

---

## 8. Logistic Regression Algorithm

> [!warning] Important Logistic regression is used to model a **categorical** dependent variable (Y), so it is a **classifier, not a regressor**, despite having "regression" in its name.

It is named "Logistic Regression" because its underlying technique is quite the same as Linear Regression (it fits a line). The term "Logistic" is taken from the **Logit function** (S-shaped curve line) used in this classification modelling method.

### 8.1 Why Not Use a Straight Line for Classification?

Consider a customer acquisition example: a company sends emails to customers trying to persuade them to buy products. The Y-axis has only two values: 0 (declined) and 1 (purchased). If you fit a straight line, it extends below 0 and above 1. But since we are modelling **probability**, values must fall between 0 and 1.

### 8.2 The Logistic (Sigmoid) Function

The solution is to "twist" the straight line to fit within the 0-1 boundaries using the **sigmoid function**:

$$p = \frac{1}{1 + e^{-(b_0 + b_1 x)}}$$

Or equivalently:

$$\hat{p} = \frac{e^{(\beta_0 + \beta_1 x_1)}}{1 + e^{(\beta_0 + \beta_1 x_1)}}$$

This produces an S-shaped curve that is bounded between 0 and 1, making it suitable for modelling probabilities.

### 8.3 From Probability to Prediction

Logistic Regression is a **probabilistic algorithm** (probability-based algorithm). Instead of directly predicting each customer's action, it calculates the probabilities.

To convert probability to a prediction:

1. Draw a threshold line (usually at **50% / 0.5**).
2. If the customer's probability is **below 0.5**, predict $\hat{y} = 0$ (won't buy).
3. If the customer's probability is **above 0.5**, predict $\hat{y} = 1$ (will buy).

```mermaid
graph TD
    A[Input X] --> B[Compute Linear Combination<br>z = b0 + b1*x]
    B --> C[Apply Sigmoid Function<br>p = 1 / 1+e^-z]
    C --> D{p >= 0.5?}
    D -->|Yes| E["Predict Class 1 (y=1)"]
    D -->|No| F["Predict Class 0 (y=0)"]
```

### 8.4 Example: Customer Acquisition by Age

Age groups are lined up along the X-axis. Each age group is projected onto the regression curve to get fitted values. These are then projected onto the Y-axis to get a probability between 0 and 1.

For example:

- Age 20: p = 0.7% (very unlikely to purchase)
- Age 30: p = 23%
- Age 40: p = 85%
- Age 50: p = 99.4% (very likely to purchase)

### 8.5 Applications and Characteristics

Logistic regression is probably the most widely used general-purpose classifier. It is very scalable and can be very fast to train. It is used for:

- Spam filtering
- News message classification
- Web site classification
- Disease classification

The only caveat is that it can **overfit on very sparse data**, so it is often used with **Regularization** (provided by sklearn).

### 8.6 General Multi-Feature Logistic Regression

$$\hat{y} = b_1 \cdot x_1 + b_2 \cdot x_2 + \ldots + b_k \cdot x_k + a$$

$$f(z) = \frac{1}{1 + e^{-z}} = \frac{1}{1 + e^{-(b_1 \cdot x_1 + \ldots + b_k \cdot x_k + a)}}$$

---

## 9. Practical Lab: Setting Up the Environment (Google Colab)

### 9.1 Basic Python in Colab

```python
print('Hello, Welcome to your Machine Learning Module')
```

Running code: select "Run cell" button or press `Ctrl + Enter` (Windows) / `Command + Enter` (Mac).

```python
print('Hello, Welcome to your Machine Learning Module')
x = 12
y = 0
z = x + y
print('adding', x, ' to', y, 'is', z)
```

### 9.2 Environment Configuration and Package Installation

To check the environment configuration:

```python
!cat /proc/cpuinfo
```

To install packages:

```python
!pip install pandas
```

> [!note] Coursework Tip When the task asks for the code output, paste only the output from the output cell, NOT the code cell. If the coursework task asks for the code block or line, this is copied from the code cell.

---

## 10. Practical Lab: Data Manipulations with Pandas

### 10.1 Loading Data

Pandas is a powerful, fast, and open-source library built on NumPy. It is used for data manipulation and real-world data analysis in Python. Features include easy handling of missing data, flexible reshaping and pivoting of data sets, and size mutability.

```python
# Importing pandas library
import pandas as pd

# Loading data into a DataFrame
data_frame = pd.read_csv('/content/Mall_Customers.csv')
```

> [!tip] File Path You must find the file path in the Colab environment. Hover over your data file in the expanded file sidebar, click on the "Kebab menu" icon, then select "Copy path", then paste it in the `read_csv` function argument.

### 10.2 Accessing Data (Viewing Rows)

```python
# Displaying first five rows (default)
data_frame.head()

# Displaying last five rows (default)
data_frame.tail()

# First n rows
data_frame.head(n)

# Last n rows
data_frame.tail(n)
```

### 10.3 Viewing Column Names

```python
list(data_frame.columns)
```

### 10.4 Checking Data Types

Having correct data types is critical to machine learning. Every ML algorithm processes a range of variables with specific data types; without the correct data types, the ML algorithm throws an error.

```python
data_frame.info()
```

### 10.5 Descriptive Statistics

The `describe()` function outputs descriptive statistics including count, mean, std, min, max, and percentiles for numeric data. For object data (categorical values), it includes count, unique, top, and freq.

```python
# For numeric columns
data_frame.describe()

# For categorical/object columns
data_frame.describe(include='object')
```

### 10.6 Dataset Dimensions

When asked about data dimensions, you are asked about the number of rows (instances) and columns (features).

```python
data_frame.shape
```

### 10.7 Finding Missing Values

```python
# Number of missing values per column
data_frame.isnull().sum()

# Percentage of missing values per column
data_frame.isna().sum() / len(data_frame) * 100
```

### 10.8 Removing Rows (Instances)

```python
# Remove a single row by index
data_frame.drop(4, inplace=True)

# Remove multiple rows by index
data_frame.drop(data_frame.index[[1, 3]], inplace=True)
```

### 10.9 Removing Columns (Variables)

Not all variables are useful for analysis. To remove unnecessary variables:

```python
# Remove a single column
data_frame.drop('CustomerID', axis=1, inplace=True)

# Remove multiple columns
data_frame.drop(['Gender', 'Age'], axis=1, inplace=True)
```

> [!info] inplace Parameter When using `inplace=True`, the changes are committed directly to the data frame. Without it, the function returns a new modified data frame but the original remains unchanged.

### 10.10 Renaming Columns

```python
data_frame.rename(
    {'CustomerID': "ID", 'Gender': "Sex", 'Annual Income (k$)': "Salary"},
    axis=1,
    inplace=True
)
```

### 10.11 Encoding Categorical Values

Some ML algorithms cannot process categorical variables in string format.

**Method 1: Manual Mapping with `map()`**

```python
data_frame['Sex'] = data_frame['Sex'].map({'Male': 1, 'Female': 2})
```

**Method 2: Automatic Encoding with `LabelEncoder()`**

```python
from sklearn import preprocessing

label_encoder = preprocessing.LabelEncoder()
data_frame['Sex'] = label_encoder.fit_transform(data_frame['Sex'])
```

> [!warning] Difference Between map() and LabelEncoder()
> 
> - `map()`: You define the exact mapping (Male=1, Female=2).
> - `LabelEncoder()`: Encodes based on **alphabetical order** (Female=0, Male=1 because F comes before M).

### 10.12 Filtering Data

Filtering is useful if you identify a range of values that are errors or not required for analysis.

```python
# Rename to remove spaces
data_frame.rename({'Spending Score (1-100)': "Spending_Score"}, axis=1, inplace=True)

# Filter customers with spending score below 70
low_spenders_data = data_frame[data_frame.Spending_Score < 70]
low_spenders_data.describe()

# Combine multiple conditions
# High earners (above average salary) with low spending scores (below 70)
high_earners_low_spenders_data = data_frame[
    (data_frame.Salary > 59.76) & (data_frame.Spending_Score < 70)
]
high_earners_low_spenders_data.describe()
```

### 10.13 Variable Construction

Creating new variables from existing ones:

```python
# Simple constant column
data_frame['NewColumn'] = 1

# Creating a derived column using a function
def satisfaction(value):
    if value > 70:
        return "Satisfied"
    else:
        return "Unsatisfied"

data_frame['Customer_Satisfaction'] = data_frame['Spending_Score'].apply(satisfaction)
```

> [!tip] Displaying All Rows Pandas truncates output by default. To display more:
> 
> ```python
> pd.set_option('display.max_rows', 500)
> pd.set_option('display.max_columns', 500)
> pd.set_option('display.width', 150)
> ```

### 10.14 Saving the Prepared Dataset

```python
# Save without row indices
data_frame.to_csv(r'/content/Prepared_Mall_Customers.csv', index=False)
```

> [!warning] Download Your Data Google Colab deletes all datasets upon exit for privacy and legality. You must download your clean dataset to your local machine from the expanded File sidebar.

---

## 11. Data Exploration and Visualisation

Visualising your variables is a great way to spot issues in your data. You can use a library called `plotly` and its `express` package.

```python
import plotly.express as px
import pandas as pd

data = pd.read_csv('/content/Prepared_Mall_Customers.csv')
```

### 11.1 Univariate Data Visualisations

"Uni" means "one" -- a single variable is visualised.

**Histogram** (for numeric/continuous variables):

```python
Spending_Score_fig = px.histogram(data, x='Spending_Score')
Spending_Score_fig.show()
```

**Bar Plot** (for categorical/object-type variables):

```python
Customer_Satisfaction_fig = px.bar(data, x='Customer_Satisfaction')
Customer_Satisfaction_fig.show()
```

> [!note] Histograms vs Bar Plots
> 
> - **Histograms:** For numeric (continuous) variables like integers and floats.
> - **Bar Plots:** For categorical variables (object data type variables).

### 11.2 Bivariate Data Visualisations

"Bi" means "two" -- two variables are visualised to see if there is any association between them.

**Scatter Plot:**

```python
Age_Salary_Association_fig = px.scatter(x=data['Spending_Score'], y=data['Salary'])
Age_Salary_Association_fig.show()
```

**Stacked Histogram:**

```python
Spending_Score_Satisfaction_fig = px.histogram(
    data, x='Age', color='Customer_Satisfaction'
)
Spending_Score_Satisfaction_fig.show()
```

**Overlaid Histogram** (with translucent colours for better visibility):

```python
Spending_Score_Satisfaction_fig = px.histogram(
    data, x='Age', color='Customer_Satisfaction', barmode='overlay'
)
Spending_Score_Satisfaction_fig.show()
```

**Stacked Bar Chart** (numeric + categorical):

```python
Spending_Score_Satisfaction_fig = px.bar(
    data, x='Customer_Satisfaction', color='Salary'
)
Spending_Score_Satisfaction_fig.show()
```

**Stacked Bar Chart** (categorical + categorical):

```python
data['Sex'] = data['Sex'].map({1: 'Male', 0: 'Female'})
Spending_Score_Satisfaction_fig = px.bar(
    data, x='Customer_Satisfaction', color='Sex'
)
Spending_Score_Satisfaction_fig.show()
```

**Clustered (Grouped) Bar Chart:**

```python
Spending_Score_Satisfaction_fig = px.histogram(
    data, x='Age', color='Customer_Satisfaction', barmode="group"
)
Spending_Score_Satisfaction_fig.show()
```

### 11.3 Multivariate Data Visualisations

"Multi" means more than two variables combined in one plot to find associations/interestingness between all of them.

```python
Age_Salary_Satisfaction_fig = px.scatter(
    data, x="Age", y="Salary", color="Customer_Satisfaction"
)
Age_Salary_Satisfaction_fig.show()
```

---

## 12. Finding Outliers and Extreme Values

Outliers and extreme values are inconsistent values within the dataset. The outlier data points vary greatly from the expected values -- either being much larger or significantly smaller. They can result from human error in data entry or collection, faulty equipment, poor data sampling, or they can indicate a true anomaly or phenomenon.

A data scientist should use various techniques to visualise and identify outliers before deciding whether they should be dropped, kept, or modified.

### 12.1 Setup: Load and Prepare Data

```python
data = pd.read_csv('/content/Prepared_Mall_Customers.csv')
data.describe().transpose()

# Drop unnecessary variables
df = data.drop(columns=(['ID', 'NewColumn']))
df.describe()
```

> [!question] Why did Customer_Satisfaction disappear from describe()? Because `describe()` by default only shows **numeric** columns. `Customer_Satisfaction` is a categorical (object) column.

### 12.2 Method 1: Using describe() Summary Statistics

By looking at the stats: if the **max** value is much larger than the **mean**, this is an indication that the max value could be an outlier. The mean is sensitive to outliers.

Example: max Salary is $137k, more than twice its mean of $61k.

### 12.3 Method 2: Using Data Visualisation

**a) Histogram:**

```python
Salary_fig = px.histogram(df, x='Salary')
Salary_fig.show()
```

Look for values at the extreme ends of the tail of the distribution.

**b) Box Plot:**

Box plots are useful because they show minimum and maximum values, the median, and the interquartile range. Outliers are shown as individual points beyond the whiskers (fences).

```python
Age_fig = px.box(df, x='Age')
Age_fig.show()

Salary_fig = px.box(df, x='Salary')
Salary_fig.show()
```

**c) Scatter Plot** (for multivariate outliers):

```python
Age_Salary_Scatter_fig = px.scatter(x=df['Age'], y=df['Salary'])
Age_Salary_Scatter_fig.show()
```

### 12.4 Method 3: IQR Statistical Method

Since the data does not follow a normal distribution, we use the **Interquartile Range (IQR)** method.

Outlier data points are those falling:

- **Below** $Q1 - 1.5 \times IQR$
- **Above** $Q3 + 1.5 \times IQR$

Where:

- $Q1$ = 25th percentile
- $Q3$ = 75th percentile
- $IQR = Q3 - Q1$

```python
def find_outliers_IQR(df):
    q1 = df.quantile(0.25)
    q3 = df.quantile(0.75)
    IQR = q3 - q1
    outliers = df[((df < (q1 - 1.5 * IQR)) | (df > (q3 + 1.5 * IQR)))]
    return outliers

outliers = find_outliers_IQR(df['Salary'])
print("number of outliers: " + str(len(outliers)))
outliers
```

### 12.5 Removing Outliers

```python
# Drop by index
df.drop(df.index[[199, 198]], inplace=True)

# Verify removal
outliers = find_outliers_IQR(df['Salary'])
print("number of outliers: " + str(len(outliers)))
df.describe().transpose()
```

---

## 13. Mitigating Missing Data

### 13.1 Detecting Missing Values

```python
# Boolean matrix of missing values (True = missing)
df.isnull()

# Count of missing values per column
df.isnull().sum()

# Percentage of missing data per variable
df.isna().sum() / len(data_frame) * 100
```

### 13.2 Method 1: Complete Case Analysis (Deletion)

Delete records containing missing values. Pay attention to the portion of missing data -- excessive removal can bias your analysis. Typically, removal of **5% or less** of data points with missing values is acceptable.

```python
df_Complete_Case = data_frame.dropna()
```

> [!note] After dropping, you may notice missing indexes due to the removal of rows.

### 13.3 Method 2: Simple Imputation (Mean, Median, or Mode)

Following the same 5% condition. Calculate the statistic for the variable and fill in the missing values.

```python
Mean_Salary = df['Salary'].mean()
Mean_Spending_Score = df['Spending_Score'].mean()
Mean_Age = df['Age'].mean()

df['Salary'].fillna(Mean_Salary, inplace=True)
df['Spending_Score'].fillna(Mean_Spending_Score, inplace=True)
df['Age'].fillna(Mean_Age, inplace=True)

# Verify no missing values remain
df.isna().sum() / len(df) * 100
```

### 13.4 Saving the Clean Dataset

```python
df.to_csv(r'/content/Clean_Mall_Customers.csv', index=False)
```

---

## 14. Data Scaling

### 14.1 Why Scale Data?

When variables have very different magnitudes (scales), this can affect the performance of certain machine learning algorithms. For example:

- "Age" values vary in double digits
- "Travel_Distance_meters" values vary in four digits
- "Dependents" values vary in a single digit

The mean, minimum, maximum, and standard deviation values for all three columns are very different. This unscaled dataset is not suitable for processing by some statistical algorithms.

### 14.2 Data Merge (Combining Datasets)

Before scaling, you may need to merge datasets. If additional data about the same customers exists in a separate file, merge them on a common key.

```python
import pandas as pd

df1 = pd.read_csv('/content/Mall_Customers.csv')
df2 = pd.read_csv('/content/Mall_Customers_Additional.csv')

# Merge on common column
Merged_Mall_df = df1.merge(df2, on='CustomerID')
Merged_Mall_df.head()

# Save merged dataset
Merged_Mall_df.to_csv("Merged_Mall_Data.csv", index=False)
```

### 14.3 Standard Scaling (Standardisation / Z-Score)

Several ML algorithms (like linear regression, SVMs) assume all features are **centred around 0** and have **unit variances**.

Standard scaling subtracts the mean from all data points and divides by the standard deviation:

$$z = \frac{x - \mu}{\sigma}$$

```python
from sklearn.preprocessing import StandardScaler

# Drop non-numeric and unnecessary columns
df_numeric = df.drop(columns=(['CustomerID', 'Gender']))

ss = StandardScaler()
df_scaled = ss.fit_transform(df_numeric)

# Convert back to DataFrame
df_scaled = pd.DataFrame(df_scaled, columns=df_numeric.columns)
df_scaled.head()

# Check statistics -- means should be ~0, std should be ~1
df_scaled.describe()
```

### 14.4 Min-Max Scaling (Normalisation)

Normalises the data between **0 and 1** by subtracting the minimum value and dividing by the range (max - min):

$$x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

Commonly used when the maximum and minimum values are known (e.g., image pixels with values between 0 and 255).

```python
from sklearn.preprocessing import MinMaxScaler

mms = MinMaxScaler()
df_mms = mms.fit_transform(df_numeric)

# Convert back to DataFrame
df_mms = pd.DataFrame(df_mms, columns=df_numeric.columns)
df_mms.head()

# Check statistics -- min should be 0, max should be 1
df_mms.describe()
```

> [!info] Other Scaling Methods to Explore
> 
> - Mean Scaling
> - Maximum Absolute Scaling
> - Median and Quantile Scaling
> - Robust Scaler
> - Log Scaling

---

## 15. The Mall Customers Dataset

This is the dataset used throughout the tutorials. Here is its structure:

### 15.1 Original Dataset: `Mall_Customers.csv`

|Column|Description|
|---|---|
|CustomerID|Unique customer identifier|
|Gender|Male / Female|
|Age|Customer age|
|Annual Income (k$)|Annual income in thousands of dollars|
|Spending Score (1-100)|Score assigned by mall based on spending behaviour|

> [!note] Data Quality Issues The dataset contains **missing values** in some columns (Age, Annual Income, Spending Score) that need to be addressed during data preparation.

### 15.2 Additional Dataset: `Mall_Customers_Additional.csv`

|Column|Description|
|---|---|
|CustomerID|Unique customer identifier (join key)|
|Travel_distance_meters|Distance travelled to the mall in meters|
|Dependents|Number of dependents|

### 15.3 Prepared Dataset: `Prepared_Mall_Customers.csv`

After preparation, the dataset has been transformed:

- `CustomerID` renamed to `ID`
- `Gender` renamed to `Sex` and encoded (Male=1, Female=0)
- `Annual Income (k$)` renamed to `Salary`
- `Spending Score (1-100)` renamed to `Spending_Score`
- `NewColumn` added (constant value of 1)
- `Customer_Satisfaction` constructed from Spending_Score (>70 = "Satisfied", else = "Unsatisfied")

---

## 16. Data Preparation Pipeline Summary

```mermaid
graph TD
    A[Raw Dataset] --> B[Load with pd.read_csv]
    B --> C[Explore: head, info, describe, shape]
    C --> D[Rename Columns]
    D --> E[Encode Categorical Variables]
    E --> F[Remove Unnecessary Variables]
    F --> G[Handle Missing Values<br>dropna or fillna]
    G --> H[Detect and Handle Outliers<br>IQR method / Box plots]
    H --> I[Construct New Variables]
    I --> J[Filter Data if Needed]
    J --> K[Merge Additional Data if Available]
    K --> L[Scale Features<br>StandardScaler or MinMaxScaler]
    L --> M[Save Prepared Dataset<br>to_csv]
```

---

## Appendix A: Google Colab Keyboard Shortcuts

| Action                    | Shortcut       |
| ------------------------- | -------------- |
| Move cell up              | `Ctrl+M K`     |
| Move cell down            | `Ctrl+M J`     |
| New cell below            | `Ctrl+M B`     |
| New cell above            | `Ctrl+M A`     |
| Delete cell               | `Ctrl+M D`     |
| Convert text to code cell | `Ctrl+M Y`     |
| Convert code to text cell | `Ctrl+M M`     |
| Replace within cell       | `Ctrl+Shift+H` |
| Replace within notebook   | `Ctrl+H`       |
| Command palette           | `Ctrl+Shift+P` |
| Copy cell                 | `Ctrl+M C`     |
| Cut cell                  | `Ctrl+M X`     |
| Paste cell below          | `Ctrl+M V`     |
| Undo last cell deletion   | `Ctrl+M Z`     |
| Interrupt execution       | `Ctrl+M I`     |
| Toggle line numbers       | `Ctrl+M L`     |
| Toggle output             | `Ctrl+M O`     |