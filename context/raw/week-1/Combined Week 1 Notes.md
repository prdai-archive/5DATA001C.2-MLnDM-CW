# Lecture 1: Machine Learning and Data Mining

**Instructor:** Dr Mahmoud Aldraimli  
**Email:** M.Aldraimli2@westminster.ac.uk  
**Office:** Copland Campus – 7th Floor, Office 7.118  
**Policy:** Open door policy – just come in

---

## Table of Contents

1. [Introduction to Data Mining](#introduction-to-data-mining)
2. [The Data Mining Process](#the-data-mining-process)
3. [Data Preparation Fundamentals](#data-preparation-fundamentals)
4. [Handling Missing Data](#handling-missing-data)
5. [Feature Scaling](#feature-scaling)
6. [Outliers and Extreme Values](#outliers-and-extreme-values)
7. [Tools: Google Collaboratory Environment](#tools-google-collaboratory-environment)
8. [Practical Data Manipulation with Pandas](#practical-data-manipulation-with-pandas)
9. [Machine Learning Modelling](#machine-learning-modelling)

---

## Introduction to Data Mining

### What is Data Mining?

Data mining refers to the extraction of valuable information from datasets. In casual terms, mining refers to the extraction of valuable minerals. In the 21st century, **data is the most expensive mineral**.

Through data mining, we extract useful information from a given dataset to:

- Extract patterns
- Identify relationships between variables

As Lord Kelvin stated, _"To measure is to know"_ – and in the pursuit of knowledge, **data is a collection of values that convey information**, describing quantity, quality, facts, and statistics that may be further interpreted.

### Where is Data Stored?

Data exists across multiple sources and locations:

- Databases (relational, NoSQL)
- Data warehouses
- Data lakes
- APIs and web services
- IoT devices and sensors

### Which Skills Do We Need?

To work effectively in data mining, you need expertise across multiple domains:

**Technical Skills:**

- Programming (Python, SQL, R)
- Statistics and mathematics
- Database management
- Data visualization

**Domain Skills:**

- Subject matter expertise
- Business acumen
- Problem-solving abilities
- Communication

**Soft Skills:**

- Critical thinking
- Documentation
- Collaboration
- Project management

---

## The Data Mining Process

### CRISP-DM Framework

There is a structured process flow for mining data. The **CRISP-DM** (Cross Industry Standard Process for Data Mining) framework is one of the most widely used methodologies, though other frameworks exist as alternatives.

The CRISP-DM process includes several phases:

1. **Business Understanding** – Define objectives and requirements
2. **Data Understanding** – Explore and analyze available data
3. **Data Preparation** – Clean and prepare data for modeling
4. **Modeling** – Build and evaluate models
5. **Evaluation** – Assess results against business objectives
6. **Deployment** – Implement solutions in production

---

## Data Preparation Fundamentals

### Why Data Preparation Matters

Data preparation is critical because:

```
Bad quality, wrong, or useless data 
    ↓
Machine Learning Entity
    ↓
Pointless, meaningless, biased, useless results
```

The quality of your data directly determines the quality of your machine learning results. As the saying goes: **garbage in, garbage out**.

### Data Preparation Steps

Data preparation involves:

- Cleaning data from errors and inconsistencies
- Handling missing values
- Removing duplicates
- Standardizing formats
- Scaling numerical features
- Removing or treating outliers
- Encoding categorical variables
- Feature engineering and selection

---

## Handling Missing Data

### Understanding Missingness

Missing data is one of the most common issues in real-world datasets. Missing values can occur as:

- Unobserved values
- Deleted values
- Removed values (considered errors)
- Unrecorded values
- Unobtainable values
- Unknown values
- Inaccessible values
- Lost values

### Investigating Missing Data

To properly handle missing data, understand three factors:

1. **The Cause of Missingness** – Why is the data missing?
2. **The Proportion of Missing Data** – How much is missing?
3. **The Pattern of Missing Data** – What is the structure of missingness?

### Types of Missingness

#### 1. Missing Completely at Random (MCAR)

The missing value has nothing to do with its assumed value and nothing to do with the values of other variables.

**Example:** A COVID test result is missing because the sample was damaged during collection. The fact that the result is missing has no relationship to the actual result.

**Severity:** Least on the scale of severity, but may affect a large portion of records.

#### 2. Missing at Random (MAR)

The tendency for a data point to be missing is not related to the missing data itself, but IS related to some of the observed data in the dataset.

**Example:** Certain professions may have missing income values. The missingness is related to the profession (observed variable), not the income itself.

**Severity:** Low on the scale of severity; affects a very small portion of records.

#### 3. Missing Not at Random (MNAR)

The data is missing due to unobserved data – factors we do not have or did not account for. We don't know the true reason.

**Example:** Customer service calls missing duration data. Perhaps the call was dropped from the queue or never answered, but we don't have that information.

**Severity:** Very high severity; likely to affect a large portion of records.

#### 4. Structured Missingness

A value is missing for a valid reason. The data is missing because it should not occur given the other variables.

**Example:** Non-smokers are missing the "number of cigarettes consumed per day" value because this variable is not applicable to them.

**Severity:** Moderate severity; affects a larger portion of records than MCAR.

### Missingness by Preference

#### Unit Non-Response

The **unit is the subject**. Missingness refers to the complete absence of a record's responses – the entire observation is missing.

**Impact on Analysis:**

- 10 records have complete data with no missingness
- Deleting records with any missing data means removing 16% of your data
- Has **less spread** (S) in a dataset
- Creates **high threat** (T) in complete case analysis

#### Item Non-Response

Missingness at a record level where the subject answered most of the questionnaire but skipped specific questions.

**Impact on Analysis:**

- Only 7 records have complete data (no missingness)
- Complete-case analysis means deleting 41% of your data – VERY BAD
- Has **larger spread** (S) in a dataset
- Has **less threat** (T) by retaining more records in complete case analysis

### Options for Dealing with Missing Data

#### 1. **Avoid** (Best Practice – Always Your First Choice)

If you are collecting data:

- Ensure you have a solid survey design
- Implement reliable collection procedures
- Establish proper data maintenance protocols
- If buying data, thoroughly check data sources and quality

**Considerations:**

- Domain knowledge
- Data volume
- Collection resources

#### 2. **Top-Up**

Include as many predictors as possible in your model so that the "missing at random" assumption is reasonable.

Alternatively:

- Add more records with observations (usually expensive)
- Gather additional data from alternative sources

#### 3. **Ignore**

Leave missing values out of your analysis by:

- Dropping variables with large missingness
- Deleting records with missing values
- Or both

**Important:** This approach can result in loss of valuable data and biased results.

#### 4. **Treat**

Find information or make reasonable assumptions to estimate missing values:

- Obtain reasonable parameter estimates about relationships between variables
- Provide the best guess for missing values based on available data

### Missing Data Treatment Methods

#### Deletion

The simplest approach – remove the problem by deleting incomplete data.

**Case-wise Deletion**

- Deletes any record (case) with a minimum of one missing observation in any variable
- Retains all other complete records
- Simple but can lose significant data

**Pair-wise Deletion**

- Discards records depending on the case study
- Records are retained based on completeness in target variables for specific analysis
- More flexible than case-wise deletion

**Variable Dropping**

- Removes an entire variable (column) for all records in the dataset
- Used when a variable has extensive missingness
- Results in loss of that feature entirely

#### Simple Imputation

Methods that substitute missing values with new observations based on simple or minimal assumptions.

**Simple Imputation Methods:**

- **Mean, Median, or Mode Imputation** – Replace missing values with the central tendency of the column
- **Logical-Rule & Information Imputation** – Use domain knowledge to fill values
- **Random Imputation** – Replace with random values from the distribution
- **LOCF (Last Observation Carried Forward)** – Use the last observed value
- **BOCF (Baseline Observation Carried Forward)** – Use the baseline value
- **Hot-deck Imputation** – Replace with values from similar observed records
- **Cold-deck Imputation** – Use predefined external values
- **Indicator Substitution** – Create indicators for missing values rather than imputing

#### Model-Based Imputation

Methods that use a predictive model to estimate missing observations.

**Process:**

1. Split the dataset into two subsets for the variable under evaluation
2. Subset 1: Contains only present (observed) observations – used to build the model
3. Subset 2: Contains all missing values that need substitution

**Model-Based Imputation Methods:**

- **Regression** – Fit a regression model on observed values to predict missing ones
- **Maximum Likelihood** – Use ML estimation to determine missing values
- **Expectation Maximisation (EM)** – Iterative approach to estimate parameters and missing values
- **Machine Learning (KNN)** – Use k-nearest neighbors to impute based on similar records
- **Hybrid Methods** – Combine multiple approaches
- **Multiple Imputation** – Create multiple plausible values for each missing observation

### Recommended Resources

For detailed implementation and practical considerations, refer to _"Missing Data"_ literature which covers:

- Detailed "HOW" for each technique mentioned
- Practical considerations for real-world scenarios
- Software options and tools

---

## Feature Scaling

### The Problem of Magnitude

Different features often have vastly different scales and units of measurement.

**Example Visualization:** Imagine two astronauts in space:

- Astronaut WANG at distance D = 20 metres from Commander OBLONSKY
- Astronaut WARREN at distance D = 2000 millimetres from Commander OBLONSKY

Which astronaut is closer?

**Both are at the same distance (20 metres = 2000 millimetres)**, but without standardizing units, we cannot compare them directly. The raw numbers (20 vs. 2000) are meaningless without context.

Similarly, in machine learning:

- Distance of 2 km
- Can be expressed as 2000 metres
- Can be expressed as 2000000 millimetres
- All represent the same distance but with different magnitudes

**The problem:** Machine learning algorithms like KNN process everything as unitless (dimensionless) numbers. An algorithm seeing values of 2 and 2,000,000 will incorrectly assume the latter is far more important.

### Why Scaling Matters

Some machine learning algorithms are heavily impacted by varied magnitudes of measurements:

**Affected Algorithms:**

- K-Nearest Neighbors (KNN)
- Distance-based algorithms
- Algorithms using gradient descent
- Support Vector Machines (SVM)
- Neural Networks

**Impact:** Features with larger scales will dominate the distance calculations, leading to biased and inaccurate models.

### Scaling vs. Standardization

#### Scaling

A transformation that enlarges (increases) or shrinks (diminishes) values by a scale factor that is the same in all directions.

**Purpose:** Bring all features to a common range (typically 0-1 or -1 to 1)

**Common Scaling Method – Min-Max Scaling:**

- Transforms each value to fall within a specific range
- Formula: X_scaled = (X - X_min) / (X_max - X_min)

#### Standardization

A scaling process that makes observations conform to a standard measurement as a fraction of its standard deviation (σ).

**Also called:** Z-score normalization

**Purpose:** Transform features to have mean = 0 and standard deviation = 1

**Formula:** X_standardized = (X - mean) / σ

**Advantages:**

- Handles outliers better than min-max scaling
- Preserves the shape of the original distribution
- Works well with algorithms assuming normally distributed data

### Effect of Scaling on Machine Learning

Raw data with varying scales can lead to:

- Poor model performance
- Biased feature importance
- Slow convergence during training
- Numerical instability

**Scaled data ensures:**

- All features contribute equally
- Faster training
- Better model generalization
- More accurate results

---

## Outliers and Extreme Values

### Defining Outliers

**Outliers** appear to be inconsistent with other data values in the dataset.

**Extreme values** reside at the boundaries of all values for an input feature.

**Important Note:** You define what is an outlier! The definition is **subjective and depends on your study context**. There is no universal definition.

### Outlier Detection Methods

#### Statistical Tests

Tests applied by examining:

- A single variable (univariate analysis)
- Multiple related variables (multivariate analysis)

**Common Test:** Interquartile Range (IQR) Test

#### Visualization

Visualizing data to identify outliers:

**Univariate Outlier Detection:**

- **Histogram Plot** – Visual representation of a single variable's distribution
- Display the frequency of values across the range
- Outliers appear as isolated bars far from the main distribution
- Useful for identifying extreme values in one dimension

**Multivariate Outlier Detection:**

- **Scatter Plot** – Visual representation of relationships between two variables
- Plot one variable on X-axis, another on Y-axis
- Outliers appear as isolated points far from the clustering pattern
- Useful for identifying inconsistent combinations of values

#### Common Sense

Apply domain knowledge and logical reasoning:

- Do these values make sense in context?
- Are there physical or logical constraints being violated?
- Is this measurement plausible?

### Outlier Treatment

When you discover outliers, your response depends on context:

**Considerations:**

1. **Are they critical results?** – Sometimes outliers represent important, valid findings. Don't automatically discard them.
    
2. **Presence of lots of outliers** – If there are many outliers, the issue may be with data collection or definition, not individual anomalies.
    
3. **Are they errors?** – Can you identify if the outlier is a genuine measurement error or data entry mistake?
    
4. **Are they re-collectable?** – If values are erroneous, can you re-collect the correct data?
    
5. **Is more data available?** – Sometimes outliers become less problematic with larger datasets.
    

**Treatment Options:**

- **Removal** – Delete the record if it's a clear error and cannot be corrected
- **Capping** – Limit extreme values to a reasonable threshold
- **Transformation** – Apply mathematical transformations to reduce the impact of extreme values
- **Separate Analysis** – Analyze outliers separately from the main dataset
- **Keep Them** – Retain outliers if they represent important phenomena in your domain

---

## Tools: Google Collaboratory Environment

### What is Google Collaboratory?

**Google Colab** is a convenient and easy-to-use way to run Jupyter notebooks on the cloud. The free version comes with some access to GPUs.

**Jupyter Notebook** (formerly IPython Notebook, .ipynb files) is used to create interactive notebook documents that can contain:

- Live code
- Equations
- Visualizations
- Media and computational outputs

Jupyter is widely used by data scientists and students to:

- Document coding workflows
- Demonstrate methodology
- Experiment with code

### Why Use Colab Instead of Python IDEs?

#### Colab Notebooks (.ipynb)

**Advantages:**

- Combine executable code and rich text in a single document
- Include images, HTML, and formatted content
- Store directly in your Google Drive
- Easy sharing with collaborators – allowing comments, edits, and result verification
- Enables **reproducibility** – others can run your notebook and get identical results
- Avoid randomization issues that hinder reproduction across different machines
- Access GPU/TPU resources without using local computer resources
- Cloud-hosted, so no local hardware strain

**Use Case:** Research, data exploration, collaborative projects, machine learning experimentation

#### Python IDEs (.py files)

**Advantages:**

- Better for production code
- Suitable for reproducible machine learning results
- Appropriate for structured projects
- Better for version control

**Use Case:** Building applications, production pipelines, large software projects

### Getting Started with Google Colab

#### Prerequisites

- Google Account (create one if needed)

#### Step-by-Step Setup

1. **Launch Google Colab**
    
    - Navigate to https://colab.google/
    - Log in with your Google account or create one
2. **Create a New Notebook**
    
    - Select "New Notebook" to create a new Python Colab Notebook
    - **Alternative options:**
        - **Recent** – View recently worked notebooks
        - **Google Drive** – Load notebooks from your Google Drive
        - **GitHub** – Load notebooks from GitHub
        - **Upload** – Load notebooks from your PC hard drive
3. **Name Your Notebook**
    
    - Rename the notebook from "Untitled.ipynb" to your preferred name
    - **Important:** Keep the .ipynb file extension

#### Uploading Data

Since you're working in a cloud environment, you need to transfer datasets from your PC to the cloud.

**Option 1: Direct Upload to Session Storage**

1. In Colab, select the **"Files" icon** to expand the files sidebar
2. Click **"Upload to session storage" icon**
3. Select your dataset file from your PC directory
4. Click "Open" and wait for upload completion
5. Your file now appears in the Files sidebar

**Limitation:** Session storage is temporary – if you close Colab, files are deleted. Not suitable for large datasets.

**Option 2: Mount Google Drive (Recommended)**

1. Upload your dataset to your Google Drive:
    
    - Go to Google Drive
    - Select "+New" → "Upload file"
    - Upload your dataset
2. In Colab, from the Files sidebar, select **"Mount Drive"**
    
    - Grant Colab permissions to access your Google Drive
    - Click "Connect to Google Drive"
3. Expand the new "drive" directory in Files sidebar
    
    - All your Google Drive files are now accessible
4. Retrieve the file path:
    
    - Hover over your data file
    - Click the "Kebab menu" icon (three dots)
    - Select "Copy path"
    - Use this path in your code: `/content/YourFile.csv`

**Advantages:**

- Much faster than manual upload (especially for large files)
- Persistent storage
- Essential for large datasets (multiple GB)
- Ideal for image datasets and similar large files

### Hardware Acceleration

Colab runs on CPU by default, but you can accelerate computation:

**Processor Types:**

1. **CPU (Central Processing Unit)**
    
    - General-purpose chips
    - Default for small datasets
    - Sufficient for csv files and basic operations
2. **GPU (Graphics Processing Unit)**
    
    - Specialized for accelerated computing tasks
    - Excels at parallel processing
    - Great for AI workloads and graphics rendering
    - Can break complex problems into thousands/millions of parallel tasks
3. **TPU (Tensor Processing Unit)**
    
    - Google's custom Application-Specific Integrated Circuit (ASIC)
    - Designed specifically for AI-based computing tasks
    - Works quicker than GPUs
    - Uses fewer resources than GPUs
    - Best for neural network workloads

**Selecting Hardware:**

1. Go to **"Runtime"** dropdown menu
2. Select **"Change runtime type"**
3. Choose your preferred processing unit (some are free, others require subscription)

**Monitoring Resources:**

1. Go to **"Runtime"** → **"View resources"**
2. Check current usage
3. If straining resources during long operations, return to "Change runtime type" to upgrade
4. **Note:** Additional resources may require subscription

### Coding in Google Colab

#### Writing and Running Code

1. **Type code in the black code cell**

Example:

```python
print('Hello, Welcome to your Machine Learning Module')
```

2. **Run the code:**
    
    - Click the **"Run cell" button** (play icon)
    - Or press **Ctrl + Enter** (Windows) or **Command + Enter** (Mac)
    - Output appears below the code cell
3. **Add new code cells:**
    
    - Click **"Insert code cell below"**
    - Or hover over a cell and click **"Add code cell"** button
4. **Add text/notes:**
    
    - Click **"Add text cell"** to add commentary
    - You can format text, add images, links, and emojis
    - Double-click to edit, press ESC to finish
5. **Delete cells:**
    
    - Click on the cell
    - You'll see the "Cell menu" appear
    - Select delete or use "More cell actions"
6. **Enable line numbers:**
    
    - Click on cell menu
    - Select **"Open editor settings"**
    - Enable line numbers for easier code reference

#### Managing Code Output

From "Code cell output actions" you can:

- **Hide/Show** output
- **Clear selected output**
- **View output in full screen**

**Example – Handling Long-Running Code:**

```python
while True:
  print('Forever Loop')
```

This creates an infinite loop. To stop execution:

- Click **"Interrupt"** button
- Or press **Ctrl + M + I** (keyboard shortcut)

#### Environment Configuration and Package Installation

Run shell commands using `!` prefix to configure your environment:

**Check System Information:**

```bash
!cat /proc/cpuinfo
```

**Install Libraries:**

```bash
!pip install pandas
```

**Common Installation:**

```bash
!pip install pandas numpy scikit-learn
```

### Helpful Keyboard Shortcuts

|Shortcut|Action|
|---|---|
|Ctrl + M + K|Move cell up|
|Ctrl + M + J|Move cell down|
|Ctrl + M + B|Create new cell below|
|Ctrl + M + A|Create new cell above|
|Ctrl + M + D|Delete cell|
|Ctrl + M + Y|Convert text cell to code cell|
|Ctrl + M + M|Convert code cell to text cell (double tap M)|
|Ctrl + Shift + H|Replace within cell|
|Ctrl + H|Replace within entire notebook|
|Ctrl + M + C|Copy selected cell|
|Ctrl + M + X|Cut selected cell|
|Ctrl + M + V|Paste cell below|
|Ctrl + M + Z|Undo last cell deletion|
|Ctrl + M + I|Interrupt execution|
|Ctrl + M + L|Toggle line numbers|
|Ctrl + M + O|Toggle output display|

---

## Practical Data Manipulation with Pandas

### Introduction to Pandas

**Pandas** is a powerful, fast, and open-source library built on NumPy. It is the standard for data manipulation and real-world data analysis in Python.

**Key Features:**

- Easy handling of missing data
- Flexible reshaping and pivoting of datasets
- Size mutability
- Efficient data manipulation and handling

### Loading Your Dataset

#### Importing Pandas and Reading CSV Files

```python
#Importing pandas library
import pandas as pd

#Loading data into a DataFrame
data_frame = pd.read_csv('/content/Mall_Customers.csv')
```

**Important:** Since you're using Colab, you need the correct file path in the Colab environment, NOT your local machine path.

**Finding Your File Path:**

1. Hover over your data file in the expanded file sidebar
2. Click the **"Kebab menu"** icon (three dots)
3. Select **"Copy path"**
4. Paste the path into your read_csv function

**Example Colab File Path:** `/content/Mall_Customers.csv`

### Exploring Your Dataset

#### Viewing Data

```python
# Display first five rows
data_frame.head()

# Display last five rows
data_frame.tail()

# Display first n rows
data_frame.head(n)

# Display last n rows
data_frame.tail(n)
```

#### Checking Column Names

```python
# Print all column names
list(data_frame.columns)
```

#### Understanding Data Types

```python
# Get summary of data types and column info
data_frame.info()
```

This prints a summary including:

- Column names
- Data type of each column (int64, object, float64, etc.)
- Non-null count
- Memory usage

**Why This Matters:** Machine learning algorithms require specific data types. Wrong data types cause errors.

#### Descriptive Statistics

```python
# Statistical summary of numeric columns
data_frame.describe()
```

**Output includes:**

- count (number of non-null values)
- mean (average)
- std (standard deviation)
- min (minimum value)
- 25%, 50% (median), 75% percentiles
- max (maximum value)

```python
# Statistical summary of categorical (object) columns
data_frame.describe(include='object')
```

**Output includes:**

- count (number of values)
- unique (number of unique categories)
- top (most frequent category)
- freq (frequency of top category)

### Dataset Dimensions

```python
# Get number of rows and columns
data_frame.shape
```

**Output Format:** (number_of_rows, number_of_columns)

**Machine Learning Terminology:**

- **Columns** = Features
- **Rows** = Instances (observations)

### Handling Missing Data in Pandas

#### Finding Missing Values

```python
# Count missing values in each column
data_frame.isnull().sum()
```

**Output:** A series showing the count of null values per column. If output is 0, no missing values in that column.

#### Missing Data Percentage

```python
# Calculate percentage of missing data per variable
data_frame.isna().sum() / len(data_frame) * 100
```

**What This Does:**

- `len(data_frame)` = total number of rows (customers)
- Divides missing count by total rows
- Multiplies by 100 for percentage

### Data Cleaning Operations

#### Removing Rows (Instances)

**Remove a Single Row:**

```python
# Remove row at index 4
data_frame.drop(4, inplace=True)
data_frame.head()
```

**Remove Multiple Rows:**

```python
# Remove rows at indices 1 and 3
data_frame.drop(data_frame.index[[1, 3]], inplace=True)
```

#### Removing Columns (Features)

**Remove a Single Column:**

```python
# Remove the CustomerID column
data_frame.drop('CustomerID', axis=1, inplace=True)
data_frame.head()
```

**Remove Multiple Columns:**

```python
# Remove Gender and Age columns
data_frame.drop(['Gender', 'Age'], axis=1, inplace=True)
data_frame.head()
```

**Note on `inplace=True`:**

- When `inplace=True`, changes are committed to the original DataFrame
- When `inplace=False` (default), you get a new DataFrame without modifying the original
- You must assign the result: `data_frame = data_frame.drop(...)`

### Renaming Variables

#### Renaming Column Names

```python
#Importing pandas library
import pandas as pd

#Loading data
data_frame = pd.read_csv('/content/Mall_Customers.csv')

# Rename multiple columns
data_frame.rename({
    'CustomerID': "ID", 
    'Gender': "Sex", 
    'Annual Income (k$)': "Salary"
}, axis=1, inplace=True)

data_frame.head()
```

### Encoding Categorical Variables

Machine learning algorithms cannot process categorical variables in string format – they throw errors. Convert categories to numeric values.

#### Method 1: Manual Mapping

```python
# Map specific categories to numeric values
data_frame['Sex'] = data_frame['Sex'].map({
    'Male': 1, 
    'Female': 2
})

data_frame.head()
```

**Advantages:**

- You control the mapping
- Intuitive values (1 for Male, 2 for Female)

**Disadvantages:**

- Manual for each category
- Time-consuming for many categories

#### Method 2: LabelEncoder (Automated)

For variables with many categories, use automatic encoding:

```python
from sklearn import preprocessing

# Create encoder
label_encoder = preprocessing.LabelEncoder()

# Fit and transform
data_frame['Sex'] = label_encoder.fit_transform(data_frame['Sex'])

data_frame.head()
```

**How LabelEncoder Works:**

- Automatically maps categories to integers (0, 1, 2, ...)
- Order is based on alphabetical order of categories
- 'Female' comes before 'Male' alphabetically
- So: Female = 0, Male = 1

**Comparison – Manual Mapping vs. LabelEncoder:**

For a 'Sex' column with Male and Female:

|Method|Male|Female|
|---|---|---|
|Manual map()|1|2|
|LabelEncoder()|1|0|

The difference comes from alphabetical ordering in LabelEncoder.

**Check Unique Categories:**

```python
# See unique values in a column
data_frame['Sex'].unique()
```

### Filtering Data

Filtering allows you to select rows based on conditions.

#### Renaming Columns with Spaces

```python
# First, rename columns with spaces
data_frame.rename({
    ' Spending Score (1-100)': "Spending_Score"
}, axis=1, inplace=True)

data_frame.head()
```

#### Single Condition Filtering

```python
# Filter customers with spending score below 70
low_spenders_data = data_frame[data_frame.Spending_Score < 70]

# Check statistics for this subset
low_spenders_data.describe()
```

**What This Does:**

- Creates boolean mask: `data_frame.Spending_Score < 70`
- Returns only rows where condition is True
- Stores filtered result in new variable

#### Multiple Condition Filtering

Combine conditions using logical operators:

```python
# Filter: High earners (salary > average) AND low spenders (score < 70)
average_salary = 59.76  # Or calculate: data_frame['Salary'].mean()

high_earners_low_spenders = data_frame[
    (data_frame.Salary > average_salary) & 
    (data_frame.Spending_Score < 70)
]

high_earners_low_spenders.describe()
```

**Logical Operators:**

- `&` = AND (both conditions must be True)
- `|` = OR (either condition can be True)
- `~` = NOT (negates the condition)

### Creating New Variables

#### Simple Variable Creation

```python
# Create new column with constant value
data_frame['NewColumn'] = 1
data_frame.head()
```

**Problem:** A variable with constant value (all 1s) is useless and unnecessary.

#### Creating Derived Variables with Functions

Create a variable based on conditions applied to existing variables:

```python
# Define a function that categorizes spending
def satisfaction(value):
    if value > 70:
        return "Satisfied"
    else:
        return "Unsatisfied"

# Check unique spending scores (optional)
data_frame['Spending_Score'].unique()
```

#### Applying Functions to Create New Column

```python
# Apply function to Spending_Score and create new column
data_frame['Customer_Satisfaction'] = data_frame['Spending_Score'].apply(satisfaction)

data_frame.head()
```

**What `.apply()` Does:**

- Takes each value in the column
- Passes it to the function
- Returns the function's output
- Assigns results to the new column

#### Handling Display Issues

If output is truncated (too many rows to display):

```python
# Configure pandas display options
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 150)
```

### Saving Your Prepared Dataset

Once you've cleaned and prepared your dataset, save it for later use.

#### Export to CSV

```python
# Save the cleaned DataFrame to CSV
data_frame.to_csv(r'/content/Prepared_Mall_Customers.csv', index=False)
```

**Parameters:**

- **Path** = Where to save (use Colab path like `/content/...`)
- **index=False** = Don't save row index numbers (saves space)

**Alternative with index:**

```python
# Include row indices
data_frame.to_csv(r'/content/Prepared_Mall_Customers.csv', index=True)
```

#### Download from Colab to Your PC

1. From the expanded **Files sidebar**
2. Locate your saved clean dataset
3. Click the **Kebab menu** (three dots) next to the file
4. Select **"Download"**
5. Browser downloads file to your local machine (usually Downloads folder)

**Important Note:** Colab deletes all datasets upon exit for privacy and legality. Always download your cleaned datasets to your local machine.

### Important Note for Coursework

When submitting assignments:

- **If asked for code output:** Copy ONLY the output from the output cell (not the code)
- **If asked for code block/line:** Copy from the code cell
- Always distinguish between code and output in your submissions

---

## Machine Learning Modelling

### Key Areas in Artificial Intelligence

Artificial Intelligence encompasses multiple domains:

- Natural Language Processing (NLP)
- Computer Vision
- Robotics
- Machine Learning
- Deep Learning
- Knowledge Representation
- Expert Systems

### Key Areas in Machine Learning

Machine Learning is subdivided into major categories:

1. **Supervised Learning**
    
    - Regression (predicting continuous values)
    - Classification (predicting categories)
    - Uses labeled training data
2. **Unsupervised Learning**
    
    - Clustering (grouping similar instances)
    - Dimensionality Reduction
    - Uses unlabeled data
3. **Semi-Supervised Learning**
    
    - Uses mix of labeled and unlabeled data
4. **Reinforcement Learning**
    
    - Learning through interaction and rewards
    - Agent learns optimal actions
5. **Deep Learning**
    
    - Neural networks with multiple layers
    - Automatic feature learning

---

## Summary and Next Steps

### Key Takeaways

1. **Data Mining** is the process of extracting valuable information and patterns from data
2. **Data Preparation** is critical – poor data quality leads to poor results
3. **Handle missing data** carefully using appropriate methods based on cause, proportion, and pattern
4. **Scale and normalize** features to ensure all contribute equally to models
5. **Identify and treat** outliers appropriately for your domain
6. **Use Colab** for reproducible, cloud-based machine learning work
7. **Pandas** is essential for practical data manipulation in Python
8. **Machine Learning** has multiple approaches for different problem types

### Before Building Models

✓ Load and explore your data  
✓ Check data types and handle mismatches  
✓ Identify and handle missing values  
✓ Detect and treat outliers appropriately  
✓ Scale numerical features  
✓ Encode categorical variables  
✓ Create and engineer new features  
✓ Save your prepared dataset

**Only after completing these steps should you proceed to machine learning modelling.**

---

**Instructor:** Dr Mahmoud Aldraimli  
**Contact:** M.Aldraimli2@westminster.ac.uk  
**Office Hours:** Open door policy