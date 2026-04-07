# Data Mining
## What is Data Mining?
-  extraction of valuable information from datasets
- data is the most expensive mineral in the modern world
- through data mining we can extract useful information:
	- extract patterns
	- identify relationships between variables
- data is a collection of values that convey information
## Where is Data Stored?
- databases
- data warehouses
- data lakes
- APIs and web services
- IoT devices and sensors
## Which Skills Do We Need?
- technical skills:
	- programming (python, sql, r)
	- statistics and maths 
	- database management
	- data visualization
- domain skills:
	- subject matter expertise
	- buisness acumen
	- problem solving abilities
	- communication
- soft skills:
	- critical thinking
	- documentation
	- collaboration
	- project management
# The Data Mining Process
- CRISP-DM: Cross Industry Standard Process for Data Mining
- one of the most widely used methodologies
![[Pasted image 20260301181440.png]]
- buisness understanding: define objecives and requirements
- data understanding: explore and analyze available data
- data preparation: clean and prepare data for modeling
- modeling: build and evaluate models
- evaluation: assess results against buisness objectives
- deployment: implement solutions in production
## Data Preparation Fundamentals
![[Pasted image 20260301181632.png]]
- the quality of the data directly determines the quality of the machine learning results
- "garbage in, garbage out"
### Data Preparation Steps
- cleaning data from errors and inconsistencies
- handling missing values
- removing duplicates
- standardizing formats
- scaling numerical features
- removing or treating outliers
- encoding categorical variables
- feature engineering and selection
#### Understanding Missigness 
- common issues in real world datasets
- such as:
	- unobserved values
	- deleted values
	- removed values
	- unrecorded values
	- unobtainable values
	- unknown values
	- inaccessible values
	- lost values
- investigating missing data:
	- the cause of missingness: why is the data missing?
	- the proporation of missing data: how much is missing? 
	- the pattern of missing data: what is the structure of missingness?
##### **Types of missingness**
###### **Missing Completely at random (MCAR)**
$$P(\text{Missing} \mid X, Y, Z) = P(\text{Missing})$$
- has nothing to do with its assumed values 
- nothing to do with the value of other variables 
- **example:** a cvoid test result is missing because the same was damaged during collection
- **severity:** least on the scale of severity
###### **Missing at random (MAR)**
$$P(\text{Missing} \mid X, Y, Z) = P(\text{Missing} \mid Z)$$
- a data point is missing due to some of the other observed data in the dataset
- **example:** certain professions maybe have missing income values. the missingness is related to the profession not the income it self.
- **severity:** low on the scale of severity
###### **Missing not at random (MNAR)**
$$P(\text{Missing} \mid X) \text{ depends on } X_{\text{missing}}$$
- data is missing due to unobserved data
- factors that we do not have or did not take into account
- **example:** customer service calls missing duration data. perhaps the call was dropped from the queue or never answered (but we do not know)
- **severity:** very high severity
###### **Structured Missigness (SM)**
- value is missing for a valid reason
- data is missing because it should not occur given the other variables
- **example:** non smokers are missing "number of cgarettes consumed per day" value because this variable is not applicable to them
- **severity:** moderate severity; affects a larger portion records than MCAR
##### **Missigness by Preference**
![[Pasted image 20260301185823.png]]
###### **Unit Non Response**
- unit is the subject
- missingness refers to the complete absence of a record's response
- less spread
- high threat

| ID  | Age | Income | Smoker | Excerise |
| --- | --- | ------ | ------ | -------- |
| 1   | 25  | 50k    | Yes    | 3        |
| 2   | 40  | 90k    | No     | 1        |
| 3   | 32  | 70k    | Yes    | 4        |
| 4   | -   | -      | -      | -        |
| 5   | 28  | 60k    | No     | 2        |
###### **Item Non Response**
- item/column is the subject
- subject answered some of the questions but skipped some
- larger spread
- less threat

| ID  | Age | Income | Smoker | Excerise |
| --- | --- | ------ | ------ | -------- |
| 1   | 25  | 50k    | Yes    | 3        |
| 2   | 40  | -      | No     | 1        |
| 3   | -   | 70k    | Yes    | 4        |
| 4   | 30  | 80k    | -      | 2        |
| 5   | 28  | 60k    | No     | -        |
### **Options for Dealing with Missing Data**
#### **Avoid**
- ensure that the data has all of the required data
- implement reliable collection procedures
- establish proper data maintenance protocols
- considerations:
	- domain knowledge
	- data volume
	- collection resources
#### **Top Up**
- include more relevant data so that missingness becomes explainable
- alternatively:
	- add more records with observations
	- gather additional data from alternative sources
#### **Ignore**
- leave missing values out of analysis
- by:
	- dropping variables with large missingness
	- deleting records with missing values
	- or both-
- results in loss of valuable data and biased results
#### **Treat**
- find information or make reasonable assumptions to estimate missing values
### **Missing data Treatment Methods**
#### **Deletion**
- Case Wise Deletion
	- deletes ant record with any missing observation (cell)
	- retains only complete records
	- can lose significant data
- Pair Wise Deletion
	- instead of deleting rows globally, you delete rows only when needed.
	- more flexible than [[#Case Wise Deletion]] 
- Variable Dropping
	- removes an entire column for all records in the dataset
	- used when a variable has extensive missingness
#### **Simple Imputation**
- Mean, Median or Mode Imputation
	- replace missing values with the central tendency of the column
- Logical Rule & Information Imputation
	- use domain knowledge to fill values
- Random Imputation
	- replace with random values from the distribution
- LOCF (Last Observation Carried Forward)
	- if a value is missing at time `t` then we use the value from `t-1`
- BOCF (Baseline Observation Carried Forward)
	- instead of using the last value you use the first recorded value (baseline)
	- if the value is missing at `x` then we take `x-n` (the first cell value)
- Hot deck Impuation
	- replace with values from similar observed records
- Cold deck Imputation
	- use predefined external values
- Indicator Substitution
	- create indicators for missing values rather than imputing
#### **Model Based Imputation**
- methods that utilize a predictive model to estimate missing observations.
- process:
	- split the dataset to two subsets 
	- one with all of the data present (including the missing observations)
	- one that needs the substitution
- methods:
	- regression: fit a regression model on observed values to predict missing ones
	- maximum likelihood: use ML estimation to determine missing values
	- expectation maximisation (EM): 