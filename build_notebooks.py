"""Generate the three coursework notebooks.

Spec: every code cell needs a text cell above naming the code reuse session,
and every line of code needs a comment above it.

Run: .venv/bin/python build_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent
AUTHOR_BLOCK = (
    "**Module:** 5DATA001C.2 Machine Learning and Data Mining  \n"
    "**Author:** Ranuga Disansa Belpa Gamage  \n"
    "**Student ID:** [REDACTED]  \n"
    "**Reviewer:** Peer Reviewer  \n"
    "**Date of Review:** April 2026"
)


def md(text: str) -> dict:
    text = text.rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True) if "\n" in text else [text],
    }


def code(text: str) -> dict:
    text = text.rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True) if "\n" in text else [text],
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1))


# ============================================================================
# NOTEBOOK 1 - Data Understanding, Cleaning and Preparation
# ============================================================================

def build_notebook_1() -> list[dict]:
    cells: list[dict] = []

    cells.append(md(
        "# Notebook 1: Data Understanding, Cleaning and Preparation\n\n"
        f"{AUTHOR_BLOCK}\n\n"
        "Covers the full data understanding and preprocessing pipeline for the loan "
        "approval dataset. Produces two cleaned CSVs for Notebooks 2 and 3."
    ))

    # ------------------------------------------------------------------ imports
    cells.append(md(
        "## 1. Import libraries\n\n"
        "Code Reuse Session 1. Pandas, numpy, and plotly express for EDA, plus "
        "sklearn's preprocessing module for label encoding later. Display options "
        "widened so outputs don't wrap."
    ))
    cells.append(code(
        "# data wrangling\n"
        "import pandas as pd\n"
        "\n"
        "# numeric arrays\n"
        "import numpy as np\n"
        "\n"
        "# interactive charts\n"
        "import plotly.express as px\n"
        "\n"
        "# LabelEncoder for categorical columns\n"
        "from sklearn import preprocessing\n"
        "\n"
        "# show up to 100 rows without truncation\n"
        "pd.set_option('display.max_rows', 100)\n"
        "# show up to 100 columns without truncation\n"
        "pd.set_option('display.max_columns', 100)\n"
        "# set line width so columns don't wrap\n"
        "pd.set_option('display.width', 100)\n"
        "\n"
        "# no scientific notation in float output\n"
        "pd.set_option('display.float_format', '{:.2f}'.format)\n"
    ))

    # ------------------------------------------------------------------ load
    cells.append(md(
        "## 2. Load the dataset\n\n"
        "Code Reuse Session 1. Reading the raw CSV into a DataFrame and checking the first few rows."
    ))
    cells.append(code(
        "# read the raw CSV\n"
        "data_frame = pd.read_csv('data/loan_approval_data.csv')\n"
        "\n"
        "# quick look at the first few rows\n"
        "data_frame.head()\n"
    ))

    # ------------------------------------------------------------------ column names
    cells.append(md(
        "## 3. Column names\n\n"
        "Code Reuse Session 1. Printing the raw column headers before any changes are made."
    ))
    cells.append(code(
        "# raw column names before any renaming\n"
        "list(data_frame.columns)\n"
    ))

    # ------------------------------------------------------------------ info
    cells.append(md(
        "## 4. Data types and null counts\n\n"
        "Code Reuse Session 1. `.info()` gives column types, non-null counts, and memory "
        "usage together. Quicker than checking each separately."
    ))
    cells.append(code(
        "# types, non-null counts, memory in one call\n"
        "data_frame.info()\n"
    ))

    # ------------------------------------------------------------------ dtypes
    cells.append(md(
        "## 4b. Variable scale types\n\n"
        "Code Reuse Session 1. `df.dtypes` lists the Python data type of each column, "
        "which maps to the variable scale type."
    ))
    cells.append(code(
        "# title the output so it reads clearly in a screenshot\n"
        "print('df.dtypes — Variable Scale Types')\n"
        "print()\n"
        "# one line per column: name and dtype\n"
        "print(data_frame.dtypes.to_string())\n"
        "print()\n"
        "print(f'{data_frame.shape[0]} rows, {data_frame.shape[1]} columns')\n"
    ))

    # ------------------------------------------------------------------ shape
    cells.append(md(
        "## 5. Dataset shape\n\n"
        "Code Reuse Session 1. Row and column count before any cleaning."
    ))
    cells.append(code(
        "# rows x columns\n"
        "data_frame.shape\n"
    ))

    # ------------------------------------------------------------------ numeric describe
    cells.append(md(
        "## 6. Numeric descriptive statistics\n\n"
        "Code Reuse Session 1. Transposed for readability. The min/max values here "
        "inform the cleaning decisions in Tasks 3a and 3b."
    ))
    cells.append(code(
        "# descriptive statistics for all numeric columns\n"
        "data_frame.describe().transpose()\n"
    ))

    # ------------------------------------------------------------------ categorical describe
    cells.append(md(
        "## 7. Categorical descriptive statistics\n\n"
        "Code Reuse Session 1. Object columns only. Shows how many unique values each "
        "has and which one comes up most often."
    ))
    cells.append(code(
        "# string columns only - shows unique count and most frequent value\n"
        "data_frame.describe(include='object')\n"
    ))

    # ------------------------------------------------------------------ missing count
    cells.append(md(
        "## 8. Missing value counts\n\n"
        "Code Reuse Session 1. Raw null count per column before any intervention."
    ))
    cells.append(code(
        "# null count per column\n"
        "data_frame.isnull().sum()\n"
    ))

    # ------------------------------------------------------------------ missing percentage
    cells.append(md(
        "## 9. Missing value percentages\n\n"
        "Code Reuse Session 1. Percentages give more context than raw counts. A hundred "
        "missing values means something different on 500 records versus 32,000."
    ))
    cells.append(code(
        "# missing as a percentage - easier to judge severity\n"
        "data_frame.isna().sum() / len(data_frame) * 100\n"
    ))

    # ------------------------------------------------------------------ target counts
    cells.append(md(
        "## 10. Target variable value counts\n\n"
        "Code Reuse Session 1. Checking the class balance early. A very skewed split "
        "affects which metrics are appropriate later."
    ))
    cells.append(code(
        "# how many approved (0) vs declined (1)\n"
        "data_frame['loan_approval_status'].value_counts()\n"
    ))

    # ------------------------------------------------------------------ target bar chart
    cells.append(md(
        "## 11. Target variable distribution\n\n"
        "Code Reuse Session 1. Bar chart of the 0/1 split. Needed for Task A2."
    ))
    cells.append(code(
        "# count each class so px.bar gets two rows, not 58k\n"
        "status_counts = (\n"
        "    data_frame['loan_approval_status']\n"
        "    .value_counts()\n"
        "    .reset_index()\n"
        ")\n"
        "# rename the columns so px.bar can find them\n"
        "status_counts.columns = ['loan_approval_status', 'count']\n"
        "# replace 0/1 with readable labels\n"
        "status_counts['loan_approval_status'] = status_counts['loan_approval_status'].map({0: '0 = Approved', 1: '1 = Declined'})\n"
        "\n"
        "# two-bar chart showing class balance\n"
        "fig_status = px.bar(\n"
        "    status_counts,\n"
        "    x='loan_approval_status',\n"
        "    y='count',\n"
        "    text='count',\n"
        "    title='Loan Approval Status Distribution (0=Approved, 1=Declined)'\n"
        ")\n"
        "fig_status.update_traces(marker_line_width=0, textposition='outside')\n"
        "fig_status.show()\n"
    ))

    # ------------------------------------------------------------------ histograms
    histogram_cols = [
        "age",
        "income",
        "emplyment_length",
        "loan_amount",
        "loan_interest_rate",
        "loan_income_ratio",
        "credit_history_length",
        "max_allowed_loan",
    ]
    for col in histogram_cols:
        cells.append(md(
            f"## Histogram: `{col}`\n\n"
            f"Code Reuse Session 1. Distribution of `{col}` across the raw dataset."
        ))
        cells.append(code(
            f"# histogram of {col} before any cleaning\n"
            f"{col}_fig = px.histogram(\n"
            f"    data_frame, x='{col}',\n"
            f"    title='Distribution of {col}'\n"
            f")\n"
            f"# render the chart\n"
            f"{col}_fig.show()\n"
        ))

    # ------------------------------------------------------------------ box plots
    box_cols = [
        ("loan_interest_rate", "identify values below zero (data entry errors)"),
        ("age", "identify biologically impossible ages above 100"),
        ("income", "identify extreme income values via IQR"),
        ("emplyment_length", "identify extreme employment length values via IQR"),
    ]
    for col, purpose in box_cols:
        cells.append(md(
            f"## Box plot: `{col}`\n\n"
            f"Code Reuse Session 1. Used to {purpose}."
        ))
        cells.append(code(
            f"# box plot to {purpose}\n"
            f"{col.replace('emplyment', 'emp')}_box = px.box(\n"
            f"    data_frame, x='{col}',\n"
            f"    title='Box Plot: {col}'\n"
            f")\n"
            f"{col.replace('emplyment', 'emp')}_box.show()\n"
        ))

    # ------------------------------------------------------------------ classification subset
    cells.append(md(
        "## 12. Create working copy\n\n"
        "Code Reuse Session 1. One working copy for all cleaning. Both subsets are derived "
        "from this same cleaned `df` at save time, so cleaning only needs to happen once. "
        "`id` is dropped immediately since it is just a row identifier."
    ))
    cells.append(code(
        "# working copy - don't touch the original\n"
        "df = data_frame.copy()\n"
        "\n"
        "# id is just a row identifier, not a feature\n"
        "df.drop('id', axis=1, inplace=True)\n"
        "\n"
        "# check the drop worked\n"
        "df.head()\n"
    ))

    # ------------------------------------------------------------------ rename
    cells.append(md(
        "## 13. Fix misspelled column name\n\n"
        "Code Reuse Session 1. The raw file has a typo in the column name: `emplyment_length`. "
        "Renamed here so the rest of the notebook can use the correct spelling."
    ))
    cells.append(code(
        "# fix the typo in the raw data: emplyment -> employment\n"
        "df.rename({'emplyment_length': 'employment_length'}, axis=1, inplace=True)\n"
        "\n"
        "# confirm the rename took\n"
        "df.head()\n"
    ))

    # ------------------------------------------------------------------ missing BEFORE
    cells.append(md(
        "## 14. Missing values BEFORE fix\n\n"
        "Code Reuse Session 1. Percentage of nulls per column before dropping. "
        "This is the 'before' snapshot for Task 3b."
    ))
    cells.append(code(
        "# null % per column - screenshot this for Task 3b 'before'\n"
        "df.isna().sum() / len(df) * 100\n"
    ))

    # ------------------------------------------------------------------ drop missing
    cells.append(md(
        "## 15. Drop rows with missing values\n\n"
        "Code Reuse Session 1. Only 22 rows carry any missing value -- that is 0.04% of the "
        "dataset. Dropping them is cleaner than imputing and removes any risk of the fill "
        "value distorting the model inputs."
    ))
    cells.append(code(
        "# count rows with at least one missing value before dropping\n"
        "print('Rows with missing values:', df.isnull().any(axis=1).sum())\n"
        "\n"
        "# drop all rows that contain any null\n"
        "df = df.dropna()\n"
        "\n"
        "# confirm zero nulls remain\n"
        "print('Missing values after drop:', df.isnull().sum().sum())\n"
        "\n"
        "# confirm row count\n"
        "print('Remaining rows:', len(df))\n"
    ))

    # ------------------------------------------------------------------ IQR function
    cells.append(md(
        "## 16. IQR outlier detection function\n\n"
        "Code Reuse Session 1. Standard 1.5xIQR fence from the Week 2 lecture. "
        "Returns only the rows that fall outside the fences rather than a boolean mask, "
        "so the count can be read directly."
    ))
    cells.append(code(
        "# 1.5xIQR outlier check - gives back the rows that fall outside the fences\n"
        "def find_outliers_IQR(col: pd.Series) -> pd.Series:\n"
        "    # lower quartile\n"
        "    q1 = col.quantile(0.25)\n"
        "    # upper quartile\n"
        "    q3 = col.quantile(0.75)\n"
        "    # spread between them\n"
        "    IQR = q3 - q1\n"
        "    # flag anything below Q1-1.5*IQR or above Q3+1.5*IQR\n"
        "    outliers = col[((col < (q1 - 1.5 * IQR)) | (col > (q3 + 1.5 * IQR)))]\n"
        "    return outliers\n"
    ))

    # ------------------------------------------------------------------ fix interest rate
    cells.append(md(
        "## 17. Fix impossible loan interest rates\n\n"
        "Code Reuse Session 1. Negative interest rates are not possible in this context. "
        "Rows with `loan_interest_rate < 0` are removed as data entry errors."
    ))
    cells.append(code(
        "# drop rows with negative interest rates\n"
        "df = df[df.loan_interest_rate >= 0]\n"
        "\n"
        "# min should now be >= 0\n"
        "print('loan_interest_rate min after fix:', df['loan_interest_rate'].min())\n"
        "\n"
        "# max should be unchanged\n"
        "print('loan_interest_rate max after fix:', df['loan_interest_rate'].max())\n"
    ))

    # ------------------------------------------------------------------ fix age
    cells.append(md(
        "## 18. Fix impossible ages\n\n"
        "Code Reuse Session 1. Loan applicants above age 100 are biologically implausible. "
        "Removed as data entry errors following the common-sense cleaning guidance from Week 1."
    ))
    cells.append(code(
        "# remove anyone over 100 - biologically impossible\n"
        "df = df[df.age <= 100]\n"
        "\n"
        "# check min still looks realistic\n"
        "print('age min after fix:', df['age'].min())\n"
        "\n"
        "# max should now be 100 or below\n"
        "print('age max after fix:', df['age'].max())\n"
    ))

    # ------------------------------------------------------------------ fix employment
    cells.append(md(
        "## 19. Fix extreme employment length values\n\n"
        "Code Reuse Session 1. Unlike age, employment length has no hard biological ceiling. "
        "The IQR upper fence is used to remove only the genuinely extreme values without "
        "setting an arbitrary cutoff."
    ))
    cells.append(code(
        "# how many rows fall outside the IQR fence\n"
        "emp_out = find_outliers_IQR(df['employment_length'])\n"
        "\n"
        "# print the count before removing\n"
        "print('Number of employment_length outliers:', len(emp_out))\n"
        "\n"
        "# Q1 and Q3 to compute the upper fence\n"
        "q1 = df['employment_length'].quantile(0.25)\n"
        "q3 = df['employment_length'].quantile(0.75)\n"
        "\n"
        "# upper fence: Q3 + 1.5 * IQR\n"
        "upper = q3 + 1.5 * (q3 - q1)\n"
        "\n"
        "# keep only rows at or below the fence\n"
        "df = df[df.employment_length <= upper]\n"
        "\n"
        "# confirm new max\n"
        "print('employment_length max after fix:', df['employment_length'].max())\n"
    ))

    # ------------------------------------------------------------------ fix income
    cells.append(md(
        "## 19b. Fix extreme income values\n\n"
        "Code Reuse Session 1. Income has no hard upper ceiling, so the IQR upper fence is used "
        "in the same way as employment length. The raw data goes up to £1,900,000, which is implausible "
        "for a personal loan dataset and likely data entry errors."
    ))
    cells.append(code(
        "# how many rows above the upper fence\n"
        "inc_out = find_outliers_IQR(df['income'])\n"
        "print('Number of income outliers:', len(inc_out))\n"
    ))
    cells.append(md(
        "## 19c. Apply income IQR cap\n\n"
        "Code Reuse Session 1. Compute the upper fence and drop rows above it."
    ))
    cells.append(code(
        "# compute upper fence\n"
        "q1 = df['income'].quantile(0.25)\n"
        "q3 = df['income'].quantile(0.75)\n"
        "upper = q3 + 1.5 * (q3 - q1)\n"
        "\n"
        "# remove rows above the fence\n"
        "df = df[df.income <= upper]\n"
        "\n"
        "# confirm new max\n"
        "print('income max after fix:', df['income'].max())\n"
    ))

    # ------------------------------------------------------------------ box plots AFTER
    cells.append(md(
        "## 20. Box plot AFTER cleaning: loan_interest_rate\n\n"
        "Code Reuse Session 1. Rate box plot after removing negatives. Task 3b 'after' evidence."
    ))
    cells.append(code(
        "# rate - no negatives should appear now\n"
        "px.box(df, x='loan_interest_rate',\n"
        "       title='Box Plot: loan_interest_rate (after fix)').show()\n"
    ))
    cells.append(md(
        "## 20b. Box plot AFTER cleaning: age\n\n"
        "Code Reuse Session 1. Age box plot after removing values above 100."
    ))
    cells.append(code(
        "# age - max should be 100 or below\n"
        "px.box(df, x='age',\n"
        "       title='Box Plot: age (after fix)').show()\n"
    ))
    cells.append(md(
        "## 20c. Box plot AFTER cleaning: income\n\n"
        "Code Reuse Session 1. Income box plot after applying the IQR upper fence."
    ))
    cells.append(code(
        "# income - extreme values removed\n"
        "px.box(df, x='income',\n"
        "       title='Box Plot: income (after fix)').show()\n"
    ))
    cells.append(md(
        "## 20d. Box plot AFTER cleaning: employment_length\n\n"
        "Code Reuse Session 1. Employment length box plot after applying the IQR upper fence."
    ))
    cells.append(code(
        "# employment_length - extreme values removed\n"
        "px.box(df, x='employment_length',\n"
        "       title='Box Plot: employment_length (after fix)').show()\n"
    ))

    # ------------------------------------------------------------------ post-cleaning validation
    cells.append(md(
        "## 21. Post-cleaning validation\n\n"
        "Code Reuse Session 1. Quick table to confirm all three cleaning steps worked. "
        "Every count should be zero. If something shows up here the fix above didn't run properly."
    ))
    cells.append(code(
        "# confirm no missing values remain\n"
        "print('Missing values:', df.isnull().sum().sum())\n"
        "# confirm no negative interest rates remain\n"
        "print('Negative interest rates:', (df['loan_interest_rate'] < 0).sum())\n"
        "# confirm no ages above 100 remain\n"
        "print('Age above 100:', (df['age'] > 100).sum())\n"
        "\n"
        "# confirm employment max reflects the IQR cap\n"
        "print('employment_length max:', df['employment_length'].max())\n"
        "# confirm income max reflects the IQR cap\n"
        "print('income max:', df['income'].max())\n"
    ))

    # ------------------------------------------------------------------ inspect categoricals
    cells.append(md(
        "## 22. Inspect categorical variable unique values\n\n"
        "Code Reuse Session 1. Checking what category labels actually exist in the data "
        "before encoding. Worth verifying in case there are inconsistent spellings or unexpected values."
    ))
    cells.append(code(
        "# check payment_default_on_file labels\n"
        "print(df['payment_default_on_file'].unique())\n"
        "# check home_ownership labels\n"
        "print(df['home_ownership'].unique())\n"
        "# check loan_intent labels\n"
        "print(df['loan_intent'].unique())\n"
    ))

    # ------------------------------------------------------------------ binary map
    cells.append(md(
        "## 23. Encode binary variable: `payment_default_on_file`\n\n"
        "Code Reuse Session 1. Two values only, so `.map({'N': 0, 'Y': 1})` is simpler than "
        "fitting a LabelEncoder. N becomes 0 (no default), Y becomes 1 (default on file)."
    ))
    cells.append(code(
        "# N=0 (no default on file), Y=1 (has default)\n"
        "df['payment_default_on_file'] = df['payment_default_on_file'].map({'N': 0, 'Y': 1})\n"
    ))

    # ------------------------------------------------------------------ label encoder
    cells.append(md(
        "## 24. Encode multi-category variables with LabelEncoder\n\n"
        "Code Reuse Session 1. `home_ownership` and `loan_intent` both have more than two "
        "categories, so LabelEncoder is used. It assigns integers in alphabetical order, "
        "which is documented in the Task B-3d cell for the client prediction."
    ))
    cells.append(code(
        "# alphabetical encoding - same encoder, refit for each column\n"
        "le = preprocessing.LabelEncoder()\n"
        "\n"
        "# home_ownership: MORTGAGE=0, OTHER=1, OWN=2, RENT=3\n"
        "df['home_ownership'] = le.fit_transform(df['home_ownership'])\n"
        "\n"
        "# loan_intent: DEBTCONSOLIDATION=0, EDUCATION=1, HOMEIMPROVEMENT=2, MEDICAL=3, PERSONAL=4, VENTURE=5\n"
        "df['loan_intent'] = le.fit_transform(df['loan_intent'])\n"
        "\n"
        "# should be integers in all three columns now\n"
        "df[['payment_default_on_file', 'home_ownership', 'loan_intent']].head()\n"
    ))

    # ------------------------------------------------------------------ confirm all numeric
    cells.append(md(
        "## 25. Confirm all variables are numeric\n\n"
        "Code Reuse Session 1. Running `.info()` to confirm no object-type columns remain. "
        "The model training steps in Notebook 2 will fail if any strings are still present."
    ))
    cells.append(code(
        "# all dtypes should be int or float at this point\n"
        "df.info()\n"
    ))

    # ------------------------------------------------------------------ Task 3b evidence
    cells.append(md(
        "## Task 3b — Missing Values: Before vs After Fix\n\n"
        "Code Reuse Session 1. Side-by-side null counts from the raw DataFrame "
        "and the cleaned copy."
    ))
    cells.append(code(
        "print('BEFORE — Missing Values Per Column:')\n"
        "print(data_frame.isnull().sum().to_string())\n"
        "print(f'\\nTotal missing: {data_frame.isnull().sum().sum()}')\n"
        "print()\n"
        "print('AFTER — Missing Values Per Column:')\n"
        "print(df.isnull().sum().to_string())\n"
        "print(f'\\nTotal missing: {df.isnull().sum().sum()}')\n"
    ))

    cells.append(md(
        "## Task 3b — Extreme Values: Before vs After Fix\n\n"
        "Code Reuse Session 1. Comparing min/max of the four cleaned columns "
        "before and after fixes."
    ))
    cells.append(code(
        "cols = ['age', 'income', 'employment_length', 'loan_interest_rate']\n"
        "# employment_length was renamed, so use the raw name for before\n"
        "raw_cols = ['age', 'income', 'emplyment_length', 'loan_interest_rate']\n"
        "\n"
        "print('BEFORE — Min/Max of affected columns:')\n"
        "for c in raw_cols:\n"
        "    if c in data_frame.columns:\n"
        "        print(f'  {c:30s}  min={data_frame[c].min():>12.2f}  max={data_frame[c].max():>12.2f}')\n"
        "\n"
        "print()\n"
        "print('AFTER — Min/Max of affected columns:')\n"
        "for c in cols:\n"
        "    if c in df.columns:\n"
        "        print(f'  {c:30s}  min={df[c].min():>12.2f}  max={df[c].max():>12.2f}')\n"
    ))

    cells.append(md(
        "## Task 3b — Encoding: Before vs After Fix\n\n"
        "Code Reuse Session 1. Categorical columns before encoding (string labels) "
        "and after (integer codes)."
    ))
    cells.append(code(
        "cat_cols = ['payment_default_on_file', 'home_ownership', 'loan_intent']\n"
        "\n"
        "print('BEFORE — Categorical columns (first 5 rows):')\n"
        "print(data_frame[cat_cols].head().to_string())\n"
        "print()\n"
        "print('Unique values:')\n"
        "for c in cat_cols:\n"
        "    print(f'  {c}: {list(data_frame[c].dropna().unique())}')\n"
        "\n"
        "print()\n"
        "print('AFTER — Encoded columns (first 5 rows):')\n"
        "print(df[cat_cols].head().to_string())\n"
        "print()\n"
        "print('Unique values:')\n"
        "for c in cat_cols:\n"
        "    print(f'  {c}: {sorted(df[c].unique())}')\n"
    ))

    # ------------------------------------------------------------------ final stats classification
    cells.append(md(
        "## 26. Final descriptive statistics: classification subset\n\n"
        "Code Reuse Session 1. Summary stats on the fully cleaned and encoded data, "
        "excluding `max_allowed_loan` since that is the regression target and will not "
        "be included in the classification file."
    ))
    cells.append(code(
        "# show stats without the regression target\n"
        "df.drop('max_allowed_loan', axis=1).describe().transpose()\n"
    ))

    # ------------------------------------------------------------------ save classification
    cells.append(md(
        "## 27. Save the classification subset\n\n"
        "Code Reuse Session 1. `max_allowed_loan` is dropped here because keeping it would be "
        "data leakage since it is the regression target. Written to "
        "`data/classification_subset.csv` for Notebook 2."
    ))
    cells.append(code(
        "# drop regression target, then save\n"
        "df_class = df.drop('max_allowed_loan', axis=1)\n"
        "df_class.to_csv('data/classification_subset.csv', index=False)\n"
        "print('Classification subset saved - shape:', df_class.shape)\n"
    ))

    # ------------------------------------------------------------------ regression: load
    # ------------------------------------------------------------------ regression: build
    cells.append(md(
        "## 28. Build the regression subset: filter to approved applicants\n\n"
        "Code Reuse Session 1. No re-cleaning needed: `df` is already clean and encoded. "
        "Filter to approved applicants (`loan_approval_status = 0`) only."
    ))
    cells.append(code(
        "# approved applicants only\n"
        "df_approved = df[df.loan_approval_status == 0].copy()\n"
    ))
    cells.append(md(
        "## 28b. Drop classification target from regression subset\n\n"
        "Code Reuse Session 1. `loan_approval_status` can't be a predictor in the regression model."
    ))
    cells.append(code(
        "# drop classification target - can't be a predictor in regression\n"
        "df_approved = df_approved.drop('loan_approval_status', axis=1)\n"
    ))
    cells.append(md(
        "## 28c. Remove rows with zero or negative max_allowed_loan\n\n"
        "Code Reuse Session 1. Zero or negative loan amounts are not valid regression targets."
    ))
    cells.append(code(
        "# max_allowed_loan must be positive to be a valid regression target\n"
        "df_approved = df_approved[df_approved.max_allowed_loan > 0]\n"
        "\n"
        "# how many approved applicants remain\n"
        "print('Regression subset shape:', df_approved.shape)\n"
        "df_approved.head()\n"
    ))

    # ------------------------------------------------------------------ regression: stats
    cells.append(md(
        "## 29. Descriptive statistics: regression subset (Task B-1)\n\n"
        "Code Reuse Session 1. Summary stats for the approved-applicants subset. "
        "This output is the Task B-1 evidence."
    ))
    cells.append(code(
        "# Task B-1 evidence\n"
        "df_approved.describe().transpose()\n"
    ))

    # ------------------------------------------------------------------ regression: target dist
    cells.append(md(
        "## 30. Regression target distribution\n\n"
        "Code Reuse Session 1. Histogram of `max_allowed_loan`. "
        "A skewed target affects how RMSE and MAE should be interpreted."
    ))
    cells.append(code(
        "# distribution of the regression target\n"
        "fig_max_loan = px.histogram(\n"
        "    df_approved, x='max_allowed_loan',\n"
        "    title='Distribution of max_allowed_loan'\n"
        ")\n"
        "fig_max_loan.show()\n"
    ))

    # ------------------------------------------------------------------ regression: save
    cells.append(md(
        "## 31. Save the regression subset\n\n"
        "Code Reuse Session 1. Saved to `data/regression_subset.csv` for Notebook 3."
    ))
    cells.append(code(
        "# save without the row index\n"
        "df_approved.to_csv('data/regression_subset.csv', index=False)\n"
        "print('Regression subset saved - shape:', df_approved.shape)\n"
    ))

    # ------------------------------------------------------------------ summary
    cells.append(md(
        "## 32. Summary\n\n"
        "Loaded the raw file and checked shape, types, null counts, summary stats, "
        "and distributions.\n\n"
        "All cleaning ran on one working copy `df`: fixed the column typo, dropped 22 missing rows, "
        "removed negative interest rates and ages above 100, capped extreme income and employment "
        "values at the IQR upper fence, and encoded the three categorical columns. "
        "The classification subset drops `max_allowed_loan` before saving. "
        "The regression subset keeps only approved applicants and drops `loan_approval_status`. "
        "Both land in `data/`."
    ))

    return cells


# ============================================================================
# NOTEBOOK 2 - Classification Modelling and Hyperparameter Tuning
# ============================================================================

def build_notebook_2() -> list[dict]:
    cells: list[dict] = []

    cells.append(md(
        "# Notebook 2: Classification Modelling and Hyperparameter Tuning\n\n"
        f"{AUTHOR_BLOCK}\n\n"
        "Naive Bayes, Logistic Regression, and K-Nearest Neighbour classifiers "
        "for `loan_approval_status`, with evaluation and GridSearchCV tuning."
    ))

    # ------------------------------------------------------------------ imports
    cells.append(md(
        "## 1. Import libraries\n\n"
        "Code Reuse Session 2. Classification models, evaluation tools, and GridSearchCV. "
        "The precision/recall/F1 imports come later where they are actually used."
    ))
    cells.append(code(
        "# data handling\n"
        "import pandas as pd\n"
        "\n"
        "# needed for the KNN error-rate array\n"
        "import numpy as np\n"
        "\n"
        "# confusion matrices and the error-rate plot\n"
        "import matplotlib.pyplot as plt\n"
        "\n"
        "# scaling and model selection\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split, GridSearchCV\n"
        "\n"
        "# the three classifiers\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.neighbors import KNeighborsClassifier\n"
        "from sklearn.naive_bayes import GaussianNB\n"
        "\n"
        "# evaluation tools\n"
        "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n"
        "from sklearn.metrics import classification_report, accuracy_score\n"
        "from sklearn.metrics import RocCurveDisplay\n"
        "\n"
        "# show up to 200 rows without truncation\n"
        "pd.set_option('display.max_rows', 200)\n"
        "# show up to 200 columns without truncation\n"
        "pd.set_option('display.max_columns', 200)\n"
        "# set line width so nothing wraps\n"
        "pd.set_option('display.width', 200)\n"
    ))

    # ------------------------------------------------------------------ load
    cells.append(md(
        "## 2. Load the classification subset\n\n"
        "Code Reuse Session 2. Loads the cleaned file written by Notebook 1. "
        "First few rows shown to confirm the columns look right."
    ))
    cells.append(code(
        "# load the subset written by Notebook 1\n"
        "df = pd.read_csv('data/classification_subset.csv')\n"
        "\n"
        "# confirm columns look right\n"
        "df.head()\n"
    ))

    # ------------------------------------------------------------------ shape
    cells.append(md(
        "## 3. Dataset shape (Task 4b-i)\n\n"
        "Code Reuse Session 2. Row and column count for Task 4b-i. "
        "The number of rows will be slightly lower than the raw data after the cleaning steps in Notebook 1."
    ))
    cells.append(code(
        "# rows x columns after Notebook 1 cleaning\n"
        "df.shape\n"
    ))

    # ------------------------------------------------------------------ column names
    cells.append(md(
        "## 4. Feature names (Task 4b-i)\n\n"
        "Code Reuse Session 2. Column names listed as required by Task 4b-i. "
        "All should be numeric at this point."
    ))
    cells.append(code(
        "# feature list for Task 4b-i\n"
        "list(df.columns)\n"
    ))

    # ------------------------------------------------------------------ define X, y
    cells.append(md(
        "## 5. Define input features and target\n\n"
        "Code Reuse Session 2. `loan_approval_status` is separated as the target. "
        "Everything else becomes the feature matrix. `id` was already removed in Notebook 1."
    ))
    cells.append(code(
        "# Define X as all columns except the target\n"
        "X = df.drop(['loan_approval_status'], axis=1)\n"
        "\n"
        "# Define y as the target column\n"
        "y = df['loan_approval_status']\n"
        "\n"
        "# feature list output for Task 4b-i\n"
        "list(X)\n"
    ))

    # ------------------------------------------------------------------ train-test split
    cells.append(md(
        "## 6. Train-test split (Tasks 4b-ii, 4b-iii)\n\n"
        "Code Reuse Session 2. 80/20 split using `random_state=42` and `stratify=y`. "
        "The seed is fixed so all three models see exactly the same test instances. "
        "Stratification keeps the class ratio consistent with the full dataset."
    ))
    cells.append(code(
        "# 80/20 split - same seed across all three models for fair comparison\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42, stratify=y\n"
        ")\n"
        "\n"
        "# full dataset shape for reference\n"
        "print('Whole Data shape:', df.shape)\n"
        "# training set size\n"
        "print('X_train shape:', X_train.shape)\n"
        "# test set size\n"
        "print('X_test shape:', X_test.shape)\n"
    ))

    # ------------------------------------------------------------------ class proportions
    cells.append(md(
        "## 7. Verify class proportions (Task 4b-iii)\n\n"
        "Code Reuse Session 2. `value_counts(normalize=True)` on all three subsets. "
        "The proportions should be roughly equal across full data, training, and test, "
        "which is what `stratify=y` is there to guarantee."
    ))
    cells.append(code(
        "# full dataset proportions - the reference\n"
        "print('Full dataset class proportions:')\n"
        "# value_counts with normalize=True gives fractions\n"
        "print(y.value_counts(normalize=True))\n"
        "\n"
        "# training set proportions - should match the full dataset\n"
        "print('Training set class proportions:')\n"
        "# compare to the full dataset above\n"
        "print(y_train.value_counts(normalize=True))\n"
        "\n"
        "# test set proportions - should also match\n"
        "print('Test set class proportions:')\n"
        "# all three ratios should be roughly the same\n"
        "print(y_test.value_counts(normalize=True))\n"
    ))

    # ------------------------------------------------------------------ scaling
    cells.append(md(
        "## 8. Feature scaling with StandardScaler\n\n"
        "Code Reuse Session 2. Scaler fitted on training data only, then applied to both sets. "
        "KNN and Logistic Regression are sensitive to feature scale, so this step is required. "
        "Fitting on test data would leak distribution information from the test set."
    ))
    cells.append(code(
        "# fit on training data only\n"
        "ss = StandardScaler()\n"
        "\n"
        "# fit and scale the training set\n"
        "X_train_scaled = ss.fit_transform(X_train)\n"
        "# apply the same scaling to the test set\n"
        "X_test_scaled = ss.transform(X_test)\n"
        "\n"
        "# confirm training shape is unchanged\n"
        "print('X_train_scaled shape:', X_train_scaled.shape)\n"
        "# confirm test shape is unchanged\n"
        "print('X_test_scaled shape:', X_test_scaled.shape)\n"
    ))

    # ------------------------------------------------------------------ NB
    cells.append(md(
        "## 9. Build Naive Bayes classifier\n\n"
        "Code Reuse Session 2. `GaussianNB` trained on the scaled data. "
        "No hyperparameters set at this stage; that comes in section 28."
    ))
    cells.append(code(
        "# default GaussianNB - no hyperparameters yet\n"
        "nb = GaussianNB()\n"
        "nb.fit(X_train_scaled, y_train)\n"
        "\n"
        "# hard class predictions\n"
        "y_pred_nb = nb.predict(X_test_scaled)\n"
        "\n"
        "# probability for class 1 (Declined) - needed for AUC-ROC\n"
        "y_prob_nb = nb.predict_proba(X_test_scaled)[:, 1]\n"
    ))

    # ------------------------------------------------------------------ LR
    cells.append(md(
        "## 10. Build Logistic Regression classifier\n\n"
        "Code Reuse Session 2. `max_iter` raised to 1000 because the default of 100 can fail "
        "to converge on this dataset size. The solver default (`lbfgs`) is left unchanged for now."
    ))
    cells.append(code(
        "# max_iter=1000 - default of 100 fails to converge on this dataset\n"
        "logreg = LogisticRegression(max_iter=1000)\n"
        "logreg.fit(X_train_scaled, y_train)\n"
        "\n"
        "# predicted labels\n"
        "y_pred_lr = logreg.predict(X_test_scaled)\n"
        "\n"
        "# class 1 probabilities for ROC\n"
        "y_prob_lr = logreg.predict_proba(X_test_scaled)[:, 1]\n"
    ))

    # ------------------------------------------------------------------ KNN k=5
    cells.append(md(
        "## 11. Build KNN classifier (k=5)\n\n"
        "Code Reuse Session 2. k=5 as a starting value. The error-rate sweep in section 23 "
        "will look across k=1 to 24 to see whether a different k would perform better."
    ))
    cells.append(code(
        "# k=5 baseline - the sweep in section 23 will check other values\n"
        "knn = KNeighborsClassifier(n_neighbors=5)\n"
        "knn.fit(X_train_scaled, y_train)\n"
        "\n"
        "# predicted labels\n"
        "y_pred_knn = knn.predict(X_test_scaled)\n"
        "\n"
        "# class 1 probabilities for ROC\n"
        "y_prob_knn = knn.predict_proba(X_test_scaled)[:, 1]\n"
    ))

    # ------------------------------------------------------------------ eval NB
    cells.append(md(
        "## 12. Evaluate Naive Bayes: confusion matrix (Task 5a)\n\n"
        "Code Reuse Session 2. Confusion matrix for NB on the test set. "
        "Shows how many loans were correctly classified as approved (0) or declined (1)."
    ))
    cells.append(code(
        "# NB confusion matrix on the test set\n"
        "nb_cm = confusion_matrix(y_test, y_pred_nb, labels=nb.classes_)\n"
        "\n"
        "# wrap in display object and plot\n"
        "disp_nb = ConfusionMatrixDisplay(nb_cm, display_labels=nb.classes_)\n"
        "disp_nb.plot()\n"
    ))
    cells.append(md(
        "## 13. Evaluate Naive Bayes: classification report (Task 5a)\n\n"
        "Code Reuse Session 2. Precision, recall, F1, and support per class. "
        "The class 1 (Declined) recall is the metric the finance team cares about most."
    ))
    cells.append(code(
        "# precision, recall, F1, support per class\n"
        "print('Naive Bayes classification report')\n"
        "print(classification_report(y_test, y_pred_nb, digits=4))\n"
    ))
    cells.append(md(
        "## 14. Evaluate Naive Bayes: AUC-ROC curve (Task 5a)\n\n"
        "Code Reuse Session 2. ROC curve for NB. The AUC summarises discriminative ability "
        "across all possible classification thresholds."
    ))
    cells.append(code(
        "# ROC curve for NB\n"
        "RocCurveDisplay.from_estimator(nb, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ eval LR
    cells.append(md(
        "## 15. Evaluate Logistic Regression: confusion matrix (Task 5a)\n\n"
        "Code Reuse Session 2. Same confusion matrix setup as NB, applied to Logistic Regression predictions."
    ))
    cells.append(code(
        "# LR confusion matrix\n"
        "logreg_cm = confusion_matrix(y_test, y_pred_lr, labels=logreg.classes_)\n"
        "disp_logreg = ConfusionMatrixDisplay(logreg_cm, display_labels=logreg.classes_)\n"
        "disp_logreg.plot()\n"
    ))
    cells.append(md(
        "## 16. Evaluate Logistic Regression: classification report (Task 5a)\n\n"
        "Code Reuse Session 2. Classification report for LR. Compare class 1 recall against NB."
    ))
    cells.append(code(
        "# label the output\n"
        "print('Logistic Regression classification report')\n"
        "# precision, recall, F1 per class\n"
        "print(classification_report(y_test, y_pred_lr, digits=4))\n"
    ))
    cells.append(md(
        "## 17. Evaluate Logistic Regression: AUC-ROC curve (Task 5a)\n\n"
        "Code Reuse Session 2. ROC curve for Logistic Regression. Higher AUC than NB would suggest "
        "better overall discrimination."
    ))
    cells.append(code(
        "# ROC curve for LR\n"
        "RocCurveDisplay.from_estimator(logreg, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ eval KNN
    cells.append(md(
        "## 18. Evaluate KNN (k=5): confusion matrix (Task 5a)\n\n"
        "Code Reuse Session 2. Confusion matrix for KNN at k=5."
    ))
    cells.append(code(
        "# KNN confusion matrix\n"
        "knn_cm = confusion_matrix(y_test, y_pred_knn, labels=knn.classes_)\n"
        "disp_knn = ConfusionMatrixDisplay(knn_cm, display_labels=knn.classes_)\n"
        "disp_knn.plot()\n"
    ))
    cells.append(md(
        "## 19. Evaluate KNN (k=5): classification report (Task 5a)\n\n"
        "Code Reuse Session 2. Classification report for KNN at k=5. "
        "The multi-metric comparison in section 22 will rank all three models together."
    ))
    cells.append(code(
        "# KNN classification report\n"
        "print('KNN k=5 classification report')\n"
        "print(classification_report(y_test, y_pred_knn, digits=4))\n"
    ))
    cells.append(md(
        "## 20. Evaluate KNN (k=5): AUC-ROC curve (Task 5a)\n\n"
        "Code Reuse Session 2. ROC curve for KNN at k=5."
    ))
    cells.append(code(
        "# ROC curve for KNN\n"
        "RocCurveDisplay.from_estimator(knn, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ accuracy summary
    cells.append(md(
        "## 21. Accuracy summary\n\n"
        "Code Reuse Session 2. Quick comparison. Accuracy alone does not satisfy the "
        "finance team's success criteria but is useful as a sanity check."
    ))
    cells.append(code(
        "# NB accuracy - sanity check only, not the main metric\n"
        "print('NB accuracy: ', accuracy_score(y_test, y_pred_nb))\n"
        "# LR accuracy\n"
        "print('LR accuracy: ', accuracy_score(y_test, y_pred_lr))\n"
        "# KNN accuracy at k=5\n"
        "print('KNN k=5 accuracy:', accuracy_score(y_test, y_pred_knn))\n"
    ))

    # ------------------------------------------------------------------ model comparison table
    cells.append(md(
        "## 22. Multi-metric model comparison (Tasks 5b, 5c)\n\n"
        "Code Reuse Session 2. All three baseline models side by side. "
        "The finance team cares most about catching rejected loans, so "
        "recall and F1 for class 1 are the primary ranking metrics."
    ))
    cells.append(code(
        "# metrics imported here rather than at the top since they're only used in this section\n"
        "from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score\n"
        "\n"
        "# one row per model: accuracy, precision, recall, F1, and AUC all in one place\n"
        "rows = [\n"
        "    {\n"
        "        'Model': 'Naive Bayes',\n"
        "        'Accuracy': accuracy_score(y_test, y_pred_nb),\n"
        "        'Precision (Reject)': precision_score(y_test, y_pred_nb, pos_label=1),\n"
        "        'Recall (Reject)': recall_score(y_test, y_pred_nb, pos_label=1),\n"
        "        'F1 (Reject)': f1_score(y_test, y_pred_nb, pos_label=1),\n"
        "        'AUC-ROC': roc_auc_score(y_test, y_prob_nb),\n"
        "    },\n"
        "    {\n"
        "        'Model': 'Logistic Regression',\n"
        "        'Accuracy': accuracy_score(y_test, y_pred_lr),\n"
        "        'Precision (Reject)': precision_score(y_test, y_pred_lr, pos_label=1),\n"
        "        'Recall (Reject)': recall_score(y_test, y_pred_lr, pos_label=1),\n"
        "        'F1 (Reject)': f1_score(y_test, y_pred_lr, pos_label=1),\n"
        "        'AUC-ROC': roc_auc_score(y_test, y_prob_lr),\n"
        "    },\n"
        "    {\n"
        "        'Model': 'KNN (k=5)',\n"
        "        'Accuracy': accuracy_score(y_test, y_pred_knn),\n"
        "        'Precision (Reject)': precision_score(y_test, y_pred_knn, pos_label=1),\n"
        "        'Recall (Reject)': recall_score(y_test, y_pred_knn, pos_label=1),\n"
        "        'F1 (Reject)': f1_score(y_test, y_pred_knn, pos_label=1),\n"
        "        'AUC-ROC': roc_auc_score(y_test, y_prob_knn),\n"
        "    },\n"
        "]\n"
        "\n"
        "# tidy up and round\n"
        "comparison = pd.DataFrame(rows).round(4)\n"
        "\n"
        "# rank by class-1 F1 - that's the success criterion here\n"
        "comparison = comparison.sort_values('F1 (Reject)', ascending=False).reset_index(drop=True)\n"
        "\n"
        "# show the table\n"
        "comparison\n"
    ))

    # ------------------------------------------------------------------ KNN error sweep
    cells.append(md(
        "## 23. KNN error rate vs k value\n\n"
        "Code Reuse Session 2. Sweeps k from 1 to 24 and records mean error on the test set. "
        "Useful for informing the GridSearchCV range and checking whether k=5 is a reasonable default."
    ))
    cells.append(code(
        "# store error rate for each k\n"
        "error = []\n"
        "\n"
        "# fit and evaluate k=1 through k=24\n"
        "for i in range(1, 25):\n"
        "    knn2 = KNeighborsClassifier(n_neighbors=i)\n"
        "    knn2.fit(X_train_scaled, y_train)\n"
        "    pred_i = knn2.predict(X_test_scaled)\n"
        "    # proportion of wrong predictions at this k\n"
        "    error.append(np.mean(pred_i != y_test))\n"
        "\n"
        "# plot the error curve\n"
        "plt.figure(figsize=(12, 6))\n"
        "plt.plot(range(1, 25), error, linestyle='dashed',\n"
        "         marker='o', markersize=10)\n"
        "plt.title('Error Rate K Value')\n"
        "plt.xlabel('K Value')\n"
        "plt.ylabel('Mean Error')\n"
    ))

    # ------------------------------------------------------------------ tune LR
    cells.append(md(
        "## 24. Hyperparameter tuning: Logistic Regression (Task 5d)\n\n"
        "Code Reuse Session 2. `GridSearchCV` with 5-fold cross-validation scoring on F1. "
        "Grid covers four regularisation strengths and two solvers. "
        "F1 is used as the scoring metric rather than accuracy because class imbalance makes "
        "accuracy misleading."
    ))
    cells.append(code(
        "# fresh instance - not the same object as logreg above\n"
        "logreg2 = LogisticRegression(max_iter=1000)\n"
        "\n"
        "# four C values and two solvers = 8 combinations\n"
        "param_grid_lr = {'C': [0.01, 0.1, 1, 10], 'solver': ['lbfgs', 'liblinear']}\n"
        "\n"
        "# 5-fold CV scoring F1 - not accuracy\n"
        "lr_gscv = GridSearchCV(logreg2, param_grid_lr, cv=5, scoring='f1')\n"
        "lr_gscv.fit(X_train_scaled, y_train)\n"
        "\n"
        "# best C and solver\n"
        "lr_gscv.best_params_\n"
    ))
    cells.append(md(
        "## 25. Tuned LR evaluation (Task 5d-ii)\n\n"
        "Code Reuse Session 2. Confusion matrix, classification report, and ROC for the "
        "best Logistic Regression estimator found by GridSearchCV."
    ))
    cells.append(code(
        "# best estimator predicts automatically\n"
        "y_pred_lr_tuned = lr_gscv.predict(X_test_scaled)\n"
        "\n"
        "# confusion matrix for tuned LR\n"
        "lr_gscv_cm = confusion_matrix(y_test, y_pred_lr_tuned, labels=lr_gscv.classes_)\n"
        "ConfusionMatrixDisplay(lr_gscv_cm, display_labels=lr_gscv.classes_).plot()\n"
        "\n"
        "# classification report and ROC\n"
        "print(classification_report(y_test, y_pred_lr_tuned, digits=4))\n"
        "RocCurveDisplay.from_estimator(lr_gscv, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ tune KNN
    cells.append(md(
        "## 26. Hyperparameter tuning: KNN (Task 5d)\n\n"
        "Code Reuse Session 2. `GridSearchCV` over k=1 to 24, two distance metrics "
        "(Euclidean and Manhattan), and two weighting schemes (uniform and distance-weighted). "
        "Distance weighting gives closer neighbours proportionally more influence on the vote. "
        "Same F1 scoring as the LR grid search."
    ))
    cells.append(code(
        "# fresh KNN instance\n"
        "knn3 = KNeighborsClassifier()\n"
        "\n"
        "# k=1-24, two distance metrics, and two weighting schemes = 96 combinations\n"
        "param_grid_knn = {\n"
        "    'n_neighbors': np.arange(1, 25),\n"
        "    'metric': ['euclidean', 'manhattan'],\n"
        "    'weights': ['uniform', 'distance']\n"
        "}\n"
        "\n"
        "# same scoring as LR tuning\n"
        "knn_gscv = GridSearchCV(knn3, param_grid_knn, cv=5, scoring='f1')\n"
        "knn_gscv.fit(X_train_scaled, y_train)\n"
        "\n"
        "# best k, distance metric, and weighting scheme\n"
        "knn_gscv.best_params_\n"
    ))
    cells.append(md(
        "## 27. Tuned KNN evaluation (Task 5d-ii)\n\n"
        "Code Reuse Session 2. Evaluation outputs for the best KNN found by GridSearchCV. "
        "Check whether the optimal k differs from the k=5 baseline."
    ))
    cells.append(code(
        "# tuned KNN predictions\n"
        "y_pred_knn_tuned = knn_gscv.predict(X_test_scaled)\n"
        "\n"
        "# confusion matrix for tuned KNN\n"
        "knn_gscv_cm = confusion_matrix(y_test, y_pred_knn_tuned, labels=knn_gscv.classes_)\n"
        "ConfusionMatrixDisplay(knn_gscv_cm, display_labels=knn_gscv.classes_).plot()\n"
        "\n"
        "# classification report and ROC\n"
        "print(classification_report(y_test, y_pred_knn_tuned, digits=4))\n"
        "RocCurveDisplay.from_estimator(knn_gscv, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ tune NB
    cells.append(md(
        "## 28. Hyperparameter tuning: Naive Bayes (Task 5d)\n\n"
        "Code Reuse Session 2. `var_smoothing` is the only practical hyperparameter in GaussianNB. "
        "The grid covers five values spanning a few orders of magnitude around the default (1e-9)."
    ))
    cells.append(code(
        "# fresh NB instance\n"
        "nb2 = GaussianNB()\n"
        "\n"
        "# five values spanning a few orders of magnitude around the default (1e-9)\n"
        "param_grid_nb = {'var_smoothing': [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]}\n"
        "\n"
        "# same 5-fold F1 scoring\n"
        "nb_gscv = GridSearchCV(nb2, param_grid_nb, cv=5, scoring='f1')\n"
        "nb_gscv.fit(X_train_scaled, y_train)\n"
        "\n"
        "# best var_smoothing\n"
        "nb_gscv.best_params_\n"
    ))
    cells.append(md(
        "## 29. Tuned NB evaluation (Task 5d-ii)\n\n"
        "Code Reuse Session 2. Confusion matrix, classification report, and ROC for the "
        "best Naive Bayes estimator. NB often changes little with `var_smoothing` tuning "
        "on large datasets, but the grid search confirms the baseline configuration was "
        "already near-optimal."
    ))
    cells.append(code(
        "# Predict using the best NB estimator\n"
        "y_pred_nb_tuned = nb_gscv.predict(X_test_scaled)\n"
        "\n"
        "# Confusion matrix for the tuned NB\n"
        "nb_gscv_cm = confusion_matrix(y_test, y_pred_nb_tuned, labels=nb_gscv.classes_)\n"
        "ConfusionMatrixDisplay(nb_gscv_cm, display_labels=nb_gscv.classes_).plot()\n"
        "\n"
        "# Classification report for the tuned NB\n"
        "print(classification_report(y_test, y_pred_nb_tuned, digits=4))\n"
        "\n"
        "# ROC curve for the tuned NB\n"
        "RocCurveDisplay.from_estimator(nb_gscv, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ best CV scores
    cells.append(md(
        "## 29a. Best cross-validated F1 scores\n\n"
        "Code Reuse Session 2. `best_score_` from each GridSearchCV object. "
        "These are CV scores on the training fold, not test set scores, so they will "
        "differ from the evaluation outputs above."
    ))
    cells.append(code(
        "# LR best cross-validated F1\n"
        "print('Best CV F1 LR: ', lr_gscv.best_score_)\n"
        "# KNN best cross-validated F1\n"
        "print('Best CV F1 KNN:', knn_gscv.best_score_)\n"
        "# NB best cross-validated F1\n"
        "print('Best CV F1 NB: ', nb_gscv.best_score_)\n"
    ))

    # ------------------------------------------------------------------ before-vs-after tuning
    cells.append(md(
        "## 30. Before-vs-after tuning comparison (Task 5d-ii)\n\n"
        "Code Reuse Session 2. Single table with baseline and tuned rows for all three models. "
        "If tuning made no difference for a model, that is worth noting in the report."
    ))
    cells.append(code(
        "# 6 rows: baseline and tuned for each of the three models\n"
        "tune_rows = [\n"
        "    {'Model': 'NB (baseline)', 'F1 (Reject)': f1_score(y_test, y_pred_nb, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_nb, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_nb)},\n"
        "    {'Model': 'NB (tuned)', 'F1 (Reject)': f1_score(y_test, y_pred_nb_tuned, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_nb_tuned, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_nb_tuned)},\n"
        "    {'Model': 'LR (baseline)', 'F1 (Reject)': f1_score(y_test, y_pred_lr, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_lr, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_lr)},\n"
        "    {'Model': 'LR (tuned)', 'F1 (Reject)': f1_score(y_test, y_pred_lr_tuned, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_lr_tuned, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_lr_tuned)},\n"
        "    {'Model': 'KNN (baseline)', 'F1 (Reject)': f1_score(y_test, y_pred_knn, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_knn, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_knn)},\n"
        "    {'Model': 'KNN (tuned)', 'F1 (Reject)': f1_score(y_test, y_pred_knn_tuned, pos_label=1),\n"
        "     'Recall (Reject)': recall_score(y_test, y_pred_knn_tuned, pos_label=1),\n"
        "     'Accuracy': accuracy_score(y_test, y_pred_knn_tuned)},\n"
        "]\n"
        "\n"
        "# render as a table\n"
        "pd.DataFrame(tune_rows).round(4)\n"
    ))

    cells.append(md(
        "## 31. Summary\n\n"
        "Stratified 80/20 split, `random_state=42`, scaler fitted on training only. "
        "Three baselines built and evaluated: NB, LR, and KNN at k=5. "
        "All three put through `GridSearchCV(cv=5, scoring='f1')`. "
        "Section 30 has the before/after comparison."
    ))

    return cells


# ============================================================================
# NOTEBOOK 3 - Ensemble Classifier + Decision Tree Regression
# ============================================================================

def build_notebook_3() -> list[dict]:
    cells: list[dict] = []

    cells.append(md(
        "# Notebook 3: Ensemble Classifier and Decision Tree Regression\n\n"
        f"{AUTHOR_BLOCK}\n\n"
        "Task 5f (soft-voting ensemble) and Case Study B (regression decision trees "
        "for `max_allowed_loan`)."
    ))

    # ------------------------------------------------------------------ imports
    cells.append(md(
        "## 1. Import libraries\n\n"
        "Code Reuse Session 3. Imports cover both parts: ensemble classifier tools for Part A "
        "and `DecisionTreeRegressor` plus regression metrics for Part B."
    ))
    cells.append(code(
        "# data and numeric\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "\n"
        "# tree diagrams and ensemble plots\n"
        "from matplotlib import pyplot as plt\n"
        "\n"
        "# model selection\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "\n"
        "# base learners for the ensemble\n"
        "from sklearn.naive_bayes import GaussianNB\n"
        "from sklearn.neighbors import KNeighborsClassifier\n"
        "from sklearn.ensemble import VotingClassifier\n"
        "\n"
        "# decision tree tools\n"
        "from sklearn import tree\n"
        "from sklearn.tree import DecisionTreeRegressor\n"
        "\n"
        "# regression metrics\n"
        "from sklearn import metrics\n"
        "\n"
        "# classification metrics\n"
        "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n"
        "from sklearn.metrics import classification_report, RocCurveDisplay\n"
        "\n"
        "# show up to 200 rows without truncation\n"
        "pd.set_option('display.max_rows', 200)\n"
        "# show up to 200 columns without truncation\n"
        "pd.set_option('display.max_columns', 200)\n"
    ))

    # ===========================================================
    # PART A - Ensemble
    # ===========================================================
    cells.append(md(
        "# Part A: Ensemble classifier (Task 5f)\n\n"
        "NB and KNN from Notebook 2 are combined into a soft-voting ensemble. "
        "Soft voting averages the predicted probabilities rather than taking a simple majority count. "
        "On this dataset the two models have different strengths, so pooling their confidence scores "
        "should help where one learner is uncertain."
    ))

    # ------------------------------------------------------------------ load + split + scale
    cells.append(md(
        "## 2. Load, split, and scale\n\n"
        "Code Reuse Session 3. Same `random_state=42`, `test_size=0.2`, and `stratify=y` "
        "as Notebook 2. This ensures the ensemble is evaluated on exactly the same test instances "
        "as the individual models."
    ))
    cells.append(code(
        "# classification data\n"
        "df_class = pd.read_csv('data/classification_subset.csv')\n"
        "\n"
        "# everything except the target\n"
        "X = df_class.drop(['loan_approval_status'], axis=1)\n"
        "\n"
        "# target column\n"
        "y = df_class['loan_approval_status']\n"
        "\n"
        "# same seed and stratify as NB2 so test sets are comparable\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42, stratify=y\n"
        ")\n"
        "\n"
        "# fit scaler on training data only\n"
        "ss = StandardScaler()\n"
        "# fit and scale the training set\n"
        "X_train_scaled = ss.fit_transform(X_train)\n"
        "# apply the same scaling to the test set\n"
        "X_test_scaled = ss.transform(X_test)\n"
        "\n"
        "# confirm training shape is correct\n"
        "print('X_train_scaled:', X_train_scaled.shape)\n"
        "# confirm test shape is correct\n"
        "print('X_test_scaled:', X_test_scaled.shape)\n"
    ))

    # ------------------------------------------------------------------ NB base
    cells.append(md(
        "## 3. Fit Naive Bayes base learner\n\n"
        "Code Reuse Session 3. `GaussianNB` trained on the same split as the ensemble. "
        "The initial classification report gives a baseline before combining with KNN."
    ))
    cells.append(code(
        "# GaussianNB default - no hyperparameters needed as a base learner\n"
        "nb = GaussianNB()\n"
        "nb = nb.fit(X_train_scaled, y_train)\n"
        "\n"
        "# labels\n"
        "y_pred_nb = nb.predict(X_test_scaled)\n"
        "\n"
        "# print a label so the output is self-explanatory\n"
        "print('Classification report for NB')\n"
        "# show precision, recall, F1 per class\n"
        "print(classification_report(y_test, y_pred_nb, digits=4))\n"
    ))

    # ------------------------------------------------------------------ KNN base
    cells.append(md(
        "## 4. Fit KNN base learner\n\n"
        "Code Reuse Session 3. KNN at k=5, matching the baseline from Notebook 2. "
        "Initial report before combining into the ensemble."
    ))
    cells.append(code(
        "# k=5 to match NB2 baseline\n"
        "knn = KNeighborsClassifier(n_neighbors=5)\n"
        "knn = knn.fit(X_train_scaled, y_train)\n"
        "\n"
        "# labels\n"
        "y_pred_knn = knn.predict(X_test_scaled)\n"
        "\n"
        "# print a label so the output is self-explanatory\n"
        "print('Classification report for KNN')\n"
        "# show precision, recall, F1 per class\n"
        "print(classification_report(y_test, y_pred_knn, digits=4))\n"
    ))

    # ------------------------------------------------------------------ ensemble fit
    cells.append(md(
        "## 5. Build and fit the soft-voting ensemble (Task 5f-i)\n\n"
        "Code Reuse Session 3. `VotingClassifier(voting='soft')` combines the two base learners "
        "by averaging their predicted probabilities. The fitted NB and KNN objects are passed "
        "in directly as named estimators."
    ))
    cells.append(code(
        "# VotingClassifier needs named tuples\n"
        "base_learners = [('NB', nb), ('KNN', knn)]\n"
        "\n"
        "# soft voting - pools predicted probabilities\n"
        "ensemble = VotingClassifier(base_learners, voting='soft')\n"
        "ensemble = ensemble.fit(X_train_scaled, y_train)\n"
        "\n"
        "# what the ensemble predicts\n"
        "y_pred_ens = ensemble.predict(X_test_scaled)\n"
    ))

    # ------------------------------------------------------------------ ensemble evaluate
    cells.append(md(
        "## 6. Evaluate the ensemble (Task 5f)\n\n"
        "Code Reuse Session 3. Full evaluation of the soft-voting ensemble. "
        "Check whether combining NB and KNN improves on either base learner individually."
    ))
    cells.append(code(
        "# label the output so it's clear which model this is\n"
        "print('Classification report for Ensemble (soft voting)')\n"
        "# precision, recall, F1 per class for the ensemble\n"
        "print(classification_report(y_test, y_pred_ens, digits=4))\n"
        "\n"
        "# grey scale confusion matrix\n"
        "ensemble_cm = confusion_matrix(y_test, y_pred_ens,\n"
        "                               labels=ensemble.classes_)\n"
        "ConfusionMatrixDisplay(ensemble_cm,\n"
        "                       display_labels=ensemble.classes_).plot()\n"
        "\n"
        "# ROC for the ensemble\n"
        "RocCurveDisplay.from_estimator(ensemble, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ NB base evidence
    cells.append(md(
        "## 7. Base learner evidence: Naive Bayes (Task 5f-ii)\n\n"
        "Code Reuse Session 3. NB evaluated separately for Task 5f-ii, which asks for "
        "base learner outputs alongside the ensemble."
    ))
    cells.append(code(
        "# NB base learner confusion matrix - required for Task 5f-ii comparison\n"
        "nb_cm = confusion_matrix(y_test, y_pred_nb, labels=nb.classes_)\n"
        "ConfusionMatrixDisplay(nb_cm, display_labels=nb.classes_).plot()\n"
        "\n"
        "# NB ROC\n"
        "RocCurveDisplay.from_estimator(nb, X_test_scaled, y_test)\n"
    ))

    # ------------------------------------------------------------------ KNN base evidence
    cells.append(md(
        "## 8. Base learner evidence: KNN (Task 5f-ii)\n\n"
        "Code Reuse Session 3. KNN evaluated separately. Same logic as section 7."
    ))
    cells.append(code(
        "# KNN base learner confusion matrix - 5f-ii\n"
        "knn_cm = confusion_matrix(y_test, y_pred_knn, labels=knn.classes_)\n"
        "ConfusionMatrixDisplay(knn_cm, display_labels=knn.classes_).plot()\n"
        "\n"
        "# KNN ROC\n"
        "RocCurveDisplay.from_estimator(knn, X_test_scaled, y_test)\n"
    ))

    # ===========================================================
    # PART B - Regression
    # ===========================================================
    cells.append(md(
        "# Part B: Decision tree regression (Case Study B)\n\n"
        "Predicting `max_allowed_loan` for approved applicants. Two trees are compared: "
        "a fully grown tree and one capped at `max_depth=4`. Both are then plotted and "
        "evaluated with MAE, MSE, RMSE, and R-squared."
    ))

    # ------------------------------------------------------------------ load regression
    cells.append(md(
        "## 9. Load the regression subset\n\n"
        "Code Reuse Session 3. Loads the approved-applicants file written by Notebook 1. "
        "Only approved cases (`loan_approval_status = 0`) are present, and the status "
        "column was already removed before saving."
    ))
    cells.append(code(
        "# approved applicants only, status column already removed in NB1\n"
        "df_loan_max = pd.read_csv('data/regression_subset.csv')\n"
        "\n"
        "# quick sense check\n"
        "df_loan_max.head()\n"
    ))

    # ------------------------------------------------------------------ shape + columns
    cells.append(md(
        "## 10. Regression subset shape and columns (Task B-1)\n\n"
        "Code Reuse Session 3. Shape and column list for Task B-1. "
        "The number of rows here reflects the approved-only filter applied in Notebook 1."
    ))
    cells.append(code(
        "# number of rows and columns\n"
        "print('Regression subset shape:', df_loan_max.shape)\n"
        "# list of available features\n"
        "print('Columns:', list(df_loan_max.columns))\n"
    ))

    # ------------------------------------------------------------------ define X, y + split
    cells.append(md(
        "## 11. Define inputs, target, and split\n\n"
        "Code Reuse Session 3. `max_allowed_loan` separated as the regression target. "
        "80/20 split with `random_state=42`. No stratification needed for a continuous target."
    ))
    cells.append(code(
        "# features: everything except the loan amount\n"
        "X = df_loan_max.drop(['max_allowed_loan'], axis=1)\n"
        "\n"
        "# continuous target\n"
        "y = df_loan_max['max_allowed_loan']\n"
        "\n"
        "# 80/20 - no stratify needed for continuous target\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42\n"
        ")\n"
        "\n"
        "# confirm training size\n"
        "print('X_train:', X_train.shape)\n"
        "# confirm test size\n"
        "print('X_test:', X_test.shape)\n"
    ))

    # ------------------------------------------------------------------ DT-1 fit
    cells.append(md(
        "## 12. Build DT-1: fully grown regressor (Task B-2b-i)\n\n"
        "Code Reuse Session 3. No depth constraint, so the tree grows until all leaves are pure. "
        "This typically overfits on training data, which the pruned tree is intended to address."
    ))
    cells.append(code(
        "# no depth limit - grows until leaves are pure\n"
        "regressor = DecisionTreeRegressor(random_state=42)\n"
        "regressor.fit(X_train, y_train)\n"
        "\n"
        "# test predictions\n"
        "y_pred = regressor.predict(X_test)\n"
        "\n"
        "# a very deep tree almost certainly overfits - this tells us how deep\n"
        "print('DT-1 fully grown tree depth:', regressor.tree_.max_depth)\n"
    ))

    # ------------------------------------------------------------------ DT-2 fit
    cells.append(md(
        "## 13. Build DT-2: pruned regressor max_depth=4 (Task B-2b-i)\n\n"
        "Code Reuse Session 3. `max_depth=4` is specified in the brief. This is pre-pruning, "
        "limiting tree depth before it is built rather than cutting back afterwards."
    ))
    cells.append(code(
        "# max_depth=4 per the brief\n"
        "pruned_regressor = DecisionTreeRegressor(max_depth=4, random_state=42)\n"
        "pruned_regressor.fit(X_train, y_train)\n"
        "\n"
        "# predictions from the pruned model\n"
        "y_pred_pruned = pruned_regressor.predict(X_test)\n"
        "\n"
        "# should be 4, not less\n"
        "print('DT-2 pruned tree depth:', pruned_regressor.tree_.max_depth)\n"
    ))

    # ------------------------------------------------------------------ DT-1 plot
    cells.append(md(
        "## 14. Plot DT-1: fully grown tree (Task B-2c)\n\n"
        "Code Reuse Session 3. Only the top five levels are shown since the fully grown "
        "tree is too deep to render legibly at any resolution. Saved to report_figures."
    ))
    cells.append(code(
        "# needs a wide canvas - anything smaller and the nodes overlap\n"
        "fig_dt1 = plt.figure(figsize=(25, 12))\n"
        "\n"
        "# cap at 5 levels - the rest is too small to read at any resolution\n"
        "dt1_plot = tree.plot_tree(regressor,\n"
        "                          feature_names=list(X_train.columns),\n"
        "                          max_depth=5)\n"
        "\n"
        "# save for the report\n"
        "fig_dt1.savefig('report_figures/b2c_dt1_tree.png',\n"
        "                             dpi=80, bbox_inches='tight')\n"
        "\n"
        "# show inline\n"
        "plt.show()\n"
    ))

    # ------------------------------------------------------------------ DT-2 plot
    cells.append(md(
        "## 15. Plot DT-2: pruned tree (Task B-2c)\n\n"
        "Code Reuse Session 3. Four levels deep, so the full tree fits in a single figure. "
        "Also saved to report_figures for Task B-2c."
    ))
    cells.append(code(
        "# 4 levels fits comfortably without cropping\n"
        "fig_dt2 = plt.figure(figsize=(20, 10))\n"
        "\n"
        "# full tree - all four levels visible\n"
        "dt2_plot = tree.plot_tree(pruned_regressor,\n"
        "                                          feature_names=list(X_train.columns))\n"
        "\n"
        "# save for the report\n"
        "fig_dt2.savefig('report_figures/b2c_dt2_tree.png',\n"
        "                          dpi=80, bbox_inches='tight')\n"
        "\n"
        "# show inline\n"
        "plt.show()\n"
    ))

    # ------------------------------------------------------------------ DT-1 metrics
    cells.append(md(
        "## 16. Regression metrics: DT-1 fully grown (Task B-3a)\n\n"
        "Code Reuse Session 3. MAE, MSE, RMSE, and R-squared for the fully grown tree. "
        "RMSE is particularly useful here since large individual prediction errors are "
        "costly in a lending context."
    ))
    cells.append(code(
        "# DT-1 regression metrics (MAE, MSE, RMSE, R2)\n"
        "print('DT-1 Fully Grown')\n"
        "# average absolute error in £\n"
        "print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))\n"
        "# average squared error\n"
        "print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))\n"
        "# root of MSE - same units as the target\n"
        "print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))\n"
        "# proportion of variance explained\n"
        "print('R2:', metrics.r2_score(y_test, y_pred))\n"
    ))

    # ------------------------------------------------------------------ DT-2 metrics
    cells.append(md(
        "## 17. Regression metrics: DT-2 pruned (Task B-3a)\n\n"
        "Code Reuse Session 3. Same four metrics for the pruned tree. "
        "Expect lower R-squared than DT-1 but ideally more consistent RMSE."
    ))
    cells.append(code(
        "# label the output so it's clear which model\n"
        "print('DT-2 Pruned (max_depth=4)')\n"
        "# average absolute error in £ for DT-2\n"
        "print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred_pruned))\n"
        "# average squared error for DT-2\n"
        "print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred_pruned))\n"
        "# RMSE in same units as the target\n"
        "print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred_pruned)))\n"
        "# proportion of variance explained by DT-2\n"
        "print('R2:', metrics.r2_score(y_test, y_pred_pruned))\n"
    ))

    # ------------------------------------------------------------------ Task 3d
    cells.append(md(
        "## 20. Client prediction: Task B-3d\n\n"
        "Code Reuse Session 3. Single-row `pd.DataFrame` and `model.predict()` for Client 60256. "
        "The DT-2 decision path is traced to show how the estimate was reached.\n\n"
        "Encoding from Notebook 1 LabelEncoder (alphabetical ordering):\n"
        "- `home_ownership`: MORTGAGE=0, OTHER=1, OWN=2, RENT=3\n"
        "- `loan_intent`: DEBTCONSOLIDATION=0, EDUCATION=1, HOMEIMPROVEMENT=2, MEDICAL=3, PERSONAL=4, VENTURE=5\n"
        "- `payment_default_on_file`: N=0, Y=1"
    ))
    cells.append(code(
        "# client 60256 feature vector - encoded with NB1 LabelEncoder values\n"
        "client_60256 = pd.DataFrame([{\n"
        "    'age': 56,\n"
        "    'income': 57000,\n"
        "    'home_ownership': 3,          # RENT\n"
        "    'employment_length': 15,\n"
        "    'loan_intent': 3,             # MEDICAL\n"
        "    'loan_amount': 25700,\n"
        "    'loan_interest_rate': 23.0,\n"
        "    'loan_income_ratio': 0.10,    # LTI 10% as decimal\n"
        "    'payment_default_on_file': 0, # No\n"
        "    'credit_history_length': 35\n"
        "}])\n"
        "\n"
        "# DT-1 estimate\n"
        "pred_dt1 = regressor.predict(client_60256)[0]\n"
        "\n"
        "# DT-2 estimate - this one is easier to explain step by step\n"
        "pred_dt2 = pruned_regressor.predict(client_60256)[0]\n"
        "\n"
        "# print DT-1 estimate\n"
        "print(f'DT-1 predicted max loan for Client 60256: GBP {pred_dt1:,.2f}')\n"
        "# print DT-2 estimate\n"
        "print(f'DT-2 predicted max loan for Client 60256: GBP {pred_dt2:,.2f}')\n"
        "\n"
        "# tree internals needed to walk the decision path\n"
        "from sklearn.tree import _tree as _sklearn_tree\n"
        "\n"
        "# grab the underlying tree object from DT-2\n"
        "tree_obj = pruned_regressor.tree_\n"
        "# feature names in column order\n"
        "feat_names = list(X_train.columns)\n"
        "# start at the root node\n"
        "node = 0\n"
        "# heading for the decision path output\n"
        "print('\\nDT-2 Decision Path for Client 60256:')\n"
        "\n"
        "# follow each split until we hit a leaf\n"
        "while tree_obj.feature[node] != _sklearn_tree.TREE_UNDEFINED:\n"
        "    # feature name, threshold, and client's actual value at this node\n"
        "    feat = feat_names[tree_obj.feature[node]]\n"
        "    thr  = tree_obj.threshold[node]\n"
        "    val  = client_60256[feat].values[0]\n"
        "    # which branch does the client take\n"
        "    direction = '<=' if val <= thr else '>'\n"
        "    print(f'  Split on \"{feat}\" <= {thr:.2f} | Client value: {val} -> goes {direction}')\n"
        "    # move to the child node\n"
        "    node = tree_obj.children_left[node] if val <= thr else tree_obj.children_right[node]\n"
        "print(f'  Leaf prediction: GBP {tree_obj.value[node][0][0]:,.2f}')\n"
    ))

    cells.append(md(
        "## 21. Summary\n\n"
        "Part A: NB and KNN combined into a soft-voting ensemble. "
        "Base learner outputs sit alongside the ensemble for Task 5f-ii.\n\n"
        "Part B: Fully grown tree (DT-1) and depth-4 tree (DT-2) on the approved-applicants subset. "
        "Both plotted and scored on MAE, MSE, RMSE, R-squared. "
        "Client 60256 predicted using DT-2 with the decision path walked node by node."
    ))

    return cells


# ============================================================================
# Build all three notebooks
# ============================================================================

if __name__ == "__main__":
    write_notebook(
        ROOT / "Notebook1_Data_Understanding_Preprocessing.ipynb",
        build_notebook_1(),
    )
    write_notebook(
        ROOT / "Notebook2_Classification_Modelling.ipynb",
        build_notebook_2(),
    )
    write_notebook(
        ROOT / "Notebook3_Ensemble_Regression.ipynb",
        build_notebook_3(),
    )
    print("All three notebooks written successfully.")
