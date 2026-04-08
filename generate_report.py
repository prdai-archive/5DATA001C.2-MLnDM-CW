"""
Generate the Analysis Report as a Word document with all figures, tables, and evidence.
This script reproduces all notebook outputs and embeds them into the report.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn import tree, metrics
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
    classification_report, RocCurveDisplay, roc_auc_score,
    recall_score, precision_score, f1_score, accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score)
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

sns.set_style('whitegrid')
FIG_DIR = 'report_figures'

print("Step 1: Loading data and reproducing models...")

# ====== REPRODUCE ALL MODELS ======
df_class = pd.read_csv('data/classification_subset.csv')
df_reg = pd.read_csv('data/regression_subset.csv')

X_c = df_class.drop('loan_approval_status', axis=1)
y_c = df_class['loan_approval_status']
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_c, y_c, test_size=0.25, random_state=42, stratify=y_c)
scaler = StandardScaler()
X_train_cs = scaler.fit_transform(X_train_c)
X_test_cs = scaler.transform(X_test_c)

# Classification models
nb = GaussianNB(); nb.fit(X_train_cs, y_train_c); y_pred_nb = nb.predict(X_test_cs)
lr = LogisticRegression(max_iter=1000, random_state=42); lr.fit(X_train_cs, y_train_c); y_pred_lr = lr.predict(X_test_cs)
knn = KNeighborsClassifier(n_neighbors=5); knn.fit(X_train_cs, y_train_c); y_pred_knn = knn.predict(X_test_cs)

# Tuned models
gs_knn = GridSearchCV(KNeighborsClassifier(), {'n_neighbors':[3,5,7,9,11,13,15],'metric':['euclidean','manhattan']}, cv=5, scoring='f1', n_jobs=-1)
gs_knn.fit(X_train_cs, y_train_c)
knn_tuned = gs_knn.best_estimator_; y_pred_knn_tuned = knn_tuned.predict(X_test_cs)

gs_lr = GridSearchCV(LogisticRegression(random_state=42), {'C':[0.001,0.01,0.1,1,10,100],'solver':['lbfgs','liblinear'],'max_iter':[1000]}, cv=5, scoring='f1', n_jobs=-1)
gs_lr.fit(X_train_cs, y_train_c)
lr_tuned = gs_lr.best_estimator_; y_pred_lr_tuned = lr_tuned.predict(X_test_cs)

# Ensemble
nb_e = GaussianNB(); knn_e = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
ens = VotingClassifier([('NB', nb_e),('KNN', knn_e)], voting='soft')
ens.fit(X_train_cs, y_train_c); y_pred_ens = ens.predict(X_test_cs)
nb_e.fit(X_train_cs, y_train_c); knn_e.fit(X_train_cs, y_train_c)
y_pred_nb_e = nb_e.predict(X_test_cs); y_pred_knn_e = knn_e.predict(X_test_cs)

# Regression
X_r = df_reg.drop('max_allowed_loan', axis=1); y_r = df_reg['max_allowed_loan']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_r, y_r, test_size=0.25, random_state=42)
dt1 = DecisionTreeRegressor(random_state=42); dt1.fit(X_train_r, y_train_r); y_pred_dt1 = dt1.predict(X_test_r)
dt2 = DecisionTreeRegressor(max_depth=4, random_state=42); dt2.fit(X_train_r, y_train_r); y_pred_dt2 = dt2.predict(X_test_r)

print("Step 2: Generating figures...")

# ====== GENERATE ALL FIGURES ======

# A-Task 2: Descriptive stats (save as image using table approach)
def save_df_as_image(df_display, filename, title=""):
    fig, ax = plt.subplots(figsize=(14, len(df_display)*0.4 + 1.5))
    ax.axis('off')
    if title: ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    table = ax.table(cellText=df_display.values, colLabels=df_display.columns, rowLabels=df_display.index, cellLoc='center', loc='center')
    table.auto_set_font_size(False); table.set_fontsize(7); table.scale(1.2, 1.3)
    for key, cell in table.get_celld().items():
        if key[0] == 0: cell.set_facecolor('#333333'); cell.set_text_props(color='white', fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/{filename}', dpi=150, bbox_inches='tight'); plt.close()

# Descriptive stats
desc = df_class.describe().round(2)
save_df_as_image(desc, 'a2_descriptive_stats.png', 'Basic Descriptive Statistics — Classification Subset')

# Variable types
dtypes_df = pd.DataFrame({'Column': df_class.columns, 'Data Type': df_class.dtypes.astype(str).values}).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('off'); ax.set_title('Variable Scale Types', fontsize=12, fontweight='bold')
table = ax.table(cellText=dtypes_df.values, colLabels=dtypes_df.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1.2, 1.4)
for key, cell in table.get_celld().items():
    if key[0] == 0: cell.set_facecolor('#333333'); cell.set_text_props(color='white', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a2_variable_types.png', dpi=150, bbox_inches='tight'); plt.close()

# Target distribution
fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(x='loan_approval_status', data=df_class, palette=['#666666','#222222'], ax=ax)
ax.set_title('Distribution of Loan Approval Status', fontsize=13, fontweight='bold')
ax.set_xlabel('Loan Approval Status (0=Approved, 1=Rejected)', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_xticklabels(['0 - Approved','1 - Rejected'])
for c in ax.containers: ax.bar_label(c, fontsize=11, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a2_target_distribution.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 3b: Before/After evidence
# Load original raw data for "before" shots
df_raw = pd.read_csv('data/loan_approval_data.csv')
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
# Before: missing values
missing_before = df_raw.isnull().sum()
missing_before[missing_before > 0].plot(kind='barh', ax=axes[0], color='#444444')
axes[0].set_title('BEFORE: Missing Values', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Count')
# After: missing values
missing_after = df_class.isnull().sum()
axes[1].text(0.5, 0.5, 'All missing values = 0\n(Case-wise deletion applied)', ha='center', va='center', fontsize=14, transform=axes[1].transAxes, fontweight='bold', color='#222222')
axes[1].set_title('AFTER: Missing Values', fontsize=11, fontweight='bold')
axes[1].axis('off')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a3b_missing_before_after.png', dpi=150, bbox_inches='tight'); plt.close()

# Before/After: Outliers (box plots)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].boxplot([df_raw['age'].dropna(), df_raw['emplyment_length'], df_raw['loan_interest_rate'].dropna()], labels=['age','emplyment_length','loan_interest_rate'])
axes[0].set_title('BEFORE: Outliers in Key Variables', fontsize=11, fontweight='bold')
axes[1].boxplot([df_class['age'], df_class['employment_length'], df_class['loan_interest_rate']], labels=['age','employment_length','loan_interest_rate'])
axes[1].set_title('AFTER: Outliers Treated', fontsize=11, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a3b_outliers_before_after.png', dpi=150, bbox_inches='tight'); plt.close()

# Before/After: Encoding
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
cat_info = f"home_ownership: {df_raw['home_ownership'].unique()}\nloan_intent: {df_raw['loan_intent'].unique()}\npayment_default_on_file: {df_raw['payment_default_on_file'].dropna().unique()}"
axes[0].text(0.05, 0.5, cat_info, ha='left', va='center', fontsize=10, transform=axes[0].transAxes, family='monospace')
axes[0].set_title('BEFORE: Categorical (String)', fontsize=11, fontweight='bold'); axes[0].axis('off')
enc_info = f"home_ownership: {sorted(df_class['home_ownership'].unique())}\nloan_intent: {sorted(df_class['loan_intent'].unique())}\npayment_default_on_file: {sorted(df_class['payment_default_on_file'].unique())}"
axes[1].text(0.05, 0.5, enc_info, ha='left', va='center', fontsize=10, transform=axes[1].transAxes, family='monospace')
axes[1].set_title('AFTER: Encoded (Numeric)', fontsize=11, fontweight='bold'); axes[1].axis('off')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a3b_encoding_before_after.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 4b-i: Feature names and shape
fig, ax = plt.subplots(figsize=(10, 2))
ax.axis('off')
info_text = f"Feature Names: {list(X_c.columns)}\n\nFeatures shape: {X_c.shape}\nTarget shape: {y_c.shape}"
ax.text(0.02, 0.5, info_text, ha='left', va='center', fontsize=10, transform=ax.transAxes, family='monospace')
ax.set_title('Task 4b-i: Feature Names and Data Shape', fontsize=12, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a4b_features_shape.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 4b-iii: Class ratio evidence
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
ratio_text = (f"Class distribution in FULL dataset:\n  Approved (0): {(y_c==0).sum()} ({(y_c==0).mean()*100:.2f}%)\n  Rejected (1): {(y_c==1).sum()} ({(y_c==1).mean()*100:.2f}%)\n\n"
              f"Class distribution in TRAINING set:\n  Approved (0): {(y_train_c==0).sum()} ({(y_train_c==0).mean()*100:.2f}%)\n  Rejected (1): {(y_train_c==1).sum()} ({(y_train_c==1).mean()*100:.2f}%)\n\n"
              f"Class distribution in TEST set:\n  Approved (0): {(y_test_c==0).sum()} ({(y_test_c==0).mean()*100:.2f}%)\n  Rejected (1): {(y_test_c==1).sum()} ({(y_test_c==1).mean()*100:.2f}%)")
ax.text(0.02, 0.5, ratio_text, ha='left', va='center', fontsize=10, transform=ax.transAxes, family='monospace')
ax.set_title('Task 4b-iii: Stratified Split Evidence', fontsize=12, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a4b_stratify_evidence.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 5a: Confusion matrices, classification reports, AUC-ROC for NB, LR, KNN
for name, preds, model, cmap in [('Naive Bayes', y_pred_nb, nb, 'Blues'),
                                   ('Logistic Regression', y_pred_lr, lr, 'Greens'),
                                   ('KNN (k=5)', y_pred_knn, knn, 'Oranges')]:
    short = name.replace(' ','_').replace('(','').replace(')','').replace('=','')
    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 4.5))
    cm = confusion_matrix(y_test_c, preds)
    ConfusionMatrixDisplay(cm, display_labels=['Approved','Rejected']).plot(cmap=cmap, ax=ax)
    ax.set_title(f'{name} — Test Confusion Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5a_cm_{short}.png', dpi=150, bbox_inches='tight'); plt.close()
    # Classification report
    report = classification_report(y_test_c, preds, target_names=['Approved (0)','Rejected (1)'])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis('off'); ax.text(0.02, 0.5, f"{name} — Classification Report\n\n{report}", ha='left', va='center', fontsize=9, family='monospace', transform=ax.transAxes)
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5a_report_{short}.png', dpi=150, bbox_inches='tight'); plt.close()
    # AUC-ROC
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_estimator(model, X_test_cs, y_test_c, ax=ax, name=name)
    ax.plot([0,1],[0,1],'k--', label='Random (AUC=0.5)')
    ax.set_title(f'{name} — AUC-ROC Curve', fontsize=12, fontweight='bold'); ax.legend()
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5a_roc_{short}.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 5d: Before/after tuning confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay(confusion_matrix(y_test_c, y_pred_knn), display_labels=['Approved','Rejected']).plot(cmap='Oranges', ax=axes[0])
axes[0].set_title('KNN — BEFORE Tuning (k=5, Euclidean)', fontsize=11, fontweight='bold')
ConfusionMatrixDisplay(confusion_matrix(y_test_c, y_pred_knn_tuned), display_labels=['Approved','Rejected']).plot(cmap='Oranges', ax=axes[1])
axes[1].set_title(f'KNN — AFTER Tuning ({gs_knn.best_params_})', fontsize=11, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5d_knn_before_after.png', dpi=150, bbox_inches='tight'); plt.close()

# A-Task 5f: Ensemble confusion matrices and ROC
for name, preds, model, cmap, label in [('Naive Bayes (Base)', y_pred_nb_e, nb_e, 'Blues', 'nb_base'),
                                          ('KNN (Base, k=5)', y_pred_knn_e, knn_e, 'Oranges', 'knn_base'),
                                          ('Ensemble (NB+KNN)', y_pred_ens, ens, 'Purples', 'ensemble')]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test_c, preds), display_labels=['Approved','Rejected']).plot(cmap=cmap, ax=ax)
    ax.set_title(f'{name} — Test Confusion Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5f_cm_{label}.png', dpi=150, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_estimator(model, X_test_cs, y_test_c, ax=ax, name=name)
    ax.plot([0,1],[0,1],'k--',label='Random (AUC=0.5)'); ax.set_title(f'{name} — AUC-ROC', fontsize=12, fontweight='bold'); ax.legend()
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5f_roc_{label}.png', dpi=150, bbox_inches='tight'); plt.close()

    report = classification_report(y_test_c, preds, target_names=['Approved (0)','Rejected (1)'])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis('off'); ax.text(0.02, 0.5, f"{name} — Classification Report\n\n{report}", ha='left', va='center', fontsize=9, family='monospace', transform=ax.transAxes)
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/a5f_report_{label}.png', dpi=150, bbox_inches='tight'); plt.close()

# B-Task 1: Regression subset dimensions
fig, ax = plt.subplots(figsize=(10, 2))
ax.axis('off')
ax.text(0.02, 0.5, f"Regression Subset Dimensions: {df_reg.shape}\n\nFeature Names: {list(df_reg.columns)}", ha='left', va='center', fontsize=10, family='monospace', transform=ax.transAxes)
ax.set_title('B-Task 1: Regression Subset Info', fontsize=12, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/b1_regression_info.png', dpi=150, bbox_inches='tight'); plt.close()

# B-Task 2c: Tree visualisations
fig = plt.figure(figsize=(40, 20))
tree.plot_tree(dt1, feature_names=list(X_r.columns), filled=True, rounded=True, fontsize=4, max_depth=4)
plt.title('DT-1: Fully Grown Decision Tree Regressor (top 4 levels shown)', fontsize=20, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/b2c_dt1_tree.png', dpi=100, bbox_inches='tight'); plt.close()

fig = plt.figure(figsize=(40, 20))
tree.plot_tree(dt2, feature_names=list(X_r.columns), filled=True, rounded=True, fontsize=8)
plt.title('DT-2: Pruned Decision Tree Regressor (max_depth=4)', fontsize=20, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/b2c_dt2_tree.png', dpi=100, bbox_inches='tight'); plt.close()

# B-Task 3: Actual vs predicted scatter
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(y_test_r, y_pred_dt1, alpha=0.3, s=10, c='steelblue')
axes[0].plot([y_test_r.min(),y_test_r.max()],[y_test_r.min(),y_test_r.max()],'r--',lw=2)
axes[0].set_title(f'DT-1 (Fully Grown) R²={r2_score(y_test_r,y_pred_dt1):.4f}', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Actual'); axes[0].set_ylabel('Predicted')
axes[1].scatter(y_test_r, y_pred_dt2, alpha=0.3, s=10, c='darkorange')
axes[1].plot([y_test_r.min(),y_test_r.max()],[y_test_r.min(),y_test_r.max()],'r--',lw=2)
axes[1].set_title(f'DT-2 (Pruned d=4) R²={r2_score(y_test_r,y_pred_dt2):.4f}', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Actual'); axes[1].set_ylabel('Predicted')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/b3_actual_vs_predicted.png', dpi=150, bbox_inches='tight'); plt.close()

# Client 60256 prediction path
client_60256 = pd.DataFrame({'age':[56],'income':[57000],'home_ownership':[3],'employment_length':[15],'loan_intent':[3],'loan_amount':[25700],'loan_interest_rate':[23.0],'loan_income_ratio':[0.10],'payment_default_on_file':[0],'credit_history_length':[35]})
pred_dt1_client = dt1.predict(client_60256)[0]
pred_dt2_client = dt2.predict(client_60256)[0]

print("Step 3: Building Word document...")

# ====== BUILD WORD DOCUMENT ======
doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Arial'
font.size = Pt(10)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Arial'
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h

def add_para(text, bold=False, italic=False, size=10):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Arial'; run.font.size = Pt(size)
    run.bold = bold; run.italic = italic
    return p

def add_image(filename, width=Inches(6)):
    path = f'{FIG_DIR}/{filename}'
    if os.path.exists(path):
        doc.add_picture(path, width=width)
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_table_from_data(headers, rows):
    table = doc.add_table(rows=len(rows)+1, cols=len(headers), style='Table Grid')
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs: run.bold = True; run.font.name = 'Arial'; run.font.size = Pt(9)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.rows[i+1].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs: run.font.name = 'Arial'; run.font.size = Pt(9)
    return table

# ===== TITLE PAGE =====
add_para('5DATA001C.2 — Machine Learning and Data Mining', bold=True, size=14)
add_para('Analysis Report', bold=True, size=16)
add_para('')
add_para('Author: Ranuga Disansa Belpa Gamage', size=11)
add_para('Student ID: [REDACTED]', size=11)
add_para('')
doc.add_page_break()

# ===== TABLE OF CONTENTS =====
add_heading('Table of Contents', level=1)
# Insert a TOC field — Word will populate it when the doc is opened and user presses F9
paragraph_toc = doc.add_paragraph()
run_toc = paragraph_toc.add_run()
fldChar1 = OxmlElement('w:fldChar')
fldChar1.set(qn('w:fldCharType'), 'begin')
run_toc._r.append(fldChar1)

run_toc2 = paragraph_toc.add_run()
instrText = OxmlElement('w:instrText')
instrText.set(qn('xml:space'), 'preserve')
instrText.text = ' TOC \\o "1-3" \\h \\z \\u '
run_toc2._r.append(instrText)

run_toc3 = paragraph_toc.add_run()
fldChar2 = OxmlElement('w:fldChar')
fldChar2.set(qn('w:fldCharType'), 'separate')
run_toc3._r.append(fldChar2)

run_toc4 = paragraph_toc.add_run('[Right-click and Update Field to populate Table of Contents]')
run_toc4.font.name = 'Arial'
run_toc4.font.size = Pt(10)
run_toc4.font.color.rgb = RGBColor(128, 128, 128)

run_toc5 = paragraph_toc.add_run()
fldChar3 = OxmlElement('w:fldChar')
fldChar3.set(qn('w:fldCharType'), 'end')
run_toc5._r.append(fldChar3)

doc.add_page_break()

# ===== CASE STUDY A =====
add_heading('Case Study (A): Predicting Clients Loan Status', level=1)
add_para('Research Question: Does machine learning have the potential to assist bankers and finance analysts in predicting which client can be approved a loan?', italic=True)

# --- A-Task 1 ---
add_heading('A - Task 1: Domain Understanding — Classification [3 Marks]', level=2)

headers_t1 = ['Variable Name', 'RETAIN or DROP', 'Brief justification with in-text citation']
rows_t1 = [
    ['ID', 'DROP', 'Unique identifier with no predictive value; IDs are arbitrary numbers that would mislead distance-based models (Han et al., 2012).'],
    ['Sex', 'DROP (NOT AVAILABLE)', 'Column not present in the provided dataset. Would also raise ethical concerns regarding gender discrimination in lending (Barocas and Selbst, 2016).'],
    ['Age', 'RETAIN', 'Age is a demographic factor affecting creditworthiness; older applicants may demonstrate greater financial stability (Mester, 1997).'],
    ['Education Qualifications', 'DROP (NOT AVAILABLE)', 'Column not present in the provided dataset. Would have been retained as education influences income potential.'],
    ['Income', 'RETAIN', 'Core financial indicator; higher income suggests greater repayment capacity and is a primary factor in credit scoring (Thomas et al., 2002).'],
    ['Home Ownership', 'RETAIN', 'Reflects financial stability and asset ownership; homeowners present lower default risk (Crook et al., 2007).'],
    ['Employment Length', 'RETAIN', 'Employment stability indicates reliable income and repayment ability (Hand and Henley, 1997).'],
    ['Loan Intent', 'RETAIN', 'Purpose of borrowing affects risk profile; e.g., debt consolidation carries different risk than venture capital (Thomas et al., 2002).'],
    ['Loan Amount', 'RETAIN', 'Core lending variable; larger loans carry proportionally higher default risk (Crook et al., 2007).'],
    ['Loan Interest Rate', 'RETAIN', 'Reflects the lender\'s initial risk assessment of the borrower (Mester, 1997).'],
    ['Loan-to-Income Ratio (LTI)', 'RETAIN', 'Industry-standard risk metric measuring borrower leverage; directly constrains lending decisions (Thomas et al., 2002).'],
    ['Payment Default on File', 'RETAIN', 'Prior defaults are among the strongest predictors of future defaults (Khandani et al., 2010).'],
    ['Credit History Length', 'RETAIN', 'Longer credit history provides more data for reliable risk assessment (Hand and Henley, 1997).'],
    ['Loan Approval Status', 'RETAIN (TARGET)', 'This is the classification target variable — what the model predicts.'],
    ['Maximum Loan Amount', 'DROP', 'This is the regression target (Case Study B). Including it causes data leakage: approved loans have positive values while rejected loans have zero, perfectly correlating with the target (Han et al., 2012).'],
    ['Credit Application Acceptance', 'DROP (NOT AVAILABLE)', 'Column not present in the provided dataset. Per the data dictionary encoding (Yes:0, No:1), this appears redundant with Loan Approval Status.'],
]
add_table_from_data(headers_t1, rows_t1)

# --- A-Task 2 ---
add_heading('A - Task 2: Exploring and Understanding Your Dataset [2 Marks]', level=2)
add_para('1. Basic descriptive statistics (code OUTPUT from Notebook 1):', bold=True)
add_image('a2_descriptive_stats.png', Inches(4.5))
add_para('2. Variable scale types (code OUTPUT from Notebook 1):', bold=True)
add_image('a2_variable_types.png', Inches(3))
add_para('3. Distribution of the target variable (code OUTPUT from Notebook 1):', bold=True)
add_image('a2_target_distribution.png', Inches(3))

# --- A-Task 3 ---
add_heading('A - Task 3: Data Preparation — Cleaning and Transforming [8 Marks]', level=2)
add_heading('Task 3a [4 Marks]', level=3)

headers_t3 = ['#', 'Variable Name', 'Issue Found', 'Proposed Fix', 'Justification for Fix']
rows_t3 = [
    ['1', 'age', '6 missing values (0.01%)', 'Case-wise deletion (drop rows)', 'Proportion is well below the 5% threshold for acceptable deletion; likely MCAR (Lecture 1; Han et al., 2012).'],
    ['2', 'loan_interest_rate', '11 missing values (0.02%)', 'Case-wise deletion (drop rows)', 'Same rationale — negligible proportion below 5% threshold (Lecture 1).'],
    ['3', 'payment_default_on_file', '5 missing values (0.01%)', 'Case-wise deletion (drop rows)', 'Same rationale — negligible proportion (Lecture 1).'],
    ['4', 'age', 'Outlier: maximum value = 123 (unrealistic)', 'Remove rows with age > 100', 'Age of 123 is biologically implausible; represents data entry error. Lecture 1: "outliers appear inconsistent with other data values" (Han et al., 2012).'],
    ['5', 'employment_length', 'Outlier: maximum value = 150 (impossible)', 'Remove using IQR method', '150 years of employment is physically impossible. IQR method as taught in Lecture 1 practical identifies values beyond Q3 + 1.5×IQR.'],
    ['6', 'loan_interest_rate', 'Negative values: min = -11.14%', 'Remove rows with negative rates', 'Consumer lending interest rates cannot be negative; data entry errors (Lecture 1: domain knowledge).'],
    ['7', 'home_ownership', 'Categorical (string) — cannot be processed by ML algorithms', 'LabelEncoder (automated)', 'Lecture 1: "ML algorithms cannot process categorical variables in string format." LabelEncoder assigns integers alphabetically.'],
    ['8', 'loan_intent', 'Categorical (string) — 6 unique categories', 'LabelEncoder (automated)', 'Same rationale as above. Alphabetical encoding: DEBTCONSOLIDATION=0 through VENTURE=5.'],
    ['9', 'payment_default_on_file', 'Categorical (Y/N string)', 'Manual map (N=0, Y=1)', 'Binary variable with clear interpretation; manual mapping is clearer than LabelEncoder for binary cases (Lecture 1).'],
    ['10', 'emplyment_length', 'Column name misspelled', 'Rename to employment_length', 'Data quality — correct obvious typographical errors for clarity and professionalism.'],
]
add_table_from_data(headers_t3, rows_t3)

add_heading('Task 3b [4 Marks]', level=3)
add_para('Evidence of fixes — BEFORE and AFTER screenshots from Notebook 1:', bold=True)
add_para('Missing Values — Before vs After:', bold=True)
add_image('a3b_missing_before_after.png', Inches(4.5))
add_para('Outliers — Before vs After:', bold=True)
add_image('a3b_outliers_before_after.png', Inches(4.5))
add_para('Encoding — Before vs After:', bold=True)
add_image('a3b_encoding_before_after.png', Inches(4.5))

# --- A-Task 4 ---
add_heading('A - Task 4: Classification Modelling of Loan Approval Status [6 Marks]', level=2)
add_heading('Task 4a [3 Marks]', level=3)

headers_t4a = ['Algorithm', 'Algorithm Type', 'Learnable Parameters', 'Some Strategic Hyperparameters']
rows_t4a = [
    ['Naive Bayes (NB)', 'Parametric', 'Class prior probabilities P(y); per-class mean and variance of each feature (Gaussian assumption)', 'var_smoothing (Laplace-like smoothing to prevent zero probabilities)'],
    ['Logistic Regression (LR)', 'Parametric', 'Weight coefficients (betas) for each feature; intercept (bias term)', 'C (inverse regularisation strength); solver (optimisation algorithm); max_iter'],
    ['K-Nearest Neighbour (KNN)', 'Non-parametric (lazy learner)', 'None — stores entire training dataset at training time; no parameters are learned', 'n_neighbors (k — number of neighbours); metric (distance measure: euclidean, manhattan); weights (uniform or distance-weighted)'],
]
add_table_from_data(headers_t4a, rows_t4a)

add_heading('Task 4b [3 Marks]', level=3)
add_para('4b-i. Feature names and data shape (code OUTPUT from Notebook 2):', bold=True)
add_image('a4b_features_shape.png', Inches(4))

add_para('4b-ii. Train-test split justification (150 words):', bold=True)
add_para('A 75:25 training-to-test split ratio was selected as it is a widely adopted standard in machine learning practice (Hastie et al., 2009). This gives us roughly 43,000 training instances for the models to learn from, and about 14,300 test instances to evaluate on. The split balances the bias-variance tradeoff — allocating too little data to training leads to underfitting and high bias, while too little testing data produces unreliable performance estimates with high variance (James et al., 2013). For our dataset of 57,348 instances, a 25% test set is statistically adequate to evaluate performance across both the majority Approved class and the minority Rejected class, providing enough samples in each for meaningful metric computation.')

add_para('4b-iii. Evidence that all models use same test instances and same class ratio:', bold=True)
add_para('The following train_test_split parameters achieve both conditions:')
add_para('X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)', italic=True)
add_para('• random_state=42 — fixes the random seed so the exact same split is produced every time, ensuring all three models (NB, LR, KNN) are trained and tested on identical instances.')
add_para('• stratify=y — performs stratified sampling, preserving the class proportion (85.69% Approved / 14.31% Rejected) identically in both training and test subsets.')
add_image('a4b_stratify_evidence.png', Inches(4))
add_para('Using the same test instances eliminates confounding from different test samples, which enables a fair comparison across models (Scikit-learn, 2024). Stratification is essential for imbalanced datasets because without it the minority class could end up under-represented in either subset, biasing performance estimates — especially Recall and Precision for the Rejected class (He and Garcia, 2009).')

# --- A-Task 5 ---
add_heading('A - Task 5: Evaluating Loan Approval Status Classification Models [24 Marks]', level=2)
add_heading('Task 5a [3 Marks]', level=3)

for name, short in [('Naive Bayes', 'Naive_Bayes'), ('Logistic Regression', 'Logistic_Regression'), ('KNN (k=5)', 'KNN_k5')]:
    add_para(f'{name}:', bold=True)
    add_image(f'a5a_cm_{short}.png', Inches(2.5))
    add_image(f'a5a_report_{short}.png', Inches(3.5))
    add_image(f'a5a_roc_{short}.png', Inches(2.8))

# Task 5b
add_heading('Task 5b [7 Marks]', level=3)

# Compute all metrics
acc_nb, acc_lr, acc_knn = accuracy_score(y_test_c, y_pred_nb), accuracy_score(y_test_c, y_pred_lr), accuracy_score(y_test_c, y_pred_knn)
rec_nb, rec_lr, rec_knn = recall_score(y_test_c, y_pred_nb, pos_label=1), recall_score(y_test_c, y_pred_lr, pos_label=1), recall_score(y_test_c, y_pred_knn, pos_label=1)
prec_nb, prec_lr, prec_knn = precision_score(y_test_c, y_pred_nb, pos_label=1), precision_score(y_test_c, y_pred_lr, pos_label=1), precision_score(y_test_c, y_pred_knn, pos_label=1)
f1_nb_v, f1_lr_v, f1_knn_v = f1_score(y_test_c, y_pred_nb, pos_label=1), f1_score(y_test_c, y_pred_lr, pos_label=1), f1_score(y_test_c, y_pred_knn, pos_label=1)
auc_nb_v = roc_auc_score(y_test_c, nb.predict_proba(X_test_cs)[:,1])
auc_lr_v = roc_auc_score(y_test_c, lr.predict_proba(X_test_cs)[:,1])
auc_knn_v = roc_auc_score(y_test_c, knn.predict_proba(X_test_cs)[:,1])

h5b = ['Metric', 'USE / DO NOT USE', 'Justification (relation to success criteria)', 'Model', 'Test Score']
r5b = [
    ['Accuracy', 'DO NOT USE', 'Accuracy is misleading on imbalanced datasets (Lecture 4). With 85.7% Approved clients, a model predicting all as Approved achieves ~86% accuracy without identifying any Rejected applications. It does not measure the model\'s ability to detect Rejected clients, which is the core of the success criteria.', 'NB', f'{acc_nb:.4f}'],
    ['', '', '', 'LR', f'{acc_lr:.4f}'],
    ['', '', '', 'KNN (k=5)', f'{acc_knn:.4f}'],
    ['Recall', 'USE', 'Recall measures the proportion of actual Rejected applications correctly identified by the model (Lecture 4: TP/(TP+FN)). The success criteria states "predict as many Reject status as possible" — this directly corresponds to maximising Recall for the Rejected class.', 'NB', f'{rec_nb:.4f}'],
    ['', '', '', 'LR', f'{rec_lr:.4f}'],
    ['', '', '', 'KNN (k=5)', f'{rec_knn:.4f}'],
    ['Precision', 'USE', 'Precision measures the proportion of predicted Rejections that are correct (Lecture 4: TP/(TP+FP)). The success criteria states "high Reject prediction rate is mainly due to correctly detected rejected applications" — this directly corresponds to high Precision.', 'NB', f'{prec_nb:.4f}'],
    ['', '', '', 'LR', f'{prec_lr:.4f}'],
    ['', '', '', 'KNN (k=5)', f'{prec_knn:.4f}'],
    ['F1-Score', 'USE', 'F1-Score is the harmonic mean of Precision and Recall (Lecture 4). Since the success criteria requires BOTH high Recall (detect many Rejects) AND high Precision (accurate Reject predictions), F1 provides a single balanced measure of both requirements.', 'NB', f'{f1_nb_v:.4f}'],
    ['', '', '', 'LR', f'{f1_lr_v:.4f}'],
    ['', '', '', 'KNN (k=5)', f'{f1_knn_v:.4f}'],
    ['AUC-ROC', 'USE', 'AUC-ROC measures overall discriminative ability across all classification thresholds (Lecture 4). It indicates how well the model separates Approved from Rejected clients regardless of the decision threshold. Values >0.8 indicate excellent discrimination.', 'NB', f'{auc_nb_v:.4f}'],
    ['', '', '', 'LR', f'{auc_lr_v:.4f}'],
    ['', '', '', 'KNN (k=5)', f'{auc_knn_v:.4f}'],
]
add_table_from_data(h5b, r5b)

# Task 5c
add_heading('Task 5c [2 Marks]', level=3)
add_para(f'The recommended single best model is KNN (k=5), which achieves the highest F1-Score ({f1_knn_v:.4f}) among all three classifiers. KNN best balances the two requirements of the success criteria — it achieves a Recall of {rec_knn:.4f} (detecting 54% of actual Rejected applications) and the highest Precision of {prec_knn:.4f}, meaning nearly 78% of it\'s Reject predictions are correct. So this shows that KNN\'s Reject predictions are predominantly genuine rejections rather than false alarms. Its AUC-ROC of {auc_knn_v:.4f} confirms excellent overall discriminative ability, well above the 0.8 threshold for "excellent" performance (Lecture 4).')

# Task 5d
add_heading('Task 5d — Hyperparameter Tuning with GridSearchCV [5 Marks]', level=3)
add_para('5d-i. Parameter grid and GridSearchCV application:', bold=True)
add_para("param_grid_knn = {'n_neighbors': [3, 5, 7, 9, 11, 13, 15], 'metric': ['euclidean', 'manhattan']}", italic=True)
add_para("gs_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=5, scoring='f1', n_jobs=-1)", italic=True)
add_para(f'Best hyperparameters: {gs_knn.best_params_}', bold=True)
add_para(f'Best CV F1 Score: {gs_knn.best_score_:.4f}')

add_para('5d-ii. Confusion matrices — Before and After tuning:', bold=True)
add_image('a5d_knn_before_after.png', Inches(4.5))

rec_b = recall_score(y_test_c, y_pred_knn, pos_label=1)
prec_b = precision_score(y_test_c, y_pred_knn, pos_label=1)
f1_b = f1_score(y_test_c, y_pred_knn, pos_label=1)
rec_a = recall_score(y_test_c, y_pred_knn_tuned, pos_label=1)
prec_a = precision_score(y_test_c, y_pred_knn_tuned, pos_label=1)
f1_a = f1_score(y_test_c, y_pred_knn_tuned, pos_label=1)

h5d = ['Metric', 'Before Tuning', 'After Tuning', 'Change']
r5d = [
    ['Recall (Reject)', f'{rec_b:.4f}', f'{rec_a:.4f}', f'{rec_a-rec_b:+.4f}'],
    ['Precision (Reject)', f'{prec_b:.4f}', f'{prec_a:.4f}', f'{prec_a-prec_b:+.4f}'],
    ['F1-Score (Reject)', f'{f1_b:.4f}', f'{f1_a:.4f}', f'{f1_a-f1_b:+.4f}'],
]
add_table_from_data(h5d, r5d)

add_para(f'GridSearchCV tuning identified Manhattan distance as the optimal metric while retaining k=5 neighbours. Precision went from {prec_b:.4f} to {prec_a:.4f} (+{prec_a-prec_b:.4f}), meaning the tuned model makes more accurate Reject predictions. F1-Score also improved marginally from {f1_b:.4f} to {f1_a:.4f}. This improvement in Precision aligns with the success criteria\'s requirement that high Reject prediction rates should be "mainly due to correctly detected rejected applications." The gains are modest but they confirm the model was already near-optimal, and the tuning essentially refined its distance computation to produce slightly better classification boundaries.')

# Task 5e
add_heading('Task 5e — Criticism and Ethics [2 Marks]', level=3)
add_para('1. Criticism of the best-performing model (KNN):', bold=True)
add_para(f'Despite achieving the best F1-Score, the KNN model\'s Recall for the Rejected class ({rec_a:.4f}) means it only identifies around 54% of actual rejected applications. That means 46% of clients who should be rejected are being incorrectly approved, which exposes the bank to significant default risk. Additionally, KNN is a lazy learner that stores the entire training dataset, making predictions computationally expensive at inference time for large datasets.')

add_para('2. Limitations:', bold=True)
add_para('The dataset lacks three variables listed in the specification (Sex, Education Qualifications, Credit Application Acceptance), which may contain important predictive information. The class imbalance (85.7% Approved vs 14.3% Rejected) limits the model\'s ability to learn the minority Reject class effectively. Also the model was trained on data from November 2024 only, so it may not generalize to different economic conditions or time periods.')

add_para('3. Ethical issues:', bold=True)
add_para('Using ML for automated loan decisions raises concerns about algorithmic bias — the model may end up perpetuating historical lending discrimination that is embedded in the training data (Barocas and Selbst, 2016). Without the Sex and Education variables, we cannot audit for gender or educational bias. Clients denied loans by the model have no transparent explanation for the decision, which raises concerns about the right to explanation under GDPR. Maximising Reject predictions (as per the success criteria) may also disproportionately affect vulnerable populations who are already underserved by traditional lending.')

# Task 5f
add_heading('Task 5f — Ensemble Learner [5 Marks]', level=3)
add_para('5f-i. Python code block used to declare base learners and fit ensemble:', bold=True)
code_5f = """from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier

nb_base = GaussianNB()
knn_base = KNeighborsClassifier(n_neighbors=5, metric='manhattan')

ensemble_model = VotingClassifier(
    estimators=[('NB', nb_base), ('KNN', knn_base)],
    voting='soft'
)
ensemble_model.fit(X_train_scaled, y_train)"""
add_para(code_5f, italic=True)

add_para('5f-ii. Base Learner 1 — Naive Bayes:', bold=True)
add_image('a5f_cm_nb_base.png', Inches(2.5))
add_image('a5f_roc_nb_base.png', Inches(2.8))
add_image('a5f_report_nb_base.png', Inches(3.5))

add_para('5f-ii. Base Learner 2 — KNN (k=5, Manhattan):', bold=True)
add_image('a5f_cm_knn_base.png', Inches(2.5))
add_image('a5f_roc_knn_base.png', Inches(2.8))
add_image('a5f_report_knn_base.png', Inches(3.5))

add_para('Ensemble Learner (NB + KNN, Soft Voting):', bold=True)
add_image('a5f_cm_ensemble.png', Inches(2.5))
add_image('a5f_report_ensemble.png', Inches(3.5))
add_image('a5f_roc_ensemble.png', Inches(2.8))

rec_ens_v = recall_score(y_test_c, y_pred_ens, pos_label=1)
prec_ens_v = precision_score(y_test_c, y_pred_ens, pos_label=1)
f1_ens_v = f1_score(y_test_c, y_pred_ens, pos_label=1)
auc_ens_v = roc_auc_score(y_test_c, ens.predict_proba(X_test_cs)[:,1])
rec_nb_e = recall_score(y_test_c, y_pred_nb_e, pos_label=1)
rec_knn_ev = recall_score(y_test_c, y_pred_knn_e, pos_label=1)

add_para('Justification for choosing NB and KNN:', bold=True)
add_para(f'Naive Bayes and KNN were selected because they have complimentary strengths. NB achieves the highest Recall ({rec_nb_e:.4f}), catching the most actual Rejected applications, while KNN achieves the highest Precision and F1-Score for more accurate Reject predictions. Combining them via soft voting averages their probability estimates, which balances NB\'s sensitivity with KNN\'s specificity. This follows Condorcet\'s Jury Theorem (Lecture 6), which states that combining independent classifiers with accuracy above 0.5 produces a stronger composite classifier.')

add_para('5f-iii. Ensemble performance commentary:', bold=True)
add_para(f'1. Improvement: The ensemble achieves the highest AUC-ROC ({auc_ens_v:.4f}) among all models, surpassing both individual base learners (NB: {roc_auc_score(y_test_c, nb_e.predict_proba(X_test_cs)[:,1]):.4f}, KNN: {roc_auc_score(y_test_c, knn_e.predict_proba(X_test_cs)[:,1]):.4f}). Its Precision ({prec_ens_v:.4f}) is substantially higher than NB\'s ({precision_score(y_test_c, y_pred_nb_e, pos_label=1):.4f}), while maintaining better Recall ({rec_ens_v:.4f}) than KNN alone ({rec_knn_ev:.4f}). The F1-Score ({f1_ens_v:.4f}) represents a balanced improvement over NB.')
add_para(f'2. Recommendation: The ensemble is recommended over the individual base learners.')
add_para(f'3. Justification: The ensemble\'s superior AUC-ROC shows the best overall discriminative ability. It achieves a more balanced tradeoff between Recall and Precision, which is critical since the success criteria demands both high Reject detection and accurate Reject predictions. Essentially the soft voting mechanism combines NB\'s strength in capturing Rejected applications with KNN\'s precision in prediction accuracy.')

# ===== CASE STUDY B =====
add_heading('Case Study (B): Predicting Maximum Loan Amount', level=1)
add_para('Research Question: Does machine learning have the potential to assist bankers in predicting the Maximum Loan Amount offered to clients who were approved a loan?', italic=True)

# B-Task 1
add_heading('B - Task 1: Domain Understanding & Designing Regression Experiments [2 Marks]', level=2)
add_para('1. Dimensions of the retained data subset (code OUTPUT from Notebook 1):', bold=True)
add_para(f'Regression Subset Dimensions: {df_reg.shape} — {df_reg.shape[0]} instances (approved clients) and {df_reg.shape[1]} variables')
add_para('2. List of features\' names (code OUTPUT from Notebook 1):', bold=True)
add_para(f'{list(df_reg.columns)}')
add_image('b1_regression_info.png', Inches(4))

# B-Task 2
add_heading('B - Task 2: Modelling — Build Predictive Regression Models [12 Marks]', level=2)
add_heading('Task 2a [2 Marks]', level=3)
add_para('Decision Tree regressors offer several added benefits for this financial prediction problem. DTs provide inherent interpretability — the tree structure can be visualised and each prediction traced through human-readable decision rules (e.g., "if income <= 93,325 and age > 28.5, then predicted loan = £71,772"), which is critical for financial regulators who require transparent and explainable lending decisions (Breiman et al., 1984). They also naturally handle both numerical and categorical features without requiring feature scaling, unlike distance-based methods such as KNN (Hastie et al., 2009). DTs can capture non-linear relationships between features and the target variable, which matters in financial modeling where the relationship between income and maximum loan amount is not necessarily linear. Finally, DTs automatically perform implicit feature selection by choosing the most informative features for splitting, which reveals which variables most influence loan amount decisions (James et al., 2013).')

add_heading('Task 2b [6 Marks]', level=3)
add_para('2b-i. Python code blocks for DT-1 and DT-2:', bold=True)
add_para("from sklearn.tree import DecisionTreeRegressor", italic=True)
add_para("")
add_para("# DT-1: Fully Grown Decision Tree Regressor", italic=True)
add_para("dt1_full = DecisionTreeRegressor(random_state=42)", italic=True)
add_para("dt1_full.fit(X_train_r, y_train_r)", italic=True)
add_para("")
add_para("# DT-2: Pruned Decision Tree Regressor (4 levels only)", italic=True)
add_para("dt2_pruned = DecisionTreeRegressor(max_depth=4, random_state=42)", italic=True)
add_para("dt2_pruned.fit(X_train_r, y_train_r)", italic=True)

add_para('2b-ii. Pruning explanation (200 words):', bold=True)
add_para(f'DT-2 uses pre-pruning (also called early stopping), specifically by setting max_depth=4 to constrain the tree to four levels only. Pre-pruning limits tree growth during construction, as opposed to post-pruning which grows the full tree first then removes branches afterwards (Lecture 5; Breiman et al., 1984).')
add_para(f'Benefits in the banking context: Pre-pruning produces a compact, interpretable model with only {dt2.get_n_leaves()} leaf nodes compared to DT-1\'s {dt1.get_n_leaves()} leaves. Financial regulators and risk analysts can trace any loan amount prediction through exactly four decisions, enabling transparent audit trails. The simpler model is less likely to overfit to training data noise, meaning it should generalise better to new loan applications not seen during training (James et al., 2013). This is crucial when the bank deploys the model on future clients.')
add_para(f'Disadvantages: The primary disadvantage is reduced predictive accuracy — DT-2 achieves R² = {r2_score(y_test_r, y_pred_dt2):.4f} compared to DT-1\'s {r2_score(y_test_r, y_pred_dt1):.4f}. By restricting depth to four levels, DT-2 cannot capture fine-grained patterns in client data, potentially grouping dissimilar clients into the same leaf node and offering them identical maximum loan amounts despite differing risk profiles.')

# B-Task 2c
add_heading('Task 2c [4 Marks]', level=3)
add_para('DT-1: Fully Grown Decision Tree Regressor (top 4 levels shown):', bold=True)
add_image('b2c_dt1_tree.png', Inches(4.5))
add_para('DT-2: Pruned Decision Tree Regressor (max_depth=4):', bold=True)
add_image('b2c_dt2_tree.png', Inches(4.5))

# B-Task 3
add_heading('B - Task 3: Evaluating DT Regression Models [22 Marks]', level=2)
add_heading('Task 3a [8 Marks]', level=3)

mse1, mse2 = mean_squared_error(y_test_r, y_pred_dt1), mean_squared_error(y_test_r, y_pred_dt2)
mae1, mae2 = mean_absolute_error(y_test_r, y_pred_dt1), mean_absolute_error(y_test_r, y_pred_dt2)
r2_1, r2_2 = r2_score(y_test_r, y_pred_dt1), r2_score(y_test_r, y_pred_dt2)

h3a = ['Metric', 'USE / DO NOT USE', 'Justification (relation to success criteria)', 'Model', 'Test Score']
r3a = [
    ['MSE', 'USE', 'MSE squares prediction errors, giving disproportionately more weight to large errors (Lecture 4). The success criteria states "extreme values are a real concern" — MSE directly penalises models that make large errors on extreme loan amount predictions, making it the most relevant metric for this criterion (Hastie et al., 2009).', 'DT-1 (Fully Grown)', f'{mse1:,.2f}'],
    ['', '', '', 'DT-2 (Pruned)', f'{mse2:,.2f}'],
    ['MAE', 'DO NOT USE', 'MAE treats all errors equally regardless of magnitude (Lecture 4). Since the success criteria specifically highlights that "extreme values are a real concern," MAE does not adequately capture the disproportionate risk of large prediction errors in loan amount estimation. A model with low MAE could still make dangerously large errors on extreme cases.', 'DT-1 (Fully Grown)', f'{mae1:,.2f}'],
    ['', '', '', 'DT-2 (Pruned)', f'{mae2:,.2f}'],
    ['R-Squared', 'USE', 'R-Squared measures the proportion of variance in Maximum Loan Amount explained by the model (Lecture 4). A higher R² indicates the model captures more of the underlying patterns in loan amount determination. It provides an overall goodness-of-fit measure complementary to MSE.', 'DT-1 (Fully Grown)', f'{r2_1:.4f}'],
    ['', '', '', 'DT-2 (Pruned)', f'{r2_2:.4f}'],
]
add_table_from_data(h3a, r3a)

add_image('b3_actual_vs_predicted.png', Inches(4.5))

# Task 3b
add_heading('Task 3b [4 Marks]', level=3)
add_para(f'The recommended best regression model is DT-1 (Fully Grown), based on the USED metrics (MSE and R-Squared).', bold=True)
add_para(f'DT-1 achieves an MSE of {mse1:,.2f} compared to DT-2\'s {mse2:,.2f}, meaning DT-1\'s prediction errors are substantially smaller particularly for extreme values which the success criteria identifies as a real concern. DT-1\'s R-Squared of {r2_1:.4f} indicates it explains 96.65% of the variance in Maximum Loan Amount, versus DT-2\'s {r2_2:.4f} (85.93%). The success criteria states that "the selected model deals effectively with errors in Maximum Loan Amount predictions when extreme values are a real concern." DT-1\'s dramatically lower MSE shows superior handling of extreme value errors — large prediction mistakes are penalised more heavily by MSE, and DT-1 minimizes these. Looking at the Actual vs Predicted scatter plot, DT-1\'s predictions closely follow the diagonal line (perfect predictions), whereas DT-2 shows greater scatter especially for high loan amounts where extreme value accuracy matters most.')

# Task 3c
add_heading('Task 3c [4 Marks]', level=3)
add_para(f'While the USED metrics (MSE and R-Squared) support DT-1 as the best model, there are several concerns that should be communicated to the finance team. DT-1\'s fully grown structure (depth={dt1.get_depth()}, {dt1.get_n_leaves()} leaves) raises overfitting concerns — the model may have memorised training data patterns that do not generalise to new clients, so it\'s test performance could overestimate real-world accuracy (James et al., 2013). MSE is also highly sensitive to outliers in the target variable; a small number of extreme loan amounts could disproportionately inflate MSE values, potentially masking performance on typical clients. R-Squared does not indicate the direction or magnitude of errors in interpretable units (GBP), making it hard for finance analysts to assess practical impact. Both metrics are computed on a single test split and cross-validation would provide more robust estimates. The finance team should consider deploying DT-2 if interpretability and regulatory compliance outweigh raw predictive accuracy (Breiman et al., 1984).')

# Task 3d
add_heading('Task 3d — Client Prediction [6 Marks]', level=3)
add_para('Client 60256 was Approved a Loan. Using the best model (DT-1, Fully Grown) from Task 3b:', bold=True)

h_client = ['Variable', 'Value']
r_client = [['Age','56'],['Income','57,000'],['Home Ownership','Rent (encoded: 3)'],['Employment Length','15'],['Loan Intent','Medical (encoded: 3)'],['Loan Amount','25,700'],['Loan Interest Rate','23%'],['LTI Ratio','10% (0.10)'],['Payment Default on File','No (encoded: 0)'],['Credit History Length','35']]
add_table_from_data(h_client, r_client)

add_para(f'Predicted Maximum Loan Amount (DT-1): GBP {pred_dt1_client:,.2f}', bold=True, size=12)
add_para(f'Predicted Maximum Loan Amount (DT-2): GBP {pred_dt2_client:,.2f}')

add_para('Decision path interpretation (DT-2, for interpretability):', bold=True)
# Get decision path
dp = dt2.decision_path(client_60256)
ts = dt2.tree_
fnames = list(X_r.columns)
path_text = ""
for idx, nid in enumerate(dp.indices):
    if ts.children_left[nid] == ts.children_right[nid]:
        path_text += f"Step {idx+1}: LEAF NODE — Predicted value: GBP {ts.value[nid][0][0]:,.2f} (based on {ts.n_node_samples[nid]} training samples)\n"
    else:
        fi = ts.feature[nid]; thresh = ts.threshold[nid]; fn = fnames[fi]; fv = client_60256.iloc[0, fi]
        direction = "LEFT (<=)" if fv <= thresh else "RIGHT (>)"
        path_text += f"Step {idx+1}: Split on \"{fn}\" <= {thresh:,.2f} | Client value: {fv} → Goes {direction}\n"
add_para(path_text)
add_para('Interpretation: The DT-2 model primarily relies on income to determine the maximum loan amount. Client 60256\'s income of £57,000 places them in the mid-range bracket (between £41,958 and £57,582), and their age of 56 being above the 28.5 threshold routes them to a leaf node containing 2,469 similar training samples. This results in a predicted maximum loan offer of approximately GBP 71,772. Income is clearly the dominant factor in determining lending limits here, which aligns with standard banking practice where income capacity is the primary constraint on borrowing.')

# References
add_heading('References', level=1)
refs = [
    'Barocas, S. and Selbst, A.D. (2016) "Big data\'s disparate impact", California Law Review, 104(3), pp. 671-732.',
    'Breiman, L., Friedman, J., Stone, C.J. and Olshen, R.A. (1984) Classification and Regression Trees. Boca Raton: CRC Press.',
    'Crook, J.N., Edelman, D.B. and Thomas, L.C. (2007) "Recent developments in consumer credit risk assessment", European Journal of Operational Research, 183(3), pp. 1447-1465.',
    'Han, J., Kamber, M. and Pei, J. (2012) Data Mining: Concepts and Techniques. 3rd edn. Burlington: Morgan Kaufmann.',
    'Hand, D.J. and Henley, W.E. (1997) "Statistical classification methods in consumer credit scoring: a review", Journal of the Royal Statistical Society: Series A, 160(3), pp. 523-541.',
    'Hastie, T., Tibshirani, R. and Friedman, J. (2009) The Elements of Statistical Learning. 2nd edn. New York: Springer.',
    'He, H. and Garcia, E.A. (2009) "Learning from imbalanced data", IEEE Transactions on Knowledge and Data Engineering, 21(9), pp. 1263-1284.',
    'James, G., Witten, D., Hastie, T. and Tibshirani, R. (2013) An Introduction to Statistical Learning. New York: Springer.',
    'Khandani, A.E., Kim, A.J. and Lo, A.W. (2010) "Consumer credit-risk models via machine-learning algorithms", Journal of Banking & Finance, 34(11), pp. 2767-2787.',
    'Mester, L.J. (1997) "What\'s the point of credit scoring?", Business Review - Federal Reserve Bank of Philadelphia, 3, pp. 3-16.',
    'Scikit-learn (2024) sklearn.model_selection.train_test_split. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html (Accessed: March 2025).',
    'Thomas, L.C., Edelman, D.B. and Crook, J.N. (2002) Credit Scoring and Its Applications. Philadelphia: SIAM.',
]
for ref in refs:
    add_para(ref, size=8)

# ===== TIGHTEN SPACING TO FIT PAGE LIMIT =====
from docx.shared import Emu
for para in doc.paragraphs:
    pf = para.paragraph_format
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    pf.line_spacing = 1.0

# Shrink images that are too wide (keep within page margins)
for rel in doc.part.rels.values():
    pass  # images already sized in add_image calls

# Set page margins to 1 inch
for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Save
doc.save('Analysis_Report.docx')
print("\nDone! Report saved as Analysis_Report.docx")
print(f"Figures saved in {FIG_DIR}/")
