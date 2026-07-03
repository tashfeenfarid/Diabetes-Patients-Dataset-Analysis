"""
Diabetes Dataset - Data Visualization Analysis
================================================
Full analysis script: loads data, engineers features, and generates
individual chart images for each question across 4 parts.

Author: Tony
Dataset: diabetes_dataset.csv (100,000 patient records)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 110

# -----------------------------------------------------------------
# SETUP
# -----------------------------------------------------------------
RAW_PATH = '/mnt/user-data/uploads/diabetes_dataset.csv'
SCREENSHOTS_DIR = '/home/claude/submission/screenshots'
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

def savefig(name):
    """Helper to save the current figure to the screenshots folder."""
    path = os.path.join(SCREENSHOTS_DIR, name)
    plt.savefig(path, bbox_inches='tight', dpi=130)
    plt.show()
    plt.close()
    print(f"Saved: {name}")

# -----------------------------------------------------------------
# LOAD & PREPARE DATA
# -----------------------------------------------------------------
df = pd.read_csv(RAW_PATH)

# Create age groups
bins = [0, 18, 30, 45, 60, 100]
labels = ['0-18', '19-30', '31-45', '46-60', '61-80']
df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=True, include_lowest=True)
df['age_group'] = pd.Categorical(df['age_group'], categories=labels, ordered=True)

# Consolidate one-hot race columns into a single 'race' column
race_cols = [c for c in df.columns if c.startswith('race:')]
def get_race(row):
    for c in race_cols:
        if row[c] == 1:
            return c.replace('race:', '')
    return 'Unknown'
df['race'] = df.apply(get_race, axis=1)

# Label for diabetes status
df['diabetes_label'] = df['diabetes'].map({0: 'Non-Diabetic', 1: 'Diabetic'})

print(f"Dataset shape: {df.shape}")
print(f"Diabetes distribution:\n{df['diabetes'].value_counts()}")
print(f"Diabetes rate: {df['diabetes'].mean()*100:.2f}%")

df.to_csv('/home/claude/diabetes_analysis/processed.csv', index=False)


# ===================================================================
# PART 1: PATIENT DEMOGRAPHICS
# ===================================================================

# --- Q1 & Q2 & Q3: Diabetes by age group (count) ---
age_diab_count = df.groupby('age_group')['diabetes'].sum()
plt.figure(figsize=(8, 5))
bars = plt.bar(age_diab_count.index.astype(str), age_diab_count.values, color='#3b82f6')
plt.title('Q1-2: Diabetic Patient Count by Age Group', fontweight='bold')
plt.xlabel('Age Group'); plt.ylabel('Number of Diabetic Patients')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+20, int(b.get_height()), ha='center', fontsize=9)
savefig('01_diabetes_count_by_age_group.png')

# --- Q3: Diabetes RATE by age group ---
age_diab_rate = df.groupby('age_group')['diabetes'].mean() * 100
plt.figure(figsize=(8, 5))
bars = plt.bar(age_diab_rate.index.astype(str), age_diab_rate.values, color='#f97316')
plt.title('Q3: Diabetes Prevalence Rate (%) by Age Group', fontweight='bold')
plt.xlabel('Age Group'); plt.ylabel('Diabetes Rate (%)')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f'{b.get_height():.1f}%', ha='center', fontsize=9)
savefig('02_diabetes_rate_by_age_group.png')

# --- Q4: Gender ---
gender_diab = df.groupby('gender')['diabetes'].agg(['sum', 'mean'])
gender_diab['mean'] = gender_diab['mean'] * 100
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(gender_diab))
ax2 = ax.twinx()
bars1 = ax.bar(x-0.2, gender_diab['sum'], width=0.4, color='#3b82f6', label='Count')
bars2 = ax2.bar(x+0.2, gender_diab['mean'], width=0.4, color='#f97316', label='Rate (%)')
ax.set_xticks(x); ax.set_xticklabels(gender_diab.index)
ax.set_title('Q4: Diabetic Patients by Gender (Count vs Rate)', fontweight='bold')
ax.set_ylabel('Count', color='#3b82f6'); ax2.set_ylabel('Rate (%)', color='#f97316')
for b in bars1:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+50, int(b.get_height()), ha='center', fontsize=8)
for b in bars2:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f'{b.get_height():.1f}%', ha='center', fontsize=8)
savefig('03_diabetes_by_gender.png')

# --- Q5 & Q6: Race ---
race_diab = df.groupby('race')['diabetes'].agg(['sum', 'mean']).sort_values('sum', ascending=False)
race_diab['mean'] = race_diab['mean'] * 100
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(race_diab))
ax2 = ax.twinx()
bars1 = ax.bar(x-0.2, race_diab['sum'], width=0.4, color='#3b82f6', label='Count')
bars2 = ax2.bar(x+0.2, race_diab['mean'], width=0.4, color='#f97316', label='Rate (%)')
ax.set_xticks(x); ax.set_xticklabels(race_diab.index, rotation=20, ha='right')
ax.set_title('Q5-6: Diabetic Patients by Race (Count vs Rate)', fontweight='bold')
ax.set_ylabel('Count', color='#3b82f6'); ax2.set_ylabel('Rate (%)', color='#f97316')
savefig('04_diabetes_by_race.png')


# ===================================================================
# PART 2: LIFESTYLE FACTORS
# ===================================================================
smoke_order = ['never', 'No Info', 'former', 'not current', 'ever', 'current']
smoke_order = [s for s in smoke_order if s in df['smoking_history'].unique()]

# --- Q7: Smoking vs diabetes ---
smoke_diab = df.groupby('smoking_history')['diabetes'].agg(['sum', 'mean']).reindex(smoke_order)
smoke_diab['mean'] = smoke_diab['mean'] * 100
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(smoke_diab))
ax2 = ax.twinx()
ax.bar(x-0.2, smoke_diab['sum'], width=0.4, color='#3b82f6')
ax2.bar(x+0.2, smoke_diab['mean'], width=0.4, color='#f97316')
ax.set_xticks(x); ax.set_xticklabels(smoke_diab.index, rotation=30, ha='right')
ax.set_title('Q7: Diabetic Patients by Smoking Category', fontweight='bold')
ax.set_ylabel('Diabetic Count', color='#3b82f6'); ax2.set_ylabel('Diabetes Rate (%)', color='#f97316')
savefig('05_diabetes_by_smoking_category.png')

# --- Q8: Age group with most smokers ---
smoker_categories = ['current', 'former', 'not current', 'ever']
smokers_df = df[df['smoking_history'].isin(smoker_categories)]
age_smoke_count = smokers_df.groupby('age_group').size()
plt.figure(figsize=(8, 5))
bars = plt.bar(age_smoke_count.index.astype(str), age_smoke_count.values, color='#10b981')
plt.title('Q8: Number of Smokers (Any History) by Age Group', fontweight='bold')
plt.xlabel('Age Group'); plt.ylabel('Smoker Count')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+20, int(b.get_height()), ha='center', fontsize=9)
savefig('06_smokers_by_age_group.png')

# --- Q9: Gender vs smoking ---
gender_smoke = pd.crosstab(df['gender'], df['smoking_history'])[smoke_order]
fig, ax = plt.subplots(figsize=(9, 5))
gender_smoke.plot(kind='bar', stacked=True, ax=ax, colormap='tab10')
ax.set_title('Q9: Smoking History Distribution by Gender', fontweight='bold')
ax.set_xlabel('Gender'); ax.set_ylabel('Count')
ax.legend(title='Smoking History', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
ax.tick_params(axis='x', rotation=0)
savefig('07_smoking_by_gender.png')

# --- Q10 & Q11: Smoking vs heart disease ---
smoke_heart = df.groupby('smoking_history')['heart_disease'].agg(['sum', 'mean']).reindex(smoke_order)
smoke_heart['mean'] = smoke_heart['mean'] * 100
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(smoke_heart))
ax2 = ax.twinx()
ax.bar(x-0.2, smoke_heart['sum'], width=0.4, color='#ef4444')
ax2.bar(x+0.2, smoke_heart['mean'], width=0.4, color='#a855f7')
ax.set_xticks(x); ax.set_xticklabels(smoke_heart.index, rotation=30, ha='right')
ax.set_title('Q10-11: Heart Disease Cases by Smoking Category', fontweight='bold')
ax.set_ylabel('Heart Disease Count', color='#ef4444'); ax2.set_ylabel('Heart Disease Rate (%)', color='#a855f7')
savefig('08_heart_disease_by_smoking.png')


# ===================================================================
# PART 3: MEDICAL CONDITIONS / COMORBIDITIES
# ===================================================================

# --- Q12: Heart disease vs diabetes ---
hd_diab = df.groupby('heart_disease')['diabetes'].mean() * 100
plt.figure(figsize=(6, 5))
bars = plt.bar(['No Heart Disease', 'Heart Disease'], hd_diab.values, color=['#3b82f6', '#ef4444'])
plt.title('Q12: Diabetes Prevalence vs Heart Disease', fontweight='bold')
plt.ylabel('Diabetes Rate (%)')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', fontweight='bold')
savefig('09_diabetes_vs_heart_disease.png')

# --- Q13: Hypertension vs diabetes ---
htn_diab = df.groupby('hypertension')['diabetes'].mean() * 100
plt.figure(figsize=(6, 5))
bars = plt.bar(['No Hypertension', 'Hypertension'], htn_diab.values, color=['#3b82f6', '#f97316'])
plt.title('Q13: Diabetes Prevalence vs Hypertension', fontweight='bold')
plt.ylabel('Diabetes Rate (%)')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', fontweight='bold')
savefig('10_diabetes_vs_hypertension.png')

# --- Q14: Comorbidity groups ---
def comorbid_group(row):
    if row['hypertension'] == 0 and row['heart_disease'] == 0:
        return 'Neither'
    elif row['hypertension'] == 1 and row['heart_disease'] == 0:
        return 'Hypertension only'
    elif row['hypertension'] == 0 and row['heart_disease'] == 1:
        return 'Heart Disease only'
    else:
        return 'Both'
df['comorbid_group'] = df.apply(comorbid_group, axis=1)
comorbid_order = ['Neither', 'Hypertension only', 'Heart Disease only', 'Both']
comorbid_diab = df.groupby('comorbid_group')['diabetes'].mean().reindex(comorbid_order) * 100
plt.figure(figsize=(8, 5))
bars = plt.bar(comorbid_diab.index, comorbid_diab.values, color=['#94a3b8', '#f97316', '#ef4444', '#7c3aed'])
plt.title('Q14: Diabetes Prevalence by Comorbidity Group', fontweight='bold')
plt.ylabel('Diabetes Rate (%)')
plt.xticks(rotation=15)
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', fontweight='bold')
savefig('11_diabetes_by_comorbidity_group.png')

# --- Q15: Number of comorbidities (supporting visual) ---
df['num_comorbidities'] = df['hypertension'] + df['heart_disease']
comorbid_count_diab = df.groupby('num_comorbidities')['diabetes'].mean() * 100
plt.figure(figsize=(7, 5))
bars = plt.bar(comorbid_count_diab.index.astype(str), comorbid_count_diab.values, color='#0ea5e9')
plt.title('Q15: Diabetes Rate by Number of Comorbidities', fontweight='bold')
plt.xlabel('Number of Comorbidities (Hypertension + Heart Disease)')
plt.ylabel('Diabetes Rate (%)')
for b in bars:
    plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', fontweight='bold')
savefig('12_diabetes_by_num_comorbidities.png')


# ===================================================================
# PART 4: CLINICAL MEASUREMENTS
# ===================================================================

# --- Q16: BMI distribution ---
plt.figure(figsize=(7, 5))
ax = sns.boxplot(data=df, x='diabetes_label', y='bmi', hue='diabetes_label',
                  palette=['#3b82f6', '#ef4444'], legend=False)
plt.title('Q16: BMI Distribution - Diabetic vs Non-Diabetic', fontweight='bold')
plt.xlabel(''); plt.ylabel('BMI')
means = df.groupby('diabetes_label')['bmi'].mean()
plt.text(0, df['bmi'].max()*0.95, f"Mean: {means['Non-Diabetic']:.1f}", ha='center', fontsize=9)
plt.text(1, df['bmi'].max()*0.95, f"Mean: {means['Diabetic']:.1f}", ha='center', fontsize=9)
savefig('13_bmi_distribution.png')

# --- Q17: HbA1c distribution (discrete values -> log-scale count chart with threshold) ---
hba1c_ct = pd.crosstab(df['hbA1c_level'], df['diabetes_label'])[['Non-Diabetic', 'Diabetic']]
fig, ax = plt.subplots(figsize=(9, 5))
hba1c_ct.plot(kind='bar', ax=ax, color=['#3b82f6', '#ef4444'], width=0.8)
ax.legend(title='')
ax.set_yscale('log')
ax.set_ylim(top=ax.get_ylim()[1]*3)
thresh_x = hba1c_ct.index.get_loc(5.7) - 0.5
ax.axvline(x=thresh_x, color='gray', linestyle='--', linewidth=1.5)
ax.annotate('Clinical threshold\n(5.7%)', xy=(thresh_x, 0), xycoords=('data', 'axes fraction'),
            xytext=(thresh_x, 0.55), textcoords=('data', 'axes fraction'),
            fontsize=8, color='gray', ha='center')
ax.set_title('Q17: HbA1c Level Counts by Diabetes Status (log scale)', fontweight='bold')
ax.set_xlabel('HbA1c Level (%)'); ax.set_ylabel('Patient Count (log scale)')
ax.tick_params(axis='x', rotation=0)
savefig('14_hba1c_distribution.png')

# --- Q18: Blood glucose distribution (discrete values -> log-scale count chart with threshold) ---
glucose_ct = pd.crosstab(df['blood_glucose_level'], df['diabetes_label'])[['Non-Diabetic', 'Diabetic']]
fig, ax = plt.subplots(figsize=(9, 5))
glucose_ct.plot(kind='bar', ax=ax, color=['#3b82f6', '#ef4444'], width=0.8)
ax.legend(title='')
ax.set_yscale('log')
ax.set_ylim(top=ax.get_ylim()[1]*3)
thresh_x2 = glucose_ct.index.get_loc(126) - 0.5
ax.axvline(x=thresh_x2, color='gray', linestyle='--', linewidth=1.5)
ax.annotate('Clinical threshold\n(126 mg/dL)', xy=(thresh_x2, 0), xycoords=('data', 'axes fraction'),
            xytext=(thresh_x2, 0.55), textcoords=('data', 'axes fraction'),
            fontsize=8, color='gray', ha='center')
ax.set_title('Q18: Blood Glucose Counts by Diabetes Status (log scale)', fontweight='bold')
ax.set_xlabel('Blood Glucose Level (mg/dL)'); ax.set_ylabel('Patient Count (log scale)')
ax.tick_params(axis='x', rotation=45)
savefig('15_glucose_distribution.png')

# --- Mean comparison summary chart ---
metrics_labels = ['BMI', 'HbA1c Level', 'Blood Glucose\n(mg/dL, /10 for scale)']
nd_means = [df[df['diabetes']==0]['bmi'].mean(), df[df['diabetes']==0]['hbA1c_level'].mean(),
            df[df['diabetes']==0]['blood_glucose_level'].mean()/10]
d_means = [df[df['diabetes']==1]['bmi'].mean(), df[df['diabetes']==1]['hbA1c_level'].mean(),
           df[df['diabetes']==1]['blood_glucose_level'].mean()/10]
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(3)
ax.bar(x-0.2, nd_means, width=0.4, color='#3b82f6', label='Non-Diabetic')
ax.bar(x+0.2, d_means, width=0.4, color='#ef4444', label='Diabetic')
ax.set_xticks(x); ax.set_xticklabels(metrics_labels, fontsize=9)
ax.set_title('Mean Clinical Values: Diabetic vs Non-Diabetic', fontweight='bold')
ax.legend()
for i, (a, b) in enumerate(zip(nd_means, d_means)):
    ax.text(i-0.2, a+0.3, f'{a:.1f}', ha='center', fontsize=8)
    ax.text(i+0.2, b+0.3, f'{b:.1f}', ha='center', fontsize=8)
savefig('16_mean_clinical_values_summary.png')

# --- Q19: BMI vs Blood Glucose scatter ---
rng = np.random.default_rng(42)
sample = df.sample(5000, random_state=42).copy()
jitter_bmi = sample['bmi'] + rng.normal(0, 0.3, len(sample))
jitter_glucose = sample['blood_glucose_level'] + rng.normal(0, 3, len(sample))
jitter_hba1c = sample['hbA1c_level'] + rng.normal(0, 0.05, len(sample))

corr_bmi_glucose = df['bmi'].corr(df['blood_glucose_level'])
plt.figure(figsize=(7, 5.5))
plt.scatter(jitter_bmi, jitter_glucose, c=sample['diabetes'], cmap='coolwarm', alpha=0.35, s=10)
plt.title('Q19: BMI vs Blood Glucose (jittered, colored by Diabetes)', fontweight='bold')
plt.xlabel('BMI'); plt.ylabel('Blood Glucose Level'); plt.xlim(10, 60)
plt.text(0.05, 0.95, f"r = {corr_bmi_glucose:.3f}", transform=plt.gca().transAxes,
          fontsize=11, fontweight='bold', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
savefig('17_bmi_vs_glucose_scatter.png')

# --- Q20: HbA1c vs Blood Glucose scatter ---
corr_hba1c_glucose = df['hbA1c_level'].corr(df['blood_glucose_level'])
plt.figure(figsize=(7, 5.5))
plt.scatter(jitter_hba1c, jitter_glucose, c=sample['diabetes'], cmap='coolwarm', alpha=0.35, s=10)
plt.title('Q20: HbA1c vs Blood Glucose (jittered, colored by Diabetes)', fontweight='bold')
plt.xlabel('HbA1c Level'); plt.ylabel('Blood Glucose Level')
plt.text(0.05, 0.95, f"r = {corr_hba1c_glucose:.3f}", transform=plt.gca().transAxes,
          fontsize=11, fontweight='bold', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
savefig('18_hba1c_vs_glucose_scatter.png')

# --- Q21 & Q22: Correlation heatmap ---
corr_cols = ['age', 'bmi', 'hbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease', 'diabetes']
corr = df[corr_cols].corr()
plt.figure(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, cbar_kws={'label': 'Correlation'})
plt.title('Q21-22: Correlation Heatmap of Key Variables', fontweight='bold')
savefig('19_correlation_heatmap.png')

# -----------------------------------------------------------------
# PRINT SUMMARY STATS (used to write the report answers)
# -----------------------------------------------------------------
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print("\n--- Part 1 ---")
print("Diabetic count by age group:\n", age_diab_count)
print("\nDiabetes rate (%) by age group:\n", age_diab_rate.round(2))
print("\nGender diabetic counts:\n", df.groupby('gender')['diabetes'].sum())
print("\nGender diabetes rate (%):\n", (df.groupby('gender')['diabetes'].mean()*100).round(2))
print("\nRace diabetic counts:\n", race_diab['sum'])
print("\nRace diabetes rate (%):\n", race_diab['mean'].round(2))

print("\n--- Part 2 ---")
print("Diabetic count by smoking category:\n", smoke_diab['sum'])
print("\nDiabetes rate (%) by smoking category:\n", smoke_diab['mean'].round(2))
print("\nSmoker count by age group:\n", age_smoke_count)
print("\nHeart disease count by smoking category:\n", smoke_heart['sum'])
print("\nHeart disease rate (%) by smoking category:\n", smoke_heart['mean'].round(2))

print("\n--- Part 3 ---")
print("Diabetes rate by heart disease:\n", hd_diab.round(2))
print("\nDiabetes rate by hypertension:\n", htn_diab.round(2))
print("\nDiabetes rate by comorbidity group:\n", comorbid_diab.round(2))

print("\n--- Part 4 ---")
print("BMI mean by diabetes status:\n", df.groupby('diabetes_label')['bmi'].mean().round(2))
print("\nHbA1c mean by diabetes status:\n", df.groupby('diabetes_label')['hbA1c_level'].mean().round(2))
print("\nBlood glucose mean by diabetes status:\n", df.groupby('diabetes_label')['blood_glucose_level'].mean().round(2))
print("\nFull correlation with diabetes:\n", corr['diabetes'].sort_values(ascending=False))
print("\nBMI vs Glucose correlation:", round(corr_bmi_glucose, 3))
print("HbA1c vs Glucose correlation:", round(corr_hba1c_glucose, 3))

print("\nDONE - All charts saved to:", SCREENSHOTS_DIR)
