import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import os

# Ensure screenshots directory exists
if not os.path.exists('screenshots'):
    os.makedirs('screenshots')

# =================================================================
# Section 1 — Data Loading & Initial Inspection
# =================================================================
print("--- Section 1: Data Loading & Initial Inspection ---")
df = pd.read_csv('data/tested.csv')

print(f"Dataset Shape: {df.shape}")
print("\nData Types:")
print(df.dtypes)
print("\nFirst 5 Rows:")
print(df.head())
print("\nStatistical Summary:")
print(df.describe(include='all'))

print("\nMissing Values Report:")
missing_report = pd.DataFrame({
    'Column': df.columns,
    'Missing Count': df.isnull().sum(),
    'Percentage (%)': (df.isnull().sum() / len(df)) * 100
})
print(missing_report)

# =================================================================
# Section 2 — Missing Value Handling
# =================================================================
print("\n--- Section 2: Missing Value Handling ---")

# Age: impute using median grouped by Pclass and Sex
# Strategy chosen because survival varies significantly by class and gender, which often reflects age profiles.
df['Age'] = df['Age'].fillna(df.groupby(['Pclass', 'Sex'])['Age'].transform('median'))
print("Decision: Imputed Age using median grouped by Pclass and Sex.")

# Cabin: drop the column due to excessive missingness
cabin_missing_pct = (df['Cabin'].isnull().sum() / len(df)) * 100
print(f"Cabin Missing Percentage: {cabin_missing_pct:.2f}%")
# Choosing to drop because >75% of data is missing, making imputation unreliable.
df.drop('Cabin', axis=1, inplace=True)
print("Decision: Dropped Cabin column due to excessive missingness.")

# Embarked: fill with the most frequent value (mode)
# Simple choice as there are usually very few missing values here.
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'] = df['Embarked'].fillna(embarked_mode)
print(f"Decision: Filled Embarked with mode ({embarked_mode}).")

# Fare: fill the 1 missing value with median to ensure zero nulls
if df['Fare'].isnull().any():
    fare_median = df['Fare'].median()
    df['Fare'] = df['Fare'].fillna(fare_median)
    print(f"Decision: Filled 1 missing Fare value with median ({fare_median}).")

print(f"\nConfirmation: Total null values remaining: {df.isnull().sum().sum()}")

# =================================================================
# Section 3 — Survival Rate Analysis
# =================================================================
print("\n--- Section 3: Survival Rate Analysis ---")

overall_survival = df['Survived'].mean() * 100
print(f"Overall Survival Rate: {overall_survival:.2f}%")

print("\nSurvival Rate by Sex:")
print(df.groupby('Sex')['Survived'].mean())

print("\nSurvival Rate by Pclass:")
print(df.groupby('Pclass')['Survived'].mean())

print("\nSurvival Rate by Embarked:")
print(df.groupby('Embarked')['Survived'].mean())

# Survival rate by Age group
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 17, 59, 100], labels=['Child', 'Teen', 'Adult', 'Senior'])
print("\nSurvival Rate by Age Group:")
print(df.groupby('AgeGroup', observed=False)['Survived'].mean())

# Survival rate by Fare quartile
df['FareQuartile'] = pd.qcut(df['Fare'], 4)
print("\nSurvival Rate by Fare Quartile:")
print(df.groupby('FareQuartile', observed=False)['Survived'].mean())

# =================================================================
# Section 4 — Feature Correlation
# =================================================================
print("\n--- Section 4: Feature Correlation ---")

# Encode categorical columns
le = LabelEncoder()
df_corr = df.copy()
df_corr['Sex'] = le.fit_transform(df_corr['Sex'])
# Embarked mapping: C=0, Q=1, S=2
df_corr['Embarked_Code'] = le.fit_transform(df_corr['Embarked'])

# Drop non-numeric and intermediate columns for correlation matrix
cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Embarked', 'AgeGroup', 'FareQuartile']
df_corr_numeric = df_corr.drop(columns=cols_to_drop).select_dtypes(include=[np.number])

corr_matrix = df_corr_numeric.corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

top_corr = corr_matrix['Survived'].sort_values(ascending=False).head(6)[1:] # Exclude Survived itself
print("\nTop 5 features most correlated with Survived:")
print(top_corr)

# =================================================================
# Section 5 — Visualizations
# =================================================================
print("\n--- Section 5: Generating Visualizations ---")
sns.set_theme(style="whitegrid")

# 1. Survival count bar chart
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Survived', palette='viridis')
plt.title('Distribution of Survived vs Not Survived')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.savefig('screenshots/survival_count.png', bbox_inches='tight')
plt.close()

# 2. Survival rate by Sex
plt.figure(figsize=(8, 6))
sns.barplot(data=df, x='Sex', y='Survived', palette='magma')
plt.title('Survival Rate by Sex')
plt.ylabel('Survival Probability')
plt.savefig('screenshots/survival_by_sex.png', bbox_inches='tight')
plt.close()

# 3. Survival rate by Pclass
plt.figure(figsize=(8, 6))
sns.barplot(data=df, x='Pclass', y='Survived', palette='crest')
plt.title('Survival Rate by Pclass')
plt.ylabel('Survival Probability')
plt.savefig('screenshots/survival_by_pclass.png', bbox_inches='tight')
plt.close()

# 4. Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Titanic Features')
plt.savefig('screenshots/correlation_heatmap.png', bbox_inches='tight')
plt.close()

# 5. Age distribution histogram
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', hue='Survived', kde=True, element="step", palette='husl')
plt.title('Age Distribution by Survival Status')
plt.savefig('screenshots/age_distribution.png', bbox_inches='tight')
plt.close()

# 6. Fare distribution boxplot by Pclass
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Pclass', y='Fare', palette='Set2')
plt.title('Fare Distribution by Passenger Class')
plt.savefig('screenshots/fare_boxplot.png', bbox_inches='tight')
plt.close()

# 7. Survival rate by Embarked port
plt.figure(figsize=(8, 6))
sns.barplot(data=df, x='Embarked', y='Survived', palette='cubehelix')
plt.title('Survival Rate by Port of Embarkation')
plt.ylabel('Survival Probability')
plt.savefig('screenshots/survival_by_embarked.png', bbox_inches='tight')
plt.close()

# Bonus: Pairplot
# Selecting key features for pairplot
pairplot_cols = ['Survived', 'Age', 'Fare', 'Pclass', 'Sex']
sns_pairplot = sns.pairplot(df[pairplot_cols], hue='Survived', palette='husl', diag_kind='kde')
sns_pairplot.fig.suptitle('Pairplot of Key Titanic Features', y=1.02)
sns_pairplot.savefig('screenshots/pairplot.png', bbox_inches='tight')
plt.close()

print("Visualizations saved successfully to 'screenshots/' folder.")

# =================================================================
# Section 6 — Final Summary
# =================================================================
print("\n--- Section 6: Final Summary ---")
print(f"Total passengers analyzed: {len(df)}")
print(f"Overall survival rate: {overall_survival:.2f}%")
print(f"Strongest Predictor: {top_corr.index[0]} (Correlation: {top_corr.iloc[0]:.2f})")

print("\nKey Insights:")
print("- Sex: Female passengers had a significantly higher survival rate.")
print("- Pclass: Passengers in higher classes (especially 1st class) were more likely to survive.")
print("- Age Group: Children and young adults showed distinct survival patterns compared to seniors.")
print("- Fare: Higher fares generally correlated with better survival prospects, likely tied to Pclass.")
