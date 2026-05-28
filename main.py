
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("micro_finance_dataset.csv")

print("\n===== MICRO FINANCE ANALYSIS SYSTEM =====")
print("\nDataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Loan Status Count
print("\nLoan Status Distribution:")
print(df['Loan_Status'].value_counts())

# Visualization 1
plt.figure(figsize=(8,5))
sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Status Distribution")
plt.show()

# Visualization 2
plt.figure(figsize=(8,5))
sns.scatterplot(x='Monthly_Income', y='Loan_Amount', hue='Loan_Status', data=df)
plt.title("Income vs Loan Amount")
plt.show()

# Visualization 3
plt.figure(figsize=(8,5))
sns.histplot(df['Credit_Score'], bins=10, kde=True)
plt.title("Credit Score Distribution")
plt.show()

# Encode categorical columns
encoder = LabelEncoder()

df['Gender'] = encoder.fit_transform(df['Gender'])
df['Location'] = encoder.fit_transform(df['Location'])
df['Occupation'] = encoder.fit_transform(df['Occupation'])
df['Payment_History'] = encoder.fit_transform(df['Payment_History'])

# Convert target column
df['Loan_Status'] = df['Loan_Status'].map({
    'Active': 0,
    'Completed': 1,
    'Defaulted': 2
})

# Features and target
X = df[[
    'Gender',
    'Age',
    'Location',
    'Occupation',
    'Monthly_Income',
    'Loan_Amount',
    'Interest_Rate',
    'Loan_Duration_Months',
    'Monthly_Repayment',
    'Savings_Amount',
    'Credit_Score',
    'Payment_History'
]]

y = df['Loan_Status']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nProject Completed Successfully!")
