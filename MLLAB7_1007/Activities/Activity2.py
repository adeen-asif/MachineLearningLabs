# Activity 2: Boosting

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings('ignore')


# Load the dataset from the same folder as this Python file
file_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'WA_Fn-UseC_-Telco-Customer-Churn.csv'
)
telco_df = pd.read_csv(file_path)

print("Data shape:", telco_df.shape)
print(telco_df.head(10))
print("\nMissing values:")
print(telco_df.isnull().sum())

print("\nChurn distribution:")
print(telco_df['Churn'].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=telco_df, x='Churn')
plt.title("Customer Churn Distribution")
plt.show()


# Convert TotalCharges from text to numeric
telco_df['TotalCharges'] = pd.to_numeric(telco_df['TotalCharges'], errors='coerce')

print("\nMissing TotalCharges after conversion:", telco_df['TotalCharges'].isnull().sum())

# Fill the 11 blank values with the median
# Median is used because it is less affected by unusually high or low charges.
telco_df['TotalCharges'] = telco_df['TotalCharges'].fillna(telco_df['TotalCharges'].median())


# Drop customerID and encode the target
telco_df = telco_df.drop('customerID', axis=1)
telco_df['Churn'] = telco_df['Churn'].map({'Yes': 1, 'No': 0})

X = telco_df.drop('Churn', axis=1)
y = telco_df['Churn']

# One-hot encode categorical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)


# Train default boosting models
grad_boost_clf = GradientBoostingClassifier(random_state=42)
ada_boost_clf = AdaBoostClassifier(random_state=42)
xgb_clf = XGBClassifier(random_state=42, eval_metric='logloss')

grad_boost_clf.fit(X_train, y_train)
ada_boost_clf.fit(X_train, y_train)
xgb_clf.fit(X_train, y_train)


# Tune XGBoost using GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5],
    'subsample': [0.8, 1.0]
}

grid_search = GridSearchCV(
    XGBClassifier(random_state=42, eval_metric='logloss'),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)
print("\nBest Cross-Validation F1-score:")
print(grid_search.best_score_)

best_xgb = grid_search.best_estimator_


# Compare default and tuned XGBoost on the test set
models = {
    'Default XGBoost': xgb_clf,
    'Tuned XGBoost': best_xgb
}

results = []

for name, model in models.items():
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions, zero_division=0),
        'Recall': recall_score(y_test, predictions, zero_division=0),
        'F1-score': f1_score(y_test, predictions, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, probabilities)
    })

results_df = pd.DataFrame(results)
print("\nDefault and Tuned XGBoost Comparison:")
print(results_df.to_string(index=False))


# Plot the five most important features of tuned XGBoost
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': best_xgb.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance', ascending=False
).head(5)

plt.figure(figsize=(9, 5))
sns.barplot(data=feature_importance, x='Importance', y='Feature')
plt.title("Top 5 Important Features - Tuned XGBoost")
plt.show()


print("\nAccuracy alone can be misleading because the dataset has more customers who stayed than customers who left.")
print("A model can achieve good accuracy by predicting the majority class while failing to identify many customers who churn.")
