# Activity 1: Voting and Bagging

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

import warnings
warnings.filterwarnings('ignore')


# Load the dataset from the same folder as this Python file
file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'water_potability.csv')
water_df = pd.read_csv(file_path)

print("Data shape:", water_df.shape)
print(water_df.head(10))
print("\nMissing values:")
print(water_df.isnull().sum())

print("\nPotability distribution:")
print(water_df['Potability'].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=water_df, x='Potability')
plt.title("Potability Class Distribution")
plt.show()


# Split the data
X = water_df.drop('Potability', axis=1)
y = water_df['Potability']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Fill missing values using only the training data median
imputer = SimpleImputer(strategy='median')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)


# Train single models
lr_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
svc_model = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

lr_model.fit(X_train, y_train)
svc_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)


# Voting Classifier
models = [
    ('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))),
    ('svc', make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
]

voting_hard = VotingClassifier(models, voting='hard')
voting_soft = VotingClassifier(models, voting='soft')

voting_hard.fit(X_train, y_train)
voting_soft.fit(X_train, y_train)


# Train one single Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)


# Bagging and Pasting
bag_10 = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    n_estimators=10, max_samples=0.5, bootstrap=True, random_state=42
)

bag_100 = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    n_estimators=100, max_samples=0.5, bootstrap=True, random_state=42
)

pasting_100 = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    n_estimators=100, max_samples=0.5, bootstrap=False, random_state=42
)

bag_10.fit(X_train, y_train)
bag_100.fit(X_train, y_train)
pasting_100.fit(X_train, y_train)


# Compare all models
models = {
    'Logistic Regression': lr_model,
    'SVC': svc_model,
    'Random Forest': rf_model,
    'Voting Hard': voting_hard,
    'Voting Soft': voting_soft,
    'Decision Tree': tree_model,
    'Bagging 10': bag_10,
    'Bagging 100': bag_100,
    'Pasting 100': pasting_100
}

results = []

for name, model in models.items():
    predictions = model.predict(X_test)
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions, zero_division=0),
        'Recall': recall_score(y_test, predictions, zero_division=0),
        'F1-score': f1_score(y_test, predictions, zero_division=0)
    })

results_df = pd.DataFrame(results).sort_values(by='F1-score', ascending=False)
print("\nModel Comparison:")
print(results_df.to_string(index=False))


# Confusion matrix of the best model
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]
best_predictions = best_model.predict(X_test)

print("\nBest model:", best_model_name)
print("\nClassification Report:")
print(classification_report(y_test, best_predictions, zero_division=0))

cm = confusion_matrix(y_test, best_predictions)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - " + best_model_name)
plt.show()


# Did voting or bagging beat the best single model?
single_models = results_df[results_df['Model'].isin(
    ['Logistic Regression', 'SVC', 'Random Forest', 'Decision Tree']
)]
ensemble_models = results_df[results_df['Model'].str.contains(
    'Voting|Bagging|Pasting'
)]

best_single_f1 = single_models['F1-score'].max()
best_ensemble_f1 = ensemble_models['F1-score'].max()

if best_ensemble_f1 > best_single_f1:
    print("\nVoting or bagging beat the best single model based on F1-score.")
else:
    print("\nVoting and bagging did not beat the best single model based on F1-score.")

print("Best single-model F1-score:", round(best_single_f1, 4))
print("Best ensemble F1-score:", round(best_ensemble_f1, 4))
