import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')
from sklearn.datasets import fetch_openml
elec_data = fetch_openml(name='electricity', version=1)
elec_df = elec_data.frame
print("Data shape:", elec_data.data.shape)
print("Feature names:", elec_data.feature_names)
print("Target names:", elec_data.target_names)
from sklearn.model_selection import train_test_split
train_data, test_data = train_test_split(
    elec_df, test_size=0.25, random_state=20
)
print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
train_data.head(10)
train_data.info()
train_data.describe()
train_data.isnull().sum()
corr = train_data.corr(numeric_only=True)
plt.figure(figsize=(12, 7))
sns.heatmap(corr, annot=True, cmap='crest')
plt.show()
plt.figure(figsize=(12, 7))
sns.countplot(data=train_data, x='class')
plt.show()
plt.figure(figsize=(13, 8))
sns.countplot(data=train_data, x='day', hue='class')
plt.show()
train_data.hist(bins=50, figsize=(15, 10))
plt.show()

# ----------Data preparation----------
X_train = train_data.drop('class', axis=1).copy()
X_test = test_data.drop('class', axis=1).copy()
X_train['day'] = X_train['day'].astype(int)
X_test['day'] = X_test['day'].astype(int)
label_enc = LabelEncoder()
y_train_prepared = label_enc.fit_transform(train_data['class'])
y_test_prepared = label_enc.transform(test_data['class'])
print(label_enc.classes_)
def accuracy(model, data, labels):
    predictions = model.predict(data)
    acc = accuracy_score(labels, predictions)
    return acc

# ----------Bagging Classifier----------
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
bag_classifier = BaggingClassifier(
    DecisionTreeClassifier(class_weight='balanced'),
    max_samples=0.5, max_features=0.5, bootstrap=False, random_state=42
)
bag_classifier.fit(X_train, y_train_prepared)
print(accuracy(bag_classifier, X_train, y_train_prepared))

# -------------Gradient Boosting Classifier----------
from sklearn.ensemble import GradientBoostingClassifier
grad_boost_clf = GradientBoostingClassifier(
    n_estimators=500,
    learning_rate=0.8,
    random_state=42,
    max_depth=2
)
grad_boost_clf.fit(X_train, y_train_prepared)
print(accuracy(grad_boost_clf, X_train, y_train_prepared))

# -------------Adaboost Classifier-------------
from sklearn.ensemble import AdaBoostClassifier
adaboost_clf = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=3, class_weight='balanced'),
    n_estimators=300,
    learning_rate=0.5,
    random_state=42
)
adaboost_clf.fit(X_train, y_train_prepared)
print(accuracy(adaboost_clf, X_train, y_train_prepared))

# -------------XGBoost-------------
import xgboost as xgb
xgb_clf = xgb.XGBClassifier(random_state=42)
xgb_clf.fit(X_train, y_train_prepared)
print(accuracy(xgb_clf, X_train, y_train_prepared))

# -------------Base models for Voting and Stacking-------------
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
base_models = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
]

# -------------Voting Classifier (Hard and Soft)-------------
from sklearn.ensemble import VotingClassifier
voting_hard = VotingClassifier(estimators=base_models, voting='hard')
voting_hard.fit(X_train, y_train_prepared)
print(accuracy(voting_hard, X_train, y_train_prepared))
voting_soft = VotingClassifier(estimators=base_models, voting='soft')
voting_soft.fit(X_train, y_train_prepared)
print(accuracy(voting_soft, X_train, y_train_prepared))

# -------------Stacking-------------
from sklearn.ensemble import StackingClassifier
stack_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5
)
stack_clf.fit(X_train, y_train_prepared)
print(accuracy(stack_clf, X_train, y_train_prepared))

#  -------------Evaluating on test set-------------
print(accuracy(bag_classifier, X_test, y_test_prepared))
print(accuracy(grad_boost_clf, X_test, y_test_prepared))
print(accuracy(adaboost_clf, X_test, y_test_prepared))
print(accuracy(xgb_clf, X_test, y_test_prepared))
print(accuracy(voting_hard, X_test, y_test_prepared))
print(accuracy(voting_soft, X_test, y_test_prepared))
print(accuracy(stack_clf, X_test, y_test_prepared))

# -------------Comparison of all algorithms-------------
all_models = {
    'Bagging': bag_classifier,
    'Gradient Boosting': grad_boost_clf,
    'AdaBoost': adaboost_clf,
    'XGBoost': xgb_clf,
    'Voting (Hard)': voting_hard,
    'Voting (Soft)': voting_soft,
    'Stacking': stack_clf,
}
results = []
for name, model in all_models.items():
    train_acc = accuracy(model, X_train, y_train_prepared)
    test_acc = accuracy(model, X_test, y_test_prepared)
    results.append({
        'Model': name,
        'Train Accuracy': round(train_acc, 4),
        'Test Accuracy': round(test_acc, 4),
        'Overfit Gap': round(train_acc - test_acc, 4),
    })
results_df = pd.DataFrame(results).sort_values('Test Accuracy', ascending=False)
print(results_df.to_string(index=False))
plt.figure(figsize=(11, 6))
res_melt = results_df.melt(id_vars='Model', value_vars=['Train Accuracy', 'Test Accuracy'], var_name='Set', value_name='Accuracy')
sns.barplot(data=res_melt, x='Accuracy', y='Model', hue='Set')
plt.xlim(0.6, 1.0)
plt.title('Ensemble Models: Train vs Test Accuracy')
plt.show()