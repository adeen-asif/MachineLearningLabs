# Activity 3: Stacking for Regression

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')


# Load the dataset from the same folder as this Python file
file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'insurance.csv')
insurance_df = pd.read_csv(file_path)

print("Data shape:", insurance_df.shape)
print(insurance_df.head(10))
print("\nMissing values:")
print(insurance_df.isnull().sum())

print("\nCharges summary statistics:")
print(insurance_df['charges'].describe())


# Encode sex and smoker as 0 and 1
insurance_df['sex'] = insurance_df['sex'].map({'female': 0, 'male': 1})
insurance_df['smoker'] = insurance_df['smoker'].map({'no': 0, 'yes': 1})

# One-hot encode region
insurance_df = pd.get_dummies(insurance_df, columns=['region'], drop_first=True, dtype=int)


# Split the data
X = insurance_df.drop('charges', axis=1)
y = insurance_df['charges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)


# Train single regression models
ridge_model = make_pipeline(StandardScaler(), Ridge())
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
grad_boost_model = GradientBoostingRegressor(random_state=42)

ridge_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)
grad_boost_model.fit(X_train, y_train)


# Build Stacking Regressor
base_models = [
    ('ridge', make_pipeline(StandardScaler(), Ridge())),
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingRegressor(random_state=42))
]

stack_model = StackingRegressor(
    estimators=base_models,
    final_estimator=LinearRegression(),
    cv=5
)

stack_model.fit(X_train, y_train)


# Compare all four models
models = {
    'Ridge': ridge_model,
    'Random Forest': rf_model,
    'Gradient Boosting': grad_boost_model,
    'Stacking': stack_model
}

results = []

for name, model in models.items():
    predictions = model.predict(X_test)

    results.append({
        'Model': name,
        'MAE': mean_absolute_error(y_test, predictions),
        'RMSE': np.sqrt(mean_squared_error(y_test, predictions)),
        'R2': r2_score(y_test, predictions)
    })

results_df = pd.DataFrame(results).sort_values(by='R2', ascending=False)
print("\nModel Comparison:")
print(results_df.to_string(index=False))


# Print coefficients of the final estimator
print("\nFinal Estimator Coefficients:")
final_model = stack_model.final_estimator_

for name, coefficient in zip(['Ridge prediction', 'Random Forest prediction',
                              'Gradient Boosting prediction'], final_model.coef_):
    print(name, ":", coefficient)

print("\nThe base model with the largest absolute coefficient has the strongest influence in the final stacking model.")
print("These coefficients show the contribution of each base model's prediction; they are not feature coefficients.")


# Plot actual versus predicted charges for the Stacking model
stack_predictions = stack_model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, stack_predictions, alpha=0.6)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Charges - Stacking Regressor")

# Reference line
min_value = min(y_test.min(), stack_predictions.min())
max_value = max(y_test.max(), stack_predictions.max())
plt.plot([min_value, max_value], [min_value, max_value], linestyle='--')

plt.show()
