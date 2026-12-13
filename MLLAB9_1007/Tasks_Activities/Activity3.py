# Activity 3 - Hyperband and Full Evaluation (Heart Disease, heart.csv)
# Install first:  pip install keras-tuner
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
import keras_tuner as kt
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

keras.utils.set_random_seed(42)

# 1. Load data and remove duplicates
df = pd.read_csv("heart.csv")
print("Shape before:", df.shape)
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after :", df.shape)
# Why it matters: duplicate rows can land in both train and test sets,
# so the model is tested on rows it already saw -> accuracy looks too high (data leakage).

# 2. Split 80/20 stratified and scale
X = df.drop("target", axis=1).values
y = df["target"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Hyperband: neurons 8-64, activation, optimizer, max_epochs=30
def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(hp.Int("neurons", 8, 64, step=8),
                     activation=hp.Choice("activation", ["relu", "tanh"])),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

tuner = kt.Hyperband(build_model, objective="val_accuracy", max_epochs=30,
                     directory="hb_heart", project_name="heart", overwrite=True)
tuner.search(X_train, y_train, validation_split=0.2, verbose=0)
best_hp = tuner.get_best_hyperparameters(1)[0]
print("Best settings:", best_hp.values)

# 4. Retrain a FRESH model with the best settings (full 30 epochs)
model = tuner.hypermodel.build(best_hp)
model.fit(X_train, y_train, epochs=30, verbose=0)

# 5. Full evaluation
y_prob = model.predict(X_test, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

def report(name, y_true, y_pred, y_prob):
    return {"Model": name,
            "Accuracy":  accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall":    recall_score(y_true, y_pred),
            "F1":        f1_score(y_true, y_pred),
            "ROC-AUC":   roc_auc_score(y_true, y_prob)}

nn_row = report("Neural Net (Hyperband)", y_test, y_pred, y_prob)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                       display_labels=["No disease", "Disease"]).plot(cmap="Blues")
plt.title("Neural Network - Confusion Matrix")
plt.tight_layout()
plt.savefig("activity3_nn_confusion_matrix.png")
plt.show()

# 6. Compare with Random Forest on the same split
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_row = report("Random Forest", y_test, rf_pred, rf_prob)

results = pd.DataFrame([nn_row, rf_row]).round(4)
print("\n", results.to_string(index=False))
print("\nWhich is better and why? Compare Recall and ROC-AUC first: in a medical task a "
      "false negative (missing a sick patient) is worse than a false positive.")