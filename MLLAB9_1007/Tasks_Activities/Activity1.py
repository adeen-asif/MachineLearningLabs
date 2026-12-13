# Activity 1 - Compare Activation Functions (Pima Diabetes, diabetes.csv)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load data, check shape and class counts
df = pd.read_csv("diabetes.csv")
print("Shape:", df.shape)
print("Class counts:\n", df["Outcome"].value_counts())

# 2. Zeros mean missing -> replace with column median
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in cols:
    median = df.loc[df[c] != 0, c].median()   # median of the real (non-zero) values
    df[c] = df[c].replace(0, median)

# 3. Split 80/20 with stratify, then scale (fit on train only)
X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Network: Dense(16) hidden, 1 sigmoid output, binary_crossentropy
def run(activation, seed):
    tf.keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(16, activation=activation),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=50, verbose=0)
    return model.evaluate(X_test, y_test, verbose=0)[1]

# 5. Test each activation 3 times with different seeds and average
activations = ["relu", "tanh", "sigmoid", "leaky_relu"]
seeds = [1, 2, 3]
avg_acc = {}
for act in activations:
    scores = [run(act, s) for s in seeds]
    avg_acc[act] = np.mean(scores)
    print(f"{act:<12} scores={np.round(scores, 4)}  mean={avg_acc[act]:.4f}")

# 6. Bar chart of average accuracy
plt.figure(figsize=(6, 4))
plt.bar(avg_acc.keys(), avg_acc.values(), color="steelblue")
plt.ylim(min(avg_acc.values()) - 0.05, max(avg_acc.values()) + 0.03)
plt.ylabel("Average test accuracy")
plt.title("Diabetes: activation comparison (3 seeds)")
for i, v in enumerate(avg_acc.values()):
    plt.text(i, v + 0.002, f"{v:.3f}", ha="center")
plt.tight_layout()
plt.savefig("activity1_bar_chart.png")
plt.show()

best = max(avg_acc, key=avg_acc.get)
print(f"\nBest activation: {best}")
print("Write your 3 lines here: which activation worked best and why "
      "(compare the differences with the noise of a small test set of 154 patients).")