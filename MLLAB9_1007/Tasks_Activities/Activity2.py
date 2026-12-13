# Activity 2 - Grid vs Random Search (Mobile Price Classification, train.csv)
import time
import random
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Load, split features/target, split 80/20 stratified, scale
df = pd.read_csv("train.csv")
X = df.drop("price_range", axis=1).values
y = df["price_range"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 2. Function: train a network (4 softmax outputs) from a dictionary of settings
def train_model(settings, verbose=0):
    tf.keras.utils.set_random_seed(42)
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(settings["neurons"], activation=settings["activation"]),
        layers.Dense(4, activation="softmax"),
    ])
    model.compile(optimizer=settings["optimizer"],
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(X_train, y_train, epochs=settings["epochs"],
                        validation_split=0.2, verbose=verbose)
    val_acc = history.history["val_accuracy"][-1]    # used to choose settings
    return model, val_acc

# 3. Search space: 2 x 2 x 2 x 2 = 16 combinations
space = {
    "optimizer":  ["adam", "sgd"],
    "activation": ["relu", "tanh"],
    "neurons":    [16, 64],
    "epochs":     [10, 30],
}
keys = list(space.keys())
all_combos = [dict(zip(keys, v)) for v in itertools.product(*space.values())]
print("Total combinations:", len(all_combos))

def run_search(combos):
    results = []
    for s in combos:
        _, val_acc = train_model(s)
        results.append({**s, "val_accuracy": val_acc})
    return pd.DataFrame(results).sort_values("val_accuracy", ascending=False)

# 4. Grid search (all 16) and random search (5), with timing
t0 = time.time()
grid_df = run_search(all_combos)
t_grid = time.time() - t0

random.seed(42)
t0 = time.time()
random_df = run_search(random.sample(all_combos, 5))
t_random = time.time() - t0

def test_acc(row):
    s = {k: row[k] for k in keys}
    s["neurons"] = int(s["neurons"]); s["epochs"] = int(s["epochs"])
    model, _ = train_model(s)
    return model, model.evaluate(X_test, y_test, verbose=0)[1]

grid_best = grid_df.iloc[0]
random_best = random_df.iloc[0]
_, grid_test = test_acc(grid_best)
_, random_test = test_acc(random_best)

# 5. Best settings in a table
summary = pd.DataFrame([
    {"method": "Grid", "combos": len(grid_df), **{k: grid_best[k] for k in keys},
     "val_acc": round(grid_best["val_accuracy"], 4),
     "test_acc": round(grid_test, 4), "time_s": round(t_grid, 1)},
    {"method": "Random", "combos": len(random_df), **{k: random_best[k] for k in keys},
     "val_acc": round(random_best["val_accuracy"], 4),
     "test_acc": round(random_test, 4), "time_s": round(t_random, 1)},
])
print("\n", summary.to_string(index=False))
same = all(grid_best[k] == random_best[k] for k in keys)
print("\nDid random search find the same best settings as grid search?", same)

# 6. Retrain the best model (grid best) and draw confusion matrix
best_settings = {k: grid_best[k] for k in keys}
best_settings["neurons"] = int(best_settings["neurons"])
best_settings["epochs"] = int(best_settings["epochs"])
model, _ = train_model(best_settings)
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=[0, 1, 2, 3]).plot(cmap="Blues")
plt.title("Mobile Price - Best Model Confusion Matrix")
plt.tight_layout()
plt.savefig("activity2_confusion_matrix.png")
plt.show()