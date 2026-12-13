# Activation Functions (Iris dataset)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

tf.keras.utils.set_random_seed(42)   # same results every run

# 1. Load the data and split it (80% train, 20% test)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 2. Scale the features (learn the scaling from training data only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. One function: build, train and test a network for a given activation
def test_activation(activation):
    model = keras.Sequential([
        layers.Input(shape=(4,)),                  # 4 flower measurements
        layers.Dense(64, activation=activation),   # hidden layer
        layers.Dense(3, activation="softmax"),     # output: 3 flower types
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=50, verbose=0)
    return model.evaluate(X_test, y_test, verbose=0)[1]

# 4. Try every activation function
activations = ["tanh", "sigmoid", "relu", "leaky_relu", "linear"]
print("=== Iris: accuracy for each hidden-layer activation ===")
for name in activations:
    tf.keras.utils.set_random_seed(42)
    print(f"{name:<12} -> {test_activation(name):.4f}")