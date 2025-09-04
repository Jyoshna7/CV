#Read Data
import pandas as pd

# Read Excel (make sure openpyxl is installed)
df = pd.read_excel("data.xlsx")

# Assuming last column is target
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_train = tf.keras.utils.to_categorical(y_train, num_classes=3)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=3)


#Optimizers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()
from sklearn.datasets import make_moons, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

# PyTorch for XOR backprop demo
import torch
import torch.nn as nn
import torch.optim as optim

# TensorFlow / Keras for NN demos and computational graph
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, initializers, callbacks

# Gradient boosting
import xgboost as xgb
import lightgbm as lgb

# Useful display settings
np.random.seed(0)
tf.random.set_seed(0)
torch.manual_seed(0)

# ==== 1) XOR multilayer backpropagation (PyTorch) ====
print("\n=== XOR with a small 2-layer MLP using PyTorch ===")
# XOR dataset (4 samples)
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float32)
y_xor = np.array([0,1,1,0], dtype=np.int64)

# convert to tensors
X_t = torch.tensor(X_xor)
y_t = torch.tensor(y_xor)

class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        # small MLP with non-linear activation
        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.Tanh(),
            nn.Linear(8, 2)   # output logits for 2 classes
        )
    def forward(self, x):
        return self.net(x)

model = XORNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)  # momentum optimizer

# training loop
for epoch in range(500):
    optimizer.zero_grad()
    logits = model(X_t)
    loss = criterion(logits, y_t)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 100 == 0:
        preds = logits.argmax(dim=1).numpy()
        acc = (preds == y_xor).mean()
        print(f"Epoch {epoch+1:03d} loss={loss.item():.4f} acc={acc:.2f}")

# final predictions
with torch.no_grad():
    out = model(X_t).argmax(dim=1).numpy()
print("XOR predictions:", out, "targets:", y_xor)

# ==== 2) Computational graph & gradients (TensorFlow gradient tape) ====
print("\n=== TensorFlow computational graph: gradient tape example ===")
# simple function f(x, y) = x^2 * y + sin(y)
x = tf.Variable(3.0)
y = tf.Variable(0.5)

with tf.GradientTape() as tape:
    f = x**2 * y + tf.sin(y)
# compute gradients df/dx and df/dy
grads = tape.gradient(f, [x, y])
print("f =", f.numpy(), " df/dx =", grads[0].numpy(), " df/dy =", grads[1].numpy())

# ==== 3) Neural network with different optimizers, initialization, dropout, early stopping (Keras) ====
print("\n=== Keras demo: classifying moons — optimizers, initialization, dropout, early stopping ===")
X, y = make_moons(n_samples=1000, noise=0.2, random_state=1)
X = StandardScaler().fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=1)

def build_model(hidden_units=64, dropout_rate=0.0, kernel_init='glorot_uniform'):
    # demonstrates initialization techniques via kernel_initializer
    model = keras.Sequential([
        layers.Input(shape=(2,)),
        layers.Dense(hidden_units, activation='relu',
                     kernel_initializer=kernel_init),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_units//2, activation='relu',
                     kernel_initializer=initializers.HeNormal() if kernel_init=='he_normal' else kernel_init),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

# Compare Adagrad, SGD(momentum), Adam quickly
optimizers = {
    'Adagrad': keras.optimizers.Adagrad(learning_rate=0.1),
    'SGD_momentum': keras.optimizers.SGD(learning_rate=0.05, momentum=0.9),
    'Adam': keras.optimizers.Adam(learning_rate=0.01)
}

histories = {}
for name, opt in optimizers.items():
    print(f"\nTraining with optimizer: {name}")
    # show different initialization: glorot_uniform or he_normal
    kernel_init = 'glorot_uniform' if name != 'Adagrad' else 'he_normal'
    model = build_model(hidden_units=64, dropout_rate=0.2 if name=='Adam' else 0.0, kernel_init=kernel_init)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    # early stopping monitor val_loss
    es = callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=200, batch_size=32, verbose=0, callbacks=[es])
    histories[name] = history
    val_acc = history.history['val_accuracy'][-1]
    print(f"{name} final val_acc={val_acc:.4f}, epochs_trained={len(history.history['loss'])}")

# Plot training/validation loss for Adam (example)
plt.figure(figsize=(6,4))
h = histories['Adam'].history
plt.plot(h['loss'], label='train_loss')
plt.plot(h['val_loss'], label='val_loss')
plt.title('Adam: train vs val loss (moons)')
plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.show()

# ==== 4) Overfitting vs Underfitting / bias-variance demonstration ====
print("\n=== Bias-Variance: underfit vs overfit demo (Keras model capacity change) ===")
# Underfitting: tiny network; Overfitting: very large network
def train_capacity(hidden_units):
    model = keras.Sequential([
        layers.Input(shape=(2,)),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=100, batch_size=32, verbose=0)
    return history

hist_small = train_capacity(2)    # underfit (high bias)
hist_big = train_capacity(512)    # overfit (high variance)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(hist_small.history['loss'], label='train_loss'); plt.plot(hist_small.history['val_loss'], label='val_loss')
plt.title('Underfit (small model)'); plt.legend()
plt.subplot(1,2,2)
plt.plot(hist_big.history['loss'], label='train_loss'); plt.plot(hist_big.history['val_loss'], label='val_loss')
plt.title('Overfit (big model)'); plt.legend()
plt.show()

print("Observation: small model -> train & val losses high (bias). Big model -> train loss low but val loss rises (variance).")

# ==== 5) Early stopping & Dropout summary ====
print("\n=== Early stopping and Dropout demo already used above: Adam used dropout and EarlyStopping was applied. ===")

# ==== 6) Gradient Boosting: XGBoost and LightGBM on classification (same moons dataset) ====
print("\n=== Gradient boosting: XGBoost and LightGBM on moons dataset ===")
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
params = {'objective':'binary:logistic', 'eval_metric':'logloss', 'eta':0.1, 'max_depth':3}
evallist = [(dtrain, 'train'), (dval, 'eval')]
bst = xgb.train(params, dtrain, num_boost_round=100, evals=evallist, early_stopping_rounds=10, verbose_eval=False)
preds_xgb = (bst.predict(dval) > 0.5).astype(int)
print("XGBoost accuracy:", accuracy_score(y_val, preds_xgb))

# LightGBM
print("\n=== LightGBM on moons dataset ===")

train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

params_lgb = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'learning_rate': 0.1,
    'num_leaves': 31
}

lgbm = lgb.train(
    params_lgb,
    train_data,
    num_boost_round=200,
    valid_sets=[valid_data],
    callbacks=[
        lgb.early_stopping(stopping_rounds=10),
        lgb.log_evaluation(0)   # suppress logs (set to 10 for interval logging)
    ]
)

preds_lgb = (lgbm.predict(X_val, num_iteration=lgbm.best_iteration) > 0.5).astype(int)
print("LightGBM accuracy:", accuracy_score(y_val, preds_lgb))

# ==== 8) Quick reproducible summary table (pandas) ====
results = pd.DataFrame({
    'Model': ['PyTorch XOR MLP', 'Keras Adam (moons)', 'XGBoost', 'LightGBM'],
    'Task': ['XOR (toy)', '2-class moons', '2-class moons', '2-class moons'],
    'Val Accuracy': [None,
                     histories['Adam'].history['val_accuracy'][-1],
                     accuracy_score(y_val, preds_xgb),
                     accuracy_score(y_val, preds_lgb)]
})
print("\nSummary results:")
print(results)


#over fitting under fitting
# Explicit Bias vs Variance demo
def train_capacity(hidden_units):
    model = Sequential([
        Dense(hidden_units, activation="relu", input_shape=(X_train.shape[1],)),  # auto match feature count
        Dense(y_train.shape[1], activation="softmax")  # multi-class for Iris
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100, batch_size=32, verbose=0
    )
    return history

# Try underfit vs overfit
hist_small = train_capacity(2)     # very few hidden units → underfit (high bias)
hist_big   = train_capacity(512)   # huge hidden layer → overfit (high variance)

# Plot results
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(hist_small.history["loss"], label="Train Loss")
plt.plot(hist_small.history["val_loss"], label="Val Loss")
plt.title("Underfitting (High Bias)")
plt.legend()

plt.subplot(1,2,2)
plt.plot(hist_big.history["loss"], label="Train Loss")
plt.plot(hist_big.history["val_loss"], label="Val Loss")
plt.title("Overfitting (High Variance)")
plt.legend()

plt.show()


#optimizers with iris
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.initializers import Zeros, Constant, GlorotUniform, HeNormal
from tensorflow.keras.callbacks import EarlyStopping

tf.config.run_functions_eagerly(True)

# Load and preprocess Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_train = tf.keras.utils.to_categorical(y_train, num_classes=3)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=3)

# Define function to create models
def create_model(initializer, optimizer, use_regularization=False):
    model = Sequential()
    model.add(Dense(16, activation="relu", input_shape=(4,), kernel_initializer=initializer))
    if use_regularization:
        model.add(Dropout(0.3))  # Drop neurons randomly
    model.add(Dense(8, activation="relu", kernel_initializer=initializer))
    if use_regularization:
        model.add(Dropout(0.3))
    model.add(Dense(3, activation="softmax", kernel_initializer=initializer))

    model.compile(optimizer=optimizer,
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# Initializers & Optimizers to test
initializers = {
    "Zeros": Zeros(),
    "Constant(0.1)": Constant(0.1),
    "Xavier(Glorot)": GlorotUniform(),
    "HeNormal": HeNormal()
}
optimizers = {
    "SGD": lambda: tf.keras.optimizers.SGD(learning_rate=0.01),
    "Momentum": lambda: tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "Adagrad": lambda: tf.keras.optimizers.Adagrad(learning_rate=0.01),
    "Adam": lambda: tf.keras.optimizers.Adam(learning_rate=0.01),
    "RMSprop": lambda: tf.keras.optimizers.RMSprop(learning_rate=0.01)
}


# Run experiments
results_no_reg, results_reg = {}, {}
es = EarlyStopping(patience=5, restore_best_weights=True)

for init_name, init in initializers.items():
    for opt_name, opt in optimizers.items():
        label = f"{init_name} + {opt_name}"

        # Without regularization
        model = create_model(init, opt(), use_regularization=False)
        history = model.fit(X_train, y_train, epochs=50, batch_size=16,
                            validation_split=0.2, verbose=0, callbacks=[es])
        _, acc = model.evaluate(X_test, y_test, verbose=0)
        results_no_reg[label] = acc

        # With regularization (Dropout + EarlyStopping)
        model = create_model(init, opt(), use_regularization=True)
        history = model.fit(X_train, y_train, epochs=50, batch_size=16,
                            validation_split=0.2, verbose=0, callbacks=[es])
        _, acc = model.evaluate(X_test, y_test, verbose=0)
        results_reg[label] = acc


# Plot comparison
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
plt.barh(list(results_no_reg.keys()), list(results_no_reg.values()), color="skyblue", edgecolor="black")
plt.title("Test Accuracy (Without Regularization)")
plt.xlabel("Accuracy")

plt.subplot(1,2,2)
plt.barh(list(results_reg.keys()), list(results_reg.values()), color="lightgreen", edgecolor="black")
plt.title("Test Accuracy (With Regularization: Dropout + EarlyStopping)")
plt.xlabel("Accuracy")

plt.tight_layout()
plt.show()

#XOR Back Propagation

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# XOR dataset
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float32)
y_xor = np.array([0,1,1,0], dtype=np.int64)

X_t = torch.tensor(X_xor)
y_t = torch.tensor(y_xor)

class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.Tanh(),
            nn.Linear(8, 2)   # 2 outputs (classes)
        )
    def forward(self, x):
        return self.net(x)

model = XORNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

for epoch in range(500):
    optimizer.zero_grad()
    logits = model(X_t)
    loss = criterion(logits, y_t)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    preds = model(X_t).argmax(dim=1).numpy()

print("XOR predictions:", preds, "targets:", y_xor)

#Computational graph

import tensorflow as tf

x = tf.Variable(3.0)
y = tf.Variable(0.5)

with tf.GradientTape() as tape:
    f = x**2 * y + tf.sin(y)

grads = tape.gradient(f, [x, y])
print("f =", f.numpy(), " df/dx =", grads[0].numpy(), " df/dy =", grads[1].numpy())

#Neural Netwroks using keras

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

X, y = make_moons(n_samples=1000, noise=0.2, random_state=1)
X = StandardScaler().fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25)

model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(2,)),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, verbose=0)

print("Final validation accuracy:", history.history['val_accuracy'][-1])
