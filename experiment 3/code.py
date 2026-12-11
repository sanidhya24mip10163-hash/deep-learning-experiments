# EXPERIMENT 3: House price prediction using ANN
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Step 1: Load data (8 features per house, price in $100,000s)
X, y = fetch_california_housing(return_X_y=True)

# Step 2: Split, then scale features to similar ranges
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 3: Build the ANN (1 output: the price)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)])

# Step 4: Compile and train (regression uses MSE loss)
model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train, y_train, epochs=20, batch_size=32,
                    validation_split=0.1)

# Step 5: Test the model
pred = model.predict(X_test, verbose=0).flatten()
print("MAE :", mean_absolute_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
for a, p in zip(y_test[:5], pred[:5]):
    print(f"Actual: ${a * 100000:,.0f} | Predicted: ${p * 100000:,.0f}")

# Step 6: Plot actual vs predicted prices
plt.scatter(y_test, pred, alpha=0.4)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Step 7: Plot training vs validation loss
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.legend()
plt.title("ANN Loss")
plt.show()
