# EXPERIMENT 1: Handwritten digit recognition using ANN
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Step 1: Load MNIST and scale pixels from 0-255 to 0-1
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0

# Step 2: Build the ANN (image -> flat list -> 2 hidden layers -> 10 digits)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')])

# Step 3: Compile and train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=5, batch_size=32,
                    validation_split=0.1)

# Step 4: Test the model
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")

# Step 5: Predict 10 RANDOM digits (different every time you run)
picks = random.sample(range(len(X_test)), 10)
guesses = np.argmax(model.predict(X_test[picks], verbose=0), axis=1)
plt.figure(figsize=(12, 5))
for k, i in enumerate(picks):
    plt.subplot(2, 5, k + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.axis('off')
    right = guesses[k] == y_test[i]
    plt.title(f"Predicted: {guesses[k]}\nActual: {y_test[i]}",
              color='green' if right else 'red')   # green = correct, red = wrong
plt.show()

# Step 6: Plot training vs validation accuracy
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.legend()
plt.title("ANN Accuracy")
plt.show()
