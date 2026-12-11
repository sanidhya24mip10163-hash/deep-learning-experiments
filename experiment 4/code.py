# EXPERIMENT 4: Multiclass flower classification using ANN
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# Step 1: Load Iris (4 measurements per flower, 3 species)
iris = load_iris()
names = iris.target_names
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)

# Step 2: Scale the measurements, one-hot encode labels (1 -> [0, 1, 0])
scaler = StandardScaler().fit(X_train)
y_train_hot = tf.keras.utils.to_categorical(y_train, num_classes=3)

# Step 3: Build the ANN (3 outputs = probability of each species)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')])

# Step 4: Compile and train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(scaler.transform(X_train), y_train_hot, epochs=50, batch_size=16,
          validation_split=0.1, verbose=0)

# Step 5: Test the model
probs = model.predict(scaler.transform(X_test), verbose=0)
pred = np.argmax(probs, axis=1)
print(f"Test Accuracy: {(pred == y_test).mean() * 100:.2f}%")
print(classification_report(y_test, pred, target_names=names))

# Step 6: Pick a random flower and DRAW it from its 4 measurements
i = np.random.randint(len(X_test))
sepal_len, sepal_wid, petal_len, petal_wid = X_test[i]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for angle in (0, 60, 120):          # 3 long ellipses crossing = 6 petals
    ax[0].add_patch(Ellipse((0, 0), petal_wid * 0.3, petal_len * 0.28,
                            angle=angle, color=['pink', 'purple', 'royalblue'][pred[i]]))
ax[0].set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
ax[0].axis('off')
ax[0].set_title(f"Petal {petal_len}x{petal_wid} cm, Sepal {sepal_len}x{sepal_wid} cm", fontsize=9)

# Step 7: Show how confident the ANN is about each species
ax[1].bar(names, probs[i] * 100, color=['pink', 'purple', 'royalblue'])
ax[1].set_ylim(0, 100)
ax[1].set_ylabel("Confidence (%)")
fig.suptitle(f"Predicted: {names[pred[i]]}  |  Actual: {names[y_test[i]]}", fontsize=13, y=1.02)
plt.show()
