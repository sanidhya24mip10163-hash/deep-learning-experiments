# EXPERIMENT 5: Effect of hidden layers and hyperparameters on ANN performance
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load, split, scale
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 2: Five setups - each changes layers, neurons, learning rate, batch size, epochs or dropout
configs = [
    {'name': 'Small (1 layer, 16)',   'layers': [16],         'lr': 0.001,  'batch': 32,  'epochs': 30,  'dropout': 0},
    {'name': 'Deeper (3 layers)',     'layers': [64, 32, 16], 'lr': 0.001,  'batch': 32,  'epochs': 30,  'dropout': 0},
    {'name': 'Tiny + slow',           'layers': [2],          'lr': 0.0001, 'batch': 256, 'epochs': 10,  'dropout': 0},
    {'name': 'Large, no dropout',     'layers': [128, 64],    'lr': 0.001,  'batch': 16,  'epochs': 100, 'dropout': 0},
    {'name': 'Large + dropout 0.3',   'layers': [128, 64],    'lr': 0.001,  'batch': 16,  'epochs': 100, 'dropout': 0.3}]
colors = ['blue', 'green', 'orange', 'red', 'purple']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))   # left: accuracy, right: loss

# Step 3: Train each setup
for c, color in zip(configs, colors):
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(30,))])
    for n in c['layers']:
        model.add(tf.keras.layers.Dense(n, activation='relu'))
        if c['dropout'] > 0:                      # dropout = randomly switch off neurons
            model.add(tf.keras.layers.Dropout(c['dropout']))
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=c['lr']),
                  loss='binary_crossentropy', metrics=['accuracy'])
    h = model.fit(X_train, y_train, epochs=c['epochs'], batch_size=c['batch'],
                  validation_split=0.2, verbose=0).history
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)

    # Step 4: Decide underfitting / overfitting from the final numbers
    train, val = h['accuracy'][-1], h['val_accuracy'][-1]
    if train < 0.93:
        verdict = "UNDERFITTING (low accuracy even on training data)"
    elif train - val > 0.02 or h['val_loss'][-1] > 1.2 * min(h['val_loss']):
        verdict = "OVERFITTING (validation worse than training)"
    else:
        verdict = "GOOD FIT"
    print(f"{c['name']:22s} Train {train:.3f} | Val {val:.3f} | Test {test_acc:.3f} -> {verdict}")

    # Step 5: Solid line = training, dashed line = validation
    for k, m in enumerate(['accuracy', 'loss']):
        ax[k].plot(h[m], color=color, label=c['name'] + ' Train')
        ax[k].plot(h['val_' + m], '--', color=color, label=c['name'] + ' Val')

ax[0].set_title("Accuracy Curves")
ax[1].set_title("Loss Curves")
for a in ax:
    a.set_xlabel("Epoch")
    a.legend(fontsize=6)
plt.tight_layout()
plt.show()
