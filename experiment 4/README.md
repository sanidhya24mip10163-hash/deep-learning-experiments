# Experiment 4: Multiclass Flower Classification Using ANN

## 1. Aim
To develop a deep learning model that classifies flowers into different species based on their physical measurements.

## 2. Dataset
**Iris Flower Dataset**

- Source: Scikit-learn
- Total samples: 150
- Input features: 4
- Classes: Setosa, Versicolor, Virginica
- Features: Sepal length, sepal width, petal length, petal width

## 3. Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Matplotlib

## 4. Requirements
- Python 3.10 or compatible version
- pip package manager
- VS Code or any Python IDE

## 5. Installation

Install the required libraries using:

```bash
pip install tensorflow numpy scikit-learn matplotlib
```

## 6. How to Run

**Step 1:** Open the experiment folder in VS Code.

**Step 2:** Open the terminal.

**Step 3:** Install all required libraries.

**Step 4:** Run the Python file:

```bash
python experiment4.py
```

**Step 5:** Wait for model training and classification to complete.

## 7. Implementation Details

1. Load the Iris dataset.
2. Divide the dataset into training and testing sets using stratified sampling.
3. Standardize the input measurements using StandardScaler.
4. Convert class labels into one-hot encoded values.
5. Build a neural network with two hidden layers containing 64 and 32 neurons.
6. Train the model for 50 epochs using Adam optimizer and categorical crossentropy loss.
7. Predict flower species using test data.
8. Evaluate the model using accuracy and a classification report.
9. Select a random flower and generate a measurement-based visualization.
10. Display the prediction confidence for all three flower species.

## 8. Expected Output

- Test accuracy percentage.
- Classification report.
- Randomly selected flower visualization.
- Predicted and actual flower species.
- Species confidence percentage chart.

## 9. Sample Report

Refer to the Sample_Report.pdf file for the experiment's aim, dataset, implementation, output, and results.
