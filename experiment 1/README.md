# Experiment 1: Handwritten Digit Recognition Using ANN

## 1. Aim
To develop a deep learning model that recognizes handwritten digits from images and predicts their corresponding numerical values.

## 2. Dataset
**MNIST Handwritten Digit Dataset**

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Classes: 0–9
- Source: TensorFlow/Keras built-in dataset

## 3. Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## 4. Requirements
- Python 3.10 or compatible version
- pip package manager
- VS Code or any Python IDE

## 5. Installation

Install the required libraries using:

```bash
pip install tensorflow numpy matplotlib
```

## 6. How to Run

**Step 1:** Open the experiment folder in VS Code.

**Step 2:** Open the terminal.

**Step 3:** Install the required libraries.

**Step 4:** Run the Python file:

```bash
python experiment1.py
```

**Step 5:** Wait for the model to complete training and evaluation.

## 7. Implementation Details

1. Load the MNIST dataset.
2. Normalize image pixel values between 0 and 1.
3. Build a neural network with two hidden layers containing 128 and 64 neurons.
4. Compile the model using Adam optimizer and sparse categorical crossentropy loss.
5. Train the model for 5 epochs with a batch size of 32.
6. Evaluate the model using test data.
7. Predict 10 randomly selected handwritten digits.
8. Generate a graph comparing training and validation accuracy.

## 8. Expected Output

- Test accuracy percentage.
- Ten handwritten digit predictions with actual and predicted labels.
- Green labels for correct predictions and red labels for incorrect predictions.
- Training vs validation accuracy graph.

## 9. Sample Report

Refer to the Sample_Report.pdf file for the experiment's aim, dataset, implementation, output, and results.
