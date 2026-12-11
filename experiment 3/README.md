# Experiment 3: House Price Prediction Using ANN

## 1. Aim
To develop a deep learning model that predicts house prices using different housing-related numerical features.

## 2. Dataset
**California Housing Dataset**

- Source: Scikit-learn
- Total input features: 8
- Target: Median house value
- Data type: Numerical data
- Total samples: 20,640

## 3. Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Matplotlib

## 4. Requirements
- Python 3.10 or compatible version
- pip package manager
- Internet connection for the initial dataset download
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
python experiment3.py
```

**Step 5:** Wait for the model training and evaluation to complete.

## 7. Implementation Details

1. Load the California Housing dataset.
2. Split the dataset into training and testing sets.
3. Standardize input features using StandardScaler.
4. Build a neural network with two hidden layers containing 128 and 64 neurons.
5. Compile the model using Adam optimizer and Mean Squared Error loss.
6. Train the model for 20 epochs with a batch size of 32.
7. Generate house price predictions using test data.
8. Evaluate the model using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
9. Compare actual and predicted house prices using a scatter plot.
10. Generate training and validation loss graphs.

## 8. Expected Output

- MAE value.
- RMSE value.
- Actual and predicted prices for five test samples.
- Actual vs Predicted house prices scatter plot.
- Training vs Validation loss graph.

## 9. Sample Report

Refer to the Sample_Report.pdf file for the experiment's aim, dataset, implementation, output, and results.
