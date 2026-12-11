# Experiment 5: Effect of Hidden Layers and Hyperparameters on Model Performance

## 1. Aim
To study how different neural network architectures and hyperparameter settings affect model performance.

## 2. Dataset
**Wisconsin Breast Cancer Dataset**

- Source: Scikit-learn
- Total samples: 569
- Input features: 30 numerical features
- Classes: Benign and Malignant
- Data type: Numerical diagnostic measurements

## 3. Technologies Used
- Python
- TensorFlow / Keras
- Scikit-learn
- Matplotlib

## 4. Requirements
- Python 3.10 or compatible version
- pip package manager
- VS Code or any Python IDE

## 5. Installation

Install the required libraries using:

```bash
pip install tensorflow scikit-learn matplotlib
```

## 6. How to Run

**Step 1:** Open the experiment folder in VS Code.

**Step 2:** Open the terminal.

**Step 3:** Install all required libraries.

**Step 4:** Run the Python file:

```bash
python experiment5.py
```

**Step 5:** Wait for all five model configurations to complete training and evaluation.

## 7. Implementation Details

1. Load the Wisconsin Breast Cancer dataset.
2. Divide the dataset into training and testing sets.
3. Standardize the input features using StandardScaler.
4. Define five different neural network configurations.
5. Train each configuration using different combinations of hidden layers, neurons, learning rates, batch sizes, epochs, and dropout values.
6. Evaluate each configuration using training, validation, and testing accuracy.
7. Identify underfitting, overfitting, and good-fit conditions based on the training and validation results.
8. Generate accuracy curves comparing training and validation performance.
9. Generate loss curves to analyze model learning behavior.

## 8. Expected Output

- Training accuracy for five configurations.
- Validation accuracy for five configurations.
- Testing accuracy for five configurations.
- Underfitting, overfitting, or good-fit evaluation.
- Accuracy comparison graph.
- Training and validation loss graph.

## 9. Sample Report

Refer to the Sample_Report.pdf file for the experiment's aim, dataset, implementation, output, and results.
