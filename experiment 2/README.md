# Experiment 2: SMS/Email Spam Classification Using ANN

## 1. Aim
To develop a deep learning model that identifies spam and legitimate messages, along with an additional grammar-checking feature.

## 2. Dataset
**SMS Spam Collection Dataset**

- Source: UCI Machine Learning Repository
- Data type: Text messages
- Categories: Spam and Ham
- Format: Tab-separated text dataset

## 3. Technologies Used
- Python
- TensorFlow / Keras
- Pandas
- Scikit-learn
- Matplotlib
- LanguageTool

## 4. Requirements
- Python 3.10 or compatible version
- pip package manager
- Internet connection
- VS Code or any Python IDE

## 5. Installation

Install the required libraries using:

```bash
pip install tensorflow pandas scikit-learn matplotlib language-tool-python
```

## 6. How to Run

**Step 1:** Open the experiment folder in VS Code.

**Step 2:** Open the terminal.

**Step 3:** Install all required libraries.

**Step 4:** Run the Python file:

```bash
python experiment2.py
```

**Step 5:** Wait for the dataset download and model training to complete.

**Step 6:** Enter a message when prompted to check its spam status and grammar.

**Step 7:** Type `quit` to exit the program.

## 7. Implementation Details

1. Download and extract the SMS Spam Collection dataset.
2. Divide the dataset into training and testing sets.
3. Convert text messages into numerical features using TF-IDF vectorization.
4. Build a neural network with two hidden layers containing 128 and 64 neurons.
5. Train the model using Adam optimizer and binary crossentropy loss for 5 epochs.
6. Evaluate the model using precision, recall, F1-score, and a confusion matrix.
7. Allow users to enter custom messages for spam detection.
8. Use LanguageTool to identify grammatical mistakes in entered messages.

## 8. Expected Output

- Classification report.
- Confusion matrix.
- Spam or Not Spam prediction.
- Spam probability percentage.
- Grammar-checking results.
- Detected grammatical issues, if any.

## 9. Additional Information

- An internet connection is required to download the dataset.
- An internet connection is also required for the LanguageTool grammar-checking service.

## 10. Sample Report

Refer to the Sample_Report.pdf file for the experiment's aim, dataset, implementation, output, and results.
