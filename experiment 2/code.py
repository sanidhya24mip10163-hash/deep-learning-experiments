# EXPERIMENT 2: SMS/Email spam classification using ANN (+ grammar check)
# Extra install needed once:  pip install language_tool_python
import zipfile, urllib.request
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import language_tool_python
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Step 1: Download and read the dataset
url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
urllib.request.urlretrieve(url, "spam.zip")
zipfile.ZipFile("spam.zip").extract("SMSSpamCollection")
df = pd.read_csv("SMSSpamCollection", sep="\t", names=["label", "message"])

# Step 2: Split data (spam = 1, ham = 0)
X_train, X_test, y_train, y_test = train_test_split(
    df.message, (df.label == "spam").astype(int),
    test_size=0.2, random_state=42, stratify=df.label)

# Step 3: Convert text to numbers (TF-IDF, top 3000 words)
vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
X_train = vectorizer.fit_transform(X_train).toarray()
X_test = vectorizer.transform(X_test).toarray()

# Step 4: Build the ANN (1 output: probability of spam)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(3000,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')])

# Step 5: Compile and train
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# Step 6: Test the model (precision, recall, accuracy + confusion matrix)
pred = (model.predict(X_test, verbose=0) > 0.5).astype(int)
print(classification_report(y_test, pred, target_names=["Ham", "Spam"]))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Ham", "Spam"])
plt.title("Confusion Matrix")
plt.show()

# Step 7: Check YOUR message -> spam or not (ANN) + grammar (LanguageTool)
grammar_tool = language_tool_python.LanguageToolPublicAPI('en-US')  # needs internet
while True:
    msg = input("\nEnter a message (or 'quit'): ")
    if msg == 'quit':
        break
    score = model.predict(vectorizer.transform([msg]).toarray(), verbose=0)[0][0]
    print("Spam check :", "SPAM" if score >= 0.5 else "NOT SPAM", f"({score * 100:.1f}% spam)")

    mistakes = grammar_tool.check(msg)
    print("Grammar    :", "CORRECT" if not mistakes else f"INCORRECT ({len(mistakes)} issue(s))")
    for m in mistakes:
        print("   -", m.message)
