import pandas as pd
import numpy as np
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt


# ---------------------------------------
# 1. Create Sample Dataset (No CSV needed)
# ---------------------------------------
data = {
    "review": [
        "I love this product",
        "This is the worst thing I bought",
        "Absolutely amazing experience",
        "Very bad quality and disappointing",
        "Excellent service and fast delivery",
        "Not worth the money",
        "Super happy with this purchase",
        "Terrible product, will not buy again",
        "Highly recommend to everyone",
        "Waste of money"
    ],
    "sentiment": [
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]
}

df = pd.DataFrame(data)

print("\nDataset Preview:")
print(df.head())


# ---------------------------------------
# 2. Text Cleaning
# ---------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    return text


df["clean_review"] = df["review"].apply(clean_text)


# ---------------------------------------
# 3. Train-Test Split
# ---------------------------------------
X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------------------------------------
# 4. TF-IDF Vectorization
# ---------------------------------------
vectorizer = TfidfVectorizer(stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ---------------------------------------
# 5. Logistic Regression Model
# ---------------------------------------
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)


# ---------------------------------------
# 6. Evaluation
# ---------------------------------------
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ---------------------------------------
# 7. Confusion Matrix
# ---------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()


# ---------------------------------------
# 8. Save Model & Vectorizer
# ---------------------------------------
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel saved successfully!")


# ---------------------------------------
# 9. Custom Prediction
# ---------------------------------------
def predict_sentiment(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)
    return prediction[0]


sample = "This product is absolutely fantastic"
print("\nCustom Review:", sample)
print("Predicted Sentiment:", predict_sentiment(sample))
