"""
AI Spam Detection Web App

This project detects whether a message is Spam or Not Spam
using Machine Learning and NLP techniques.

It uses TF-IDF for feature extraction and Naive Bayes for classification.
The model is deployed using Streamlit for real-time predictions.

Built as a practical implementation of text classification concepts.
"""

# MODULE IMPORTS

import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, f1_score
import matplotlib.pyplot as plt
import random as rand
import pickle
# HELPER FUNCTIONS FOR FORMATTING

def section(title):
    print("\n" + "=" * 80)
    print(title.upper())
    print("=" * 80 + "\n")

def sub(title):
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80 + "\n")

# BEGIN PROJECT

section("SMS Spam Classification Model")

# DATA LOADING

section("Loading Dataset")

try:
    df = pd.read_csv("SMSSpamCollection.txt", sep="\t", header=None)
    df.columns = ["label", "message"]
    print("Dataset loaded successfully.")
    print(f"Total messages: {len(df)}")
    print(f"Dataset shape: {df.shape}")
except:
    print("FAILED TO LOAD DATASET!")
    exit()

# BASIC DATA ANALYSIS

section("Basic Data Analysis")

sub("Dataset Information")
print(df.info())

sub("First Five Rows")
print(df.head())

sub("Class Distribution")
print(df["label"].value_counts())

content = dict(df["label"].value_counts())
print(f"\nPercentage of HAM messages: {(content['ham']/len(df))*100:.2f}%")
print(f"Percentage of SPAM messages: {(content['spam']/len(df))*100:.2f}%")

# NULL VALUE CHECK

sub("Checking for Missing Values")

missing = df.isnull().sum()

if missing.sum() == 0:
    print("No NULL values found.")
else:
    print("Missing values detected. Dropping rows.")
    df = df.dropna()

# TEXT PREPROCESSING

section("Text Preprocessing")

# nltk.download("stopwords")  #NOTE used once for downloading the stopwods

stop_words = set(stopwords.words("english"))

def clean_txt(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation and not char.isdigit())
    
    text = " ".join(word for word in text.split() if word not in stop_words)
    return text

print("Cleaning text data (lowercase, punctuation removal, stopword removal)...")

df["cleaned_message"] = [clean_txt(msg) for msg in df["message"]]# calls the function inside where msg  is looped on every row and then converted into list 

df = df.drop("message", axis=1)

sub("Cleaned Text Sample")
print(df.head())

# LABEL ENCODING

section("Encoding Class Labels")

le = LabelEncoder()
df["label_encoded"] = le.fit_transform(df["label"])
df = df.drop("label", axis=1)

print("Label Encoding Mapping:")
for i, cls in enumerate(le.classes_):
    print(f"  {i} -> {cls}")

# splitting of data

section("Train-Test-Split")

X = df["cleaned_message"]
y = df["label_encoded"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train_text)} (80%)")
print(f"Testing samples: {len(X_test_text)} (20%)")

# TF-IDF VECTORIZATION

section("TF-IDF Vectorization")

tfidf = TfidfVectorizer()

X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)

print("TF-IDF transformation completed.")
print(f"Training TF-IDF shape: {X_train.shape}")
print(f"Testing TF-IDF shape: {X_test.shape}")

# MODEL TRAINING

section("Model Training")

model = MultinomialNB()
model.fit(X_train, y_train)

print("Multinomial Naive Bayes model trained successfully.")

# model testing and sample predictions

section("Sample Predictions")

y_pred = model.predict(X_test)

sample_indices = rand.sample(range(len(y_test)), 5)

for i in sample_indices:
    print("Message:")
    print(X_test_text.iloc[i])
    print(f"Actual Label   : {'SPAM' if y_test.iloc[i] == 1 else 'HAM'}")
    print(f"Predicted Label: {'SPAM' if y_pred[i] == 1 else 'HAM'}")
    print("-" * 80)

# MODEL EVALUATION

section("Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy Score : {accuracy:.4f}")
print(f"Precision Score: {precision:.4f}")
print(f"F1 Score       : {f1:.4f}")

# DATA VISUALIZATION

section("Data Visualization")

# Class Distribution Plot
sub("Class Distribution Plot")

plt.figure(figsize=(6, 5))
plt.bar(content.keys(), content.values())
plt.title("Ham vs Spam Message Distribution")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=300)
plt.close()

print("Class distribution plot saved as 'class_distribution.png'")

# Top Spam Words Plot
sub("Top Spam Indicator Words")

feature_names = tfidf.get_feature_names_out()
spam_word_prob = model.feature_log_prob_[1]

spam_words_df = pd.DataFrame({"word": feature_names,"score": spam_word_prob})

top_spam_words = spam_words_df.sort_values("score", ascending=False).head(10)

plt.figure(figsize=(8, 5))
plt.barh(top_spam_words["word"], top_spam_words["score"])
plt.title("Top Spam Indicator Words (TF-IDF + Naive Bayes)")
plt.xlabel("Log Probability")
plt.ylabel("Words")
plt.tight_layout()
plt.savefig("results/top_spam_words.png", dpi=300)
plt.close()

print("Top spam words plot saved as 'top_spam_words.png'")

# MODEL SUMMARY

section("Model Summary")

print("Model Type           : Multinomial Naive Bayes")
print(f"Vectorization Method : TF-IDF")
print(f"Total Features Used  : {X_train.shape[1]}")
print(f"Test Accuracy        : {accuracy:.4f}")
print(f"Test Precision       : {precision:.4f}")
print(f"Test F1 Score        : {f1:.4f}")

section("Model Training Complete")
# USER INPUT PREDICTION
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully!")

section("User Input Prediction")

while True:
    user_msg = input("\nEnter a message (or type 'exit' to quit): ")

    if user_msg.lower() == "exit":
        print("Exiting program...")
        break

    # Clean the input (same as training)
    cleaned = clean_txt(user_msg)

    print("Cleaned input:", cleaned) 

    # Convert to TF-IDF
    vector = tfidf.transform([cleaned])

    # Predict
    pred = model.predict(vector)[0]

    print("\nPrediction:")
    if pred == 1:
        print("SPAM ❌")
    else:
        print("NOT SPAM ✅")

    print("-" * 80)
    