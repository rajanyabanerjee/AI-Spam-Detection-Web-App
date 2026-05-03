import streamlit as st
import pickle
import string
from nltk.corpus import stopwords

# Load model
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.title("📩 AI Spam Detection System")

st.sidebar.title("About")
st.sidebar.write(
    "This is an AI-based Spam Detection Web App built using NLP techniques. "
    "It uses TF-IDF for text vectorization and Naive Bayes for classification."
)
# Clean function
def clean_txt(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    words = text.split()
    words = [word for word in words if word not in stopwords.words("english")]
    return " ".join(words)

# Input
msg = st.text_area("Enter your message here")

# Button
if st.button("Check Message"):
    if msg.strip() == "":
        st.warning("Please enter a message")
    else:
        cleaned = clean_txt(msg)
        vector = tfidf.transform([cleaned])
        pred = model.predict(vector)[0]
        proba = model.predict_proba(vector)[0]

        if pred == 1:
            st.error(f"🚨 SPAM ❌ ({proba[1]*100:.2f}% confidence)")
        else:
            st.success(f"✅ NOT SPAM ({proba[0]*100:.2f}% confidence)")