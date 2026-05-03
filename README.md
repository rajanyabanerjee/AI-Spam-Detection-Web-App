# 🚀 Smart SMS Spam Detector

An AI-powered web application that classifies SMS messages as **Spam** or **Not Spam** using Natural Language Processing (NLP).

---

## 📌 Overview

This project uses Machine Learning techniques to detect whether a message is spam or not.
It is built using **TF-IDF vectorization** and a **Naive Bayes classifier**, and deployed using **Streamlit** for real-time predictions.

---

## ✨ Features

* Real-time spam detection
* Simple and interactive web interface
* Fast and lightweight model
* Clean text preprocessing pipeline

---

## 🧠 Tech Stack

* Python
* Scikit-learn
* Pandas
* NLTK
* Streamlit

---

## ⚙️ How It Works

1. User enters a message
2. Text is cleaned (lowercase, stopwords removed)
3. Converted to numerical form using TF-IDF
4. Model predicts Spam or Not Spam

---

## 📊 Model Performance

* Accuracy: ~96%
* Precision: High
* F1 Score: Good balance

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
```

```bash
python train_model.py
```

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```
AI-Spam-Detection-WebApp/
│
├── app.py
├── train_model.py
├── model.pkl
├── vectorizer.pkl
├── SMSSpamCollection.txt
└── README.md
```

---

## 🚀 Future Improvements

* Improve UI design
* Try advanced models (LSTM, BERT)
* Deploy online

---

## 👨‍💻 Author

**Rajanna Banerjee**
