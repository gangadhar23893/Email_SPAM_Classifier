<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/NLTK-Text%20Processing-green?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Gensim-Topic%20Modeling-orange?logo=gensim&logoColor=white">
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-lightgrey?logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-blueviolet?logo=pandas&logoColor=white">
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-yellow?logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/pickle-Serialization-critical?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit&logoColor=white">
</p>



# 📧 Email SPAM Classifier

A **Machine Learning web app** that classifies emails as **Spam** or **Not Spam** using **Python, NLP, and Streamlit**.  
This project demonstrates the full workflow: **data cleaning → text preprocessing → feature extraction (TF-IDF) → model training → deployment**.

---

## 🚀 Features
- **NLP Preprocessing:** Tokenization, stop-word removal, lemmatization.
- **Feature Engineering:** TF-IDF vectorization with 3,000 max features.
- **Machine Learning Model:** Trained with scikit-learn (e.g., Logistic Regression / Naive Bayes).
- **Interactive Web App:** Built using Streamlit for real-time email classification.

---

## 🏗️ Project Workflow

### 1️⃣ Data Collection
- SPAM email classifier dataset.
- Each email labeled as `spam` (1) or `ham` (0).
- url : https://www.kaggle.com/datasets/purusinghvi/email-spam-classification-dataset

### 2️⃣ Text Preprocessing
- Implemented a custom **`TextPreprocessor`** class:
  - Tokenization with NLTK.
  - Stopword removal.
  - Lower-casing & punctuation removal.
  - Lemmatization.
- Saved the preprocessor as `test_preprocessor.pkl`.

### 3️⃣ Feature Extraction
- **TF-IDF Vectorizer** (`TfidfVectorizer`) to convert text into numerical vectors.
- Vectorizer saved as `tfidf_vectorizer1.pkl` to ensure the same vocabulary is used in production.

### 4️⃣ Model Training
- Tested multiple ML algorithms (Logistic Regression, Naive Bayes, etc.).
- Selected the best model based on accuracy/F1 score.
- Final model saved as `best_model.pkl`.

### 5️⃣ Deployment
- **Streamlit** web app created in `app.py`.
- Loads the three saved objects:
  - `best_model.pkl`
  - `test_preprocessor.pkl`
  - `tfidf_vectorizer1.pkl`
- Provides a simple UI to input email text and view prediction.
