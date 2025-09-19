import streamlit as st
import string
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer
from text_preprocessor import TextPreprocessor

ps = PorterStemmer()
tfidf = TfidfVectorizer(max_features=3000)

#header of the web app
st.title("Email SPAM Classifier")

#loading the saved model
with open('saved_pkl_files/best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('saved_pkl_files/test_preprocessor.pkl', 'rb') as f:
    pre_processor = pickle.load(f)
with open('saved_pkl_files/tfidf_vectorizer1.pkl', 'rb') as f:
    tfidf = pickle.load(f)

#creating a text area for user input

input_email = st.text_area("Enter the email to be classified")

if st.button('Predict'):

    # 1. preprocess
    #transformed_email = pre_processor(input_email)
    transformed_email = pre_processor.transform([input_email])[0]

    # 2. vectorize
    #vector_input = tfidf.transform([transformed_email])
    vector_input = tfidf.transform([" ".join(transformed_email)])
    # 3. predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")

