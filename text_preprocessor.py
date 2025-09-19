import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

class TextPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [self._preprocess(text) for text in X]

    def _preprocess(self, text):
        tokens = nltk.word_tokenize(text)
        tokens = [x for x in tokens if x not in self.stop_words]
        tokens = [re.sub(r"[^a-zA-Z0-9]", "", x.lower()) for x in tokens]
        tokens = [x for x in tokens if x.isalnum()]
        tokens = [self.lemmatizer.lemmatize(x) for x in tokens]
        return tokens
