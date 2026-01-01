import re
import joblib
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

STOPWORDS = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)

def load_model():
    vectorizer = joblib.load("model/tfidf.pkl")
    model = joblib.load("model/sentiment_model.pkl")
    return vectorizer, model

def predict_sentiment(text):
    vectorizer, model = load_model()
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    return model.predict(vector)[0]
