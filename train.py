import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from model_utils import clean_text

train_df = pd.read_csv("dataset/twitter_training.csv", header=None)
val_df = pd.read_csv("dataset/twitter_validation.csv", header=None)

train_df.columns = ["id", "topic", "sentiment", "text"]
val_df.columns = ["id", "topic", "sentiment", "text"]

train_df.dropna(subset=["text"], inplace=True)
val_df.dropna(subset=["text"], inplace=True)

train_df["text"] = train_df["text"].apply(clean_text)
val_df["text"] = val_df["text"].apply(clean_text)

tfidf = TfidfVectorizer(max_features=5000)
X_train = tfidf.fit_transform(train_df["text"])
y_train = train_df["sentiment"]


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


joblib.dump(tfidf, "model/tfidf.pkl")
joblib.dump(model, "model/sentiment_model.pkl")

print("✅ Model trained and saved successfully")
