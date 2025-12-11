import os
import joblib
import pandas as pd
from sklearn.metrics import classification_report

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")

df = pd.read_csv(os.path.join(DATA_DIR, "sentiment_sample.csv"))

vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf.joblib"))
clf = joblib.load(os.path.join(MODEL_DIR, "logreg.joblib"))

X = vectorizer.transform(df["text"])
preds = clf.predict(X)

print(classification_report(df["label"], preds))