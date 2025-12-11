import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CSV_FILE = os.path.join(DATA_DIR, "sentiment_sample.csv")

def generate_sample():
    if os.path.exists(CSV_FILE):
        return pd.read_csv(CSV_FILE)
    
    data = [
        ("Amazing product! Works perfectly.", 1),
        ("Totally useless, very low quality.", 0),
        ("Exceeded expectations, would buy again.", 1),
        ("Disappointed, broke after one use.", 0),
        ("Great value for money!", 1),
        ("Worst product I have ever bought.", 0),
        ("Pretty decent, satisfied.", 1),
        ("Stopped working within a week.", 0)
    ]
    
    df = pd.DataFrame(data, columns=["text", "label"])
    df.to_csv(CSV_FILE, index=False)
    return df

def main():
    df = generate_sample()
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_tr, y_train)

    preds = clf.predict(X_te)
    print(classification_report(y_test, preds))

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf.joblib"))
    joblib.dump(clf, os.path.join(MODEL_DIR, "logreg.joblib"))

    print("Saved models to /models")

if __name__ == "__main__":
    main()