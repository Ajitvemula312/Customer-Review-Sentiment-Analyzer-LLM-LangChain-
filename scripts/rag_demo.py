import os
import chromadb
import pandas as pd
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
DB_DIR = os.path.join(ROOT, "chroma_db")

os.makedirs(DB_DIR, exist_ok=True)

CSV_FILE = os.path.join(DATA_DIR, "sentiment_sample.csv")

def load_data():
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError("Run train_baseline.py first to generate dataset.")
    return pd.read_csv(CSV_FILE)

def build_chroma(df):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(df["text"].tolist(), show_progress_bar=True)

    client = chromadb.Client(Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=DB_DIR
    ))

    try:
        client.delete_collection("reviews")
    except:
        pass

    collection = client.create_collection("reviews")

    collection.add(
        ids=[str(i) for i in range(len(df))],
        documents=df["text"].tolist(),
        embeddings=embeddings.tolist(),
        metadatas=[{"label": int(x)} for x in df["label"].tolist()]
    )

    client.persist()
    return collection

def explain(query, collection):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    q_emb = embedder.encode([query])[0]

    results = collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=3
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    print("\nQuery:", query)
    
    labels = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        print(f"\nResult {i}:")
        print("Text:", doc)
        print("Label:", meta["label"])
        labels.append(meta["label"])

    pred = int(round(sum(labels) / len(labels)))
    print("\nExplainable Sentiment Prediction:", pred)

def main():
    df = load_data()
    collection = build_chroma(df)

    print("ChromaDB ready. Type a review below.")

    while True:
        q = input("\nEnter review (or 'exit'): ")
        if q.lower() == "exit":
            break
        explain(q, collection)

if __name__ == "__main__":
    main()