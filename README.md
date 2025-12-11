# Customer-Review-Sentiment-Analyzer-LLM-LangChain-
Built an LLM-powered sentiment analysis pipeline and benchmarked it against classical ML models.

# Sentiment Analyzer (Classical + RAG explainability)
- **Classical ML model** → TF-IDF + Logistic Regression  
- **ChromaDB semantic retrieval** → for explainable predictions  
- **LLM-ready code** (Ollama / OpenAI optional)  
- Modular scripts:
  - `train_baseline.py` → trains classical ML model  
  - `rag_demo.py` → retrieval-based explainability  
  - `evaluate.py` → evaluates the baseline model  


---

## 🚀 Features

✓ Auto-generates dataset (no external files needed)  
✓ TF-IDF vectorization  
✓ Logistic regression classifier  
✓ Sentence-transformers embeddings  
✓ ChromaDB vector store  
✓ Interactive RAG retrieval for explainability  
✓ Modular & production-ready code structure  

---

## 📦 Setup

```bash
cd sentiment-rag
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# .\venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

---

## 🧠 Train Baseline Model

```bash
python scripts/train_baseline.py
```

This will create:

- `models/tfidf.joblib`
- `models/logreg.joblib`
- `data/sentiment_sample.csv`

---

## 🔍 Evaluate Model

```bash
python scripts/evaluate.py
```

---

## 🤖 Run Explainability (RAG)

```bash
python scripts/rag_demo.py
```

Example input:

```
This product is amazing!
```

Output includes:

- Top 3 semantically similar reviews  
- Their labels  
- An explainable sentiment prediction  

---

## 📚 Tech Stack

- Python  
- Scikit-learn  
- Pandas  
- Sentence-Transformers  
- ChromaDB  
- LangChain (optional for LLM)  

---

## 🛠 Future Enhancements

- Add LLaMA 3 via Ollama for natural language explanations  
- Add Streamlit UI  
- Replace logistic regression with transformer fine-tuning  
- Deploy via FastAPI  
