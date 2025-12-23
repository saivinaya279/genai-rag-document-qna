from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# ---------- CREATE FASTAPI APP ----------
app = FastAPI(
    title="GenAI RAG Document Q&A API",
    description="Ask questions on documents using RAG",
    version="1.0"
)

# ---------- LOAD EMBEDDING MODEL ----------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------- LOAD LLM ----------
qa_model = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

# ---------- LOAD DOCUMENT ----------
with open("sample_docs/finance.txt", "r") as f:
    text = f.read()

sentences = [s.strip() for s in text.split(".") if s.strip()]

# ---------- CREATE EMBEDDINGS ----------
embeddings = embed_model.encode(
    sentences,
    convert_to_numpy=True
).astype("float32")

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# ---------- REQUEST FORMAT ----------
class QuestionRequest(BaseModel):
    question: str

# ---------- API ENDPOINT ----------
@app.post("/ask")
def ask_question(request: QuestionRequest):
    query_embedding = embed_model.encode(
        [request.question],
        convert_to_numpy=True
    ).astype("float32")

    D, I = index.search(query_embedding, k=2)

    context = " ".join([sentences[i] for i in I[0]])

    result = qa_model(
        question=request.question,
        context=context
    )

    return {
        "question": request.question,
        "answer": result["answer"],
        "context_used": context
    }
