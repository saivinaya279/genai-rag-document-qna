from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("sample_docs/finance.txt", "r") as f:
    text = f.read()

# 🚨 SAFETY CHECK
if not text.strip():
    raise ValueError("finance.txt is empty or not read correctly")

sentences = [s.strip() for s in text.split(".") if s.strip()]
print("Sentences:", sentences)

embeddings = model.encode(
    sentences,
    convert_to_numpy=True
).astype("float32")

print("Document embeddings shape:", embeddings.shape)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("✅ Embeddings stored successfully in FAISS")

query = "What are equity funds?"
query_embedding = model.encode(
    [query],
    convert_to_numpy=True
).astype("float32")

D, I = index.search(query_embedding, k=2)

print("\n🔍 Retrieved Context:")
for idx in I[0]:
    print("-", sentences[idx])
# ---------- STEP 6: LLM GENERATION (HuggingFace) ----------
from transformers import pipeline

qa_model = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

context = " ".join([sentences[i] for i in I[0]])

result = qa_model(
    question=query,
    context=context
)

print("\n🤖 Final Answer:")
print(result["answer"])
