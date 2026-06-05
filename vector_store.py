import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(pages):
    chunks = []

    for p in pages:
        text = " ".join(p["text"].split())

        # simple split
        for i in range(0, len(text), 800):
            chunks.append({
                "text": text[i:i+800],
                "page": p["page"]
            })

    return chunks


def create_vector_store(chunks):
    texts = [c["text"] for c in chunks]

    embeddings = model.encode(texts)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks