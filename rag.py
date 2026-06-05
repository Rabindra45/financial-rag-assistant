import os
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai

load_dotenv()

# Gemini client
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def get_answer(question, index, chunks, top_k=3):

    try:
        # Step 1: embedding
        q_emb = model.encode([question])
        q_emb = np.array(q_emb).astype("float32")

        # Step 2: search
        distances, indices = index.search(q_emb, top_k)

        context = ""
        pages = set()

        for i in indices[0]:
            if i < len(chunks):
                context += f"\nPAGE {chunks[i]['page']}:\n{chunks[i]['text']}\n"
                pages.add(chunks[i]["page"])

        # Step 3: prompt
        prompt = f"""
You are a financial report assistant.

Answer ONLY using the context.

If not found, say "Information not found in report".

Context:
{context}

Question:
{question}

Give a short clear answer with page reference.
"""

        # Step 4: Gemini call (SAFE)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text, list(pages)

    except Exception as e:
        return f"Error: {str(e)}", []