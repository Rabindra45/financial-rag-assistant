# 📊 Financial RAG Assistant

A Retrieval-Augmented Generation (RAG) system that allows users to upload financial PDF reports and ask questions using AI.  
The system extracts data from PDFs, converts it into embeddings, and retrieves relevant information to generate answers using Google Gemini AI.

---

## 🚀 Features

- Upload financial PDF reports
- Extract text from PDF documents
- Split text into meaningful chunks
- Convert text into embeddings using Sentence Transformers
- Store and search embeddings using FAISS vector database
- Retrieve relevant information using semantic search
- Answer questions using Google Gemini AI
- Show source page references

---

## 🛠️ Tech Stack

- Python
- Streamlit
- FAISS
- Sentence Transformers
- Google Gemini API
- PyMuPDF / pdfplumber
- NumPy

---

## 📂 Project Structure

- app.py → Streamlit UI
- pdf_loader.py → PDF text extraction
- vector_store.py → Chunking + embeddings
- rag.py → AI + retrieval logic
- requirements.txt → dependencies

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python -m streamlit run app.py