import streamlit as st
import os

from pdf_loader import extract_text_from_pdf
from vector_store import chunk_text, create_vector_store
from rag import get_answer

st.set_page_config(page_title="Financial RAG Assistant")

st.title("📊 Financial RAG Assistant")

# =========================
# SESSION STATE INIT
# =========================
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "pages_found" not in st.session_state:
    st.session_state.pages_found = []

# =========================
# PDF UPLOAD SECTION
# =========================
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file is not None:

    try:
        os.makedirs("uploads", exist_ok=True)

        file_path = os.path.join("uploads", uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        st.success("PDF uploaded!")

        with st.spinner("Processing PDF..."):

            # Extract text
            pages = extract_text_from_pdf(file_path)

            st.write("TOTAL PAGES:", len(pages))

            # Preview first 3 pages
            for page in pages[:3]:
                st.write(f"PAGE {page['page']} | Characters: {len(page['text'])}")
                st.text(page["text"][:300])

            # Chunk + vector store
            chunks_data = chunk_text(pages)
            index, chunks_data = create_vector_store(chunks_data)

            # Save in session
            st.session_state.index = index
            st.session_state.chunks = chunks_data

        st.success("Ready to ask questions!")

    except Exception as e:
        st.error(f"PDF processing error: {str(e)}")

# =========================
# QUESTION ANSWERING SECTION
# =========================
if st.session_state.index is not None:

    st.subheader("Ask a Question")

    question = st.text_input("Type your question here")

    if question:

        with st.spinner("Searching answer..."):

            try:
                answer, pages_found = get_answer(
                    question,
                    st.session_state.index,
                    st.session_state.chunks
                )

                st.subheader("Answer")
                st.write(answer)

                st.subheader("Source Pages")
                st.write(", ".join([f"Page {p}" for p in pages_found]))

            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")