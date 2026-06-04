import streamlit as st
import os
import tempfile

from utils import extract_text, chunk_text
from vector_store import VectorStore
from llm import LLMHandler
from config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K

st.set_page_config(page_title="PDF QA RAG", layout="wide")

st.title("PDF Question Answering (RAG)")

# ---- Sidebar ----
st.sidebar.header(" Settings")

provider = st.sidebar.selectbox(
    "Choose Model",
    ["gemini","local"]
)

api_key = None
if provider in ["gemini"]:
    api_key = st.sidebar.text_input("Enter API Key", type="password")

# ---- Upload PDF ----
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    st.info("Processing PDF...")

    text = extract_text(file_path)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    vs = VectorStore()
    vs.add_documents(chunks)

    st.session_state.vector_store = vs

    st.success("PDF processed ")

# ---- Ask Question ----
if st.session_state.vector_store:
    question = st.text_input("Ask a question about the PDF:")

    if st.button("Get Answer"):
        vs = st.session_state.vector_store

        retrieved_chunks = vs.search(question, TOP_K)
        context = "\n\n".join(retrieved_chunks)

        prompt = f"""
        You are a helpful assistant.
        Answer the question using ONLY the provided context.
        Give a clear and direct answer.

        Context:
        {context}

        Question: {question}

        Answer:
        """

        llm = LLMHandler(provider=provider, api_key=api_key)

        with st.spinner("Thinking..."):
            answer = llm.generate(prompt)

        st.subheader(" Answer")
        st.write(answer)

        with st.expander(" Retrieved Context"):
            for i, chunk in enumerate(retrieved_chunks):
                st.write(f"Chunk {i+1}:")
                st.write(chunk)