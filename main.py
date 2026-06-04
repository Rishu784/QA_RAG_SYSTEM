from fastapi import FastAPI, UploadFile, File, Form
import shutil
import os

from utils import extract_text, chunk_text
from vector_store import VectorStore
from llm import LLMHandler
from config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

db_store = {}  # filename → vector store


@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = f"{UPLOAD_DIR}/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(file_path)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    vs = VectorStore()
    vs.add_documents(chunks)

    db_store[file.filename] = vs

    return {
        "message": "PDF processed successfully",
        "chunks": len(chunks)
    }


@app.post("/ask/")
async def ask_question(
    filename: str = Form(...),
    question: str = Form(...),
    provider: str = Form("local"),
    api_key: str = Form(None)
):
    if filename not in db_store:
        return {"error": "File not found"}

    vs = db_store[filename]

    retrieved_chunks = vs.search(question, 15)
    from reranker import Reranker

    reranker = Reranker()
    retrieved_chunks = reranker.rerank(question,retrieved_chunks,top_k=5)

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
    You are an intelligent document analyst.

    Your responsibilities:
    - understand relationships between concepts
    - connect information from multiple sections
    - infer meaning intelligently
    - summarize deeply
    - answer like a human analyst

    Instructions:
    - Use the context carefully
    - Combine related information from different chunks
    - If exact answer is not directly present, infer the most likely answer
    - Explain relationships when possible
    - Do NOT say "not found" too quickly

    Context:
    {context}

    Question:
    {question}

    Detailed Answer:
    """

    llm = LLMHandler(provider=provider, api_key=api_key)
    answer = llm.generate(prompt)

    return {
        "answer": answer,
        "source_chunks": retrieved_chunks
    }