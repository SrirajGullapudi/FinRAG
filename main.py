from fastapi import FastAPI, File, UploadFile
from rag_system import extract_text_from_pdf, chunk_text, generate_embeddings, create_faiss_index, process_query
from agent import process_query_with_llama_groq
import io

app = FastAPI(title="Sarvam RAG System")

# Store app data in memory
app.state.chunks = []
app.state.index = None

@app.get("/")
def read_root():
    return {"message": "Welcome to the Sarvam RAG System API!"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    pdf_content = await file.read()
    pdf_text = extract_text_from_pdf(io.BytesIO(pdf_content))
    chunks = chunk_text(pdf_text)
    app.state.chunks.extend(chunks)
    return {"message": f"File '{file.filename}' processed successfully", "chunks_count": len(chunks)}

@app.post("/generate_index")
def generate_index():
    embeddings = generate_embeddings(app.state.chunks)
    app.state.index = create_faiss_index(embeddings)
    return {"message": "FAISS index created successfully", "chunks_count": len(app.state.chunks)}

@app.post("/query")
def query_rag_system(query: str, history: list = None):
    response = process_query_with_llama_groq(app.state.index, query, app.state.chunks, history)
    return {"query": query, "response": response}
