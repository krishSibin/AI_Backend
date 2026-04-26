import os
from dotenv import load_dotenv
load_dotenv()
import asyncio
import threading
import uuid
import json
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from services.parser import parse_pdf
from services.chunking import chunk_text
from services.embedding import store_documents, get_embeddings
from services.retriever import get_hybrid_retriever, rerank
from services.chat import async_stream_answer
from services.doc_detection import detect_document

from models.schemas import ChatRequest, SummarizeRequest

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

app = FastAPI()

# 🔥 CORS Middleware for Frontend Connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

executor = ThreadPoolExecutor(max_workers=4)
db_lock = threading.Lock()

# 🔥 Global state
all_docs = []
doc_status = {}  # { doc_id: { filename, status, progress, chunks } }
conversation_history = {} # { session_id: [messages] }

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
embeddings = get_embeddings()


# 🔥 Processing function
def process_document(path, filename, doc_id):
    global all_docs
    try:
        doc_status[doc_id]["status"] = "parsing"
        doc_status[doc_id]["progress"] = 20
        pages_data = parse_pdf(path)

        doc_status[doc_id]["status"] = "chunking"
        doc_status[doc_id]["progress"] = 40
        chunks = chunk_text(pages_data, filename, doc_id)
        # limit chunks (important for speed)
        docs = chunks[:30]

        doc_status[doc_id]["status"] = "embedding"
        doc_status[doc_id]["progress"] = 60

        doc_status[doc_id]["status"] = "storing"
        doc_status[doc_id]["progress"] = 80
        with db_lock:
            store_documents(docs)
            all_docs.extend(docs)

        doc_status[doc_id]["status"] = "done"
        doc_status[doc_id]["progress"] = 100
        doc_status[doc_id]["chunks"] = len(chunks)

        return docs
    except Exception as e:
        doc_status[doc_id]["status"] = "error"
        doc_status[doc_id]["error"] = str(e)
        return []


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    loop = asyncio.get_event_loop()
    response_docs = []

    for file in files:
        doc_id = str(uuid.uuid4())
        path = os.path.join(UPLOAD_DIR, file.filename)

        with open(path, "wb") as f:
            f.write(await file.read())

        doc_status[doc_id] = {
            "filename": file.filename,
            "status": "queued",
            "progress": 0,
            "chunks": 0
        }

        loop.run_in_executor(
            executor,
            process_document,
            path,
            file.filename,
            doc_id
        )
        response_docs.append({"doc_id": doc_id, "filename": file.filename})

    return {"message": "Processing started", "documents": response_docs}


@app.get("/status")
async def get_status():
    return doc_status


@app.post("/summarize")
async def summarize(request: SummarizeRequest):
    docs_to_summarize = []
    if request.doc_ids:
        docs_to_summarize = [d for d in all_docs if d.metadata.get("doc_id") in request.doc_ids]
    else:
        docs_to_summarize = all_docs

    if not docs_to_summarize:
        return {"summaries": []}

    # Group by doc_id
    grouped = {}
    for d in docs_to_summarize:
        did = d.metadata.get("doc_id")
        if did not in grouped: grouped[did] = []
        grouped[did].append(d.page_content)

    summaries = []
    for did, chunks in grouped.items():
        context = "\n".join(chunks[:10])  # Use first 10 chunks for summary
        prompt = f"Summarize this compliance document focusing on obligations and key points:\n\n{context}"
        summary_text = llm.invoke(prompt).content
        
        filename = next((d.metadata["source"] for d in all_docs if d.metadata.get("doc_id") == did), "Unknown")
        summaries.append({
            "doc_id": did,
            "filename": filename,
            "summary": summary_text,
            "chunks_analyzed": len(chunks)
        })

    return {"summaries": summaries}


@app.delete("/reset")
async def reset():
    global all_docs, doc_status
    all_docs = []
    doc_status = {}
    # Note: Vector collection persistence remains, but all_docs is cleared for this session
    return {"message": "System reset successfully"}


@app.delete("/chat/history/{session_id}")
async def clear_history(session_id: str):
    if session_id in conversation_history:
        conversation_history[session_id] = []
    return {"message": "History cleared"}


@app.post("/chat/stream")
async def chat(request: ChatRequest):
    if not all_docs:
        raise HTTPException(status_code=400, detail="No documents uploaded")

    import services.embedding
    available_docs = list(set([d.metadata["source"] for d in all_docs]))

    # 🔥 Auto-detect document
    doc_name = detect_document(
        request.message,
        available_docs,
        embeddings,
        llm
    )
    
    retriever = get_hybrid_retriever(services.embedding.vectorstore, all_docs, doc_name)
    
    # 🔥 Query Rewriting
    rewrite_prompt = f"Rewrite this user query into an optimized search query for a regulatory compliance document database, expanding keywords if necessary. Only return the actual search query, no other text.\nUser query: {request.message}"
    rewritten_query = llm.invoke(rewrite_prompt).content.strip()

    docs = retriever.invoke(rewritten_query)

    # Filtering is already handled inside getting the retriever via Qdrant/BM25 doc_name propagation
    # We just run reranking to boost the top matches
    docs = rerank(request.message, docs[:10])

    sources = []
    for d in docs:
        src = d.metadata.get("source", "Unknown")
        sources.append({
             "source": src,
             "page": d.metadata.get("page", 1),
             "section": d.metadata.get("section", "General")
        })
        
    context = "\n\n".join(
        [f"[Source: {d.metadata.get('source')}, Page: {d.metadata.get('page')}, Section: {d.metadata.get('section')}]\n{d.page_content}" for d in docs]
    )
    
    # Conversation history
    session_id = request.session_id
    if session_id not in conversation_history:
        conversation_history[session_id] = []
        
    history = conversation_history[session_id]
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history[-4:]])

    prompt = f"""
You are the CompliAI Assistant, a friendly compliance AI assistant.
Answer compliance questions ONLY using the provided context.
If a user asks about compliance but the context doesn't contain the answer, say you don't know based on the documents.
You are permitted to answer conversational greetings and explain who you are normally.
Do NOT mix documents.
CITE specific Page and Section numbers when providing a regulation requirement.

PREVIOUS CONVERSATION:
{history_str}

CONTEXT:
{context}

QUESTION:
{request.message}
"""


    async def generate():
        full_response = ""
        # SSE format for frontend compatibility
        async for token in async_stream_answer(prompt):
            full_response += token
            yield f"data: {json.dumps({'token': token})}\n\n"
        
        # Save to history
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": full_response})
        
        # Signal completion with sources
        yield f"data: {json.dumps({'done': True, 'sources': sources})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
