import os
from dotenv import load_dotenv
load_dotenv()
from main import all_docs, get_embeddings, vectorstore, detect_document, rerank, get_hybrid_retriever, stream_answer
from models.schemas import ChatRequest
import asyncio

async def test_chat():
    try:
        from langchain_core.documents import Document
        all_docs.append(Document(page_content="Compliance rules say to wear a hat.", metadata={"source": "test.pdf", "doc_id": "1"}))
        req = ChatRequest(message="What are the compliance rules?", session_id="123")
        
        retriever = get_hybrid_retriever(vectorstore, all_docs)
        available_docs = ["test.pdf"]
        embeddings = get_embeddings()
        from main import llm
        
        doc_name = detect_document(req.message, available_docs, embeddings, llm)
        docs = retriever.invoke(req.message)
        docs = rerank(req.message, docs[:10])
        
        sources = list(set([d.metadata["source"] for d in docs]))
        context = "test context"
        prompt = "test prompt"
        
        for token in stream_answer(prompt):
            print(token)
            
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_chat())
