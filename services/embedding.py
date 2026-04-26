import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

vectorstore = None

def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY,
    )

def store_documents(docs):
    global vectorstore
    embeddings = get_embeddings()

    if vectorstore is None:
        if os.path.exists("qdrant_db") and len(os.listdir("qdrant_db")) > 0:
            vectorstore = QdrantVectorStore.from_existing_collection(
                embedding=embeddings,
                collection_name="compliance_docs",
                path="qdrant_db"
            )
            vectorstore.add_documents(docs)
        else:
            vectorstore = QdrantVectorStore.from_documents(
                docs,
                embeddings,
                path="qdrant_db",
                collection_name="compliance_docs",
            )
    else:
        vectorstore.add_documents(docs)

    return vectorstore