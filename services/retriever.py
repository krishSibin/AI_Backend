from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder
from qdrant_client import models

bm25 = None
reranker = CrossEncoder("BAAI/bge-reranker-large")

def build_bm25(all_docs):
    global bm25
    if not all_docs:
        return None
    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = 5
    return bm25


def get_hybrid_retriever(vectorstore, all_docs, doc_name=None):
    filtered_docs = [d for d in all_docs if d.metadata.get("source") == doc_name] if doc_name else all_docs
    bm25_retriever = build_bm25(filtered_docs)

    search_kwargs = {"k": 5, "fetch_k": 15}
    if doc_name:
        search_kwargs["filter"] = models.Filter(
            must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=doc_name))]
        )

    semantic = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )
    
    if not bm25_retriever:
        return semantic

    return EnsembleRetriever(
        retrievers=[bm25_retriever, semantic],
        weights=[0.4, 0.6],
    )


def rerank(query, docs):
    if not docs:
        return []
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), reverse=True, key=lambda x: x[0])
    
    # Dynamic top-K based on query length/complexity
    word_count = len(query.split())
    dynamic_k = min(10, max(3, word_count // 2))
    
    return [doc for _, doc in ranked[:dynamic_k]]