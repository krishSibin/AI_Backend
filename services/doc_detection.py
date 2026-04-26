from sklearn.metrics.pairwise import cosine_similarity

def keyword_match(query, doc_names):
    query_lower = query.lower()
    for doc in doc_names:
        if doc.lower().split(".")[0] in query_lower:
            return doc
    return None


def embedding_match(query, doc_names, embed_model):
    query_emb = embed_model.embed_query(query)
    doc_embs = embed_model.embed_documents(doc_names)

    scores = cosine_similarity([query_emb], doc_embs)[0]
    best_idx = scores.argmax()

    if scores[best_idx] > 0.5:
        return doc_names[best_idx]

    return None


def llm_detect(query, doc_names, llm):
    doc_list = "\n".join(doc_names)

    prompt = f"""
You are a document classifier.

Query: {query}

Documents:
{doc_list}

Return ONLY the exact document name.
If none match, return NONE.
"""

    response = llm.invoke(prompt).content.strip()

    if response in doc_names:
        return response
    return None


def detect_document(query, doc_names, embed_model, llm):
    doc = keyword_match(query, doc_names)

    if not doc:
        doc = embedding_match(query, doc_names, embed_model)

    if not doc:
        doc = llm_detect(query, doc_names, llm)

    return doc