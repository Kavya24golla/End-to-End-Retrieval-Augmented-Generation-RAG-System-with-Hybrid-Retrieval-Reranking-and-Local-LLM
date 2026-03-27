from .vector_retriever import vector_search
from .bm25_retriever import bm25_search

def hybrid_search(query, documents):
    bm25_docs = bm25_search(query, documents)
    vector_docs = vector_search(query)

    combined = bm25_docs + vector_docs

    # remove duplicates
    unique_docs = list({doc.page_content: doc for doc in combined}.values())

    return unique_docs