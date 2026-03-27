from rank_bm25 import BM25Okapi

def bm25_search(query, documents, k=5):
    corpus = [doc.page_content.split() for doc in documents]
    bm25 = BM25Okapi(corpus)

    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    top_docs = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )[:k]

    return [doc for doc, score in top_docs]