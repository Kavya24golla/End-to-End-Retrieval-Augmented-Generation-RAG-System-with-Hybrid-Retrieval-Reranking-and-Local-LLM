from src.retrieval.hybrid_retriever import hybrid_search
from src.reranker.rerank import rerank
from src.generation.ollama_client import generate_answer
from src.utils.logger import setup_logger

logger = setup_logger()

def rag_pipeline(query, documents):
    logger.info(f"Processing query: {query}")

    retrieved_docs = hybrid_search(query, documents)

    reranked_docs = rerank(query, retrieved_docs)

    top_docs = reranked_docs[:5]

    context_parts = []
    for i, doc in enumerate(top_docs):
        context_parts.append(f"[{i+1}] {doc.page_content[:400]}")

    context = "\n\n".join(context_parts)

    answer = generate_answer(query, context)

    return answer, top_docs