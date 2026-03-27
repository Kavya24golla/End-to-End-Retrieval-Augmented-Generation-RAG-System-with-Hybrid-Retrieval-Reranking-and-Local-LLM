from src.ingestion.load_documents import load_documents
from src.ingestion.semantic_chunker import semantic_chunk_documents
from src.ingestion.embed_documents import embed_and_store

docs = load_documents()
chunks = semantic_chunk_documents(docs)
embed_and_store(chunks)

print("Ingestion Completed")