from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def vector_search(query, k=5):
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en"
    )

    db = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    docs = db.similarity_search(query, k=k)
    return docs