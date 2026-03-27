from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def embed_and_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    vectordb.persist()
    print("Stored embeddings in ChromaDB")