import sys
import os
import streamlit as st
import pickle

# Fix import path to access src folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline.rag_pipeline import rag_pipeline

st.set_page_config(page_title="RAG QA System", layout="wide")

st.title("📄 Retrieval Augmented Generation (RAG) QA System")
st.write("Ask questions from your documents")

# Load documents only once
@st.cache_resource
def load_documents():
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "documents.pkl"))
    with open(path, "rb") as f:
        documents = pickle.load(f)
    return documents

documents = load_documents()

# User input
query = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if query.strip() == "":
        st.warning("Please enter a question")
    else:
        with st.spinner("Retrieving documents and generating answer..."):
            answer, contexts = rag_pipeline(query, documents)

        # Show answer
        st.subheader("Answer:")
        st.write(answer)

        # Show citations
        st.subheader("Sources / Citations:")
        for i, doc in enumerate(contexts):
            source = doc.metadata.get("source", "Unknown file")
            page = doc.metadata.get("page", "N/A")

            st.write(f"**[{i+1}] File:** {source} | **Page:** {page}")
            st.write(doc.page_content[:300])
            st.write("---")