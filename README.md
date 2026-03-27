# Retrieval Augmented Generation (RAG) System with Hybrid Retrieval, Reranking and Local LLM

## RAG System with Hybrid Retrieval and Local LLM

**Tech Stack:** Python, FAISS, Sentence Transformers, BM25, Cross Encoder, Ollama, Streamlit

This project implements an end-to-end Retrieval Augmented Generation pipeline with hybrid retrieval, reranking, evaluation metrics and local LLM inference.

---

## Project Overview

This project implements an end-to-end Retrieval Augmented Generation (RAG) system that answers user queries from a document collection using hybrid retrieval, cross-encoder reranking, and a local Large Language Model. The system retrieves relevant document chunks, reranks them based on semantic relevance, and generates grounded answers with citations.

The objective of this project is to reduce hallucinations in LLM responses by grounding answers in retrieved documents and evaluating retrieval quality using RAG evaluation metrics.

---

## System Architecture

```
User Query
    ↓
Hybrid Retriever (BM25 + Semantic Search)
    ↓
Top Retrieved Documents
    ↓
Cross Encoder Reranker
    ↓
Top Ranked Documents
    ↓
Context Construction
    ↓
Local LLM (Ollama – Phi3)
    ↓
Answer Generation with Citations
    ↓
Streamlit Web Interface
```

---

## Project Pipeline

1. Load documents (PDF/Text)
2. Split documents into chunks
3. Generate embeddings
4. Store embeddings in vector database (FAISS)
5. Perform hybrid retrieval (semantic + keyword search)
6. Rerank retrieved documents using cross-encoder
7. Pass top documents as context to LLM
8. Generate answer with citations
9. Evaluate system using RAG evaluation metrics
10. Display results in Streamlit interface

---

## Technologies Used

* Python
* FAISS (Vector Database)
* Sentence Transformers (Embeddings)
* Hybrid Retrieval (BM25 + Semantic Search)
* Cross Encoder Reranker
* Ollama (Local LLM – Phi3)
* Streamlit (Web Application)
* RAG Evaluation Metrics (Context Precision, Recall, Answer Similarity)

---

## Project Structure

```
rag/
│
├── data/                    # Input documents
├── documents.pkl            # Chunked documents
├── vectorstore.index        # FAISS index
│
├── src/
│   ├── pipeline/            # RAG pipeline
│   ├── retrieval/           # Hybrid retriever
│   ├── reranker/            # Reranking model
│   ├── generation/          # LLM generation
│   └── utils/               # Logging & helpers
│
├── streamlit_app/
│   └── app.py               # Streamlit UI
│
├── evaluation/
│   └── ragas_eval.py        # Evaluation metrics
│
├── requirements.txt
└── README.md
```

---

## How to Run the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Ollama (Local LLM)

```bash
ollama serve
```

### 3. Run Streamlit App

```bash
streamlit run streamlit_app/app.py
```

Open browser:

```
http://localhost:8501
```

---

## Evaluation Metrics

The RAG system was evaluated using the following metrics:

| Metric            | Description                                                   |
| ----------------- | ------------------------------------------------------------- |
| Context Precision | Measures relevance of retrieved documents                     |
| Context Recall    | Measures how many relevant documents were retrieved           |
| Answer Similarity | Measures similarity between generated answer and ground truth |

### Sample Results

```
Context Precision: 0.48
Context Recall: 0.55
Answer Similarity: 0.71
```

These results indicate that the system retrieves relevant documents and generates reasonably accurate answers grounded in the document context.

---

## Key Features

* Hybrid retrieval combining semantic search and keyword search
* Cross-encoder reranking for improved document relevance
* Local LLM inference using Ollama (Phi3)
* Answer generation with document citations
* Streamlit interface for user interaction
* RAG evaluation metrics for system performance
* Modular pipeline architecture

---

## Future Improvements

* Add conversation memory
* Improve reranking model
* Add API deployment
* Add Docker containerization
* Use larger embedding models
* Add caching for faster retrieval

---

## Conclusion

This project demonstrates an end-to-end implementation of a Retrieval Augmented Generation system including document processing, hybrid retrieval, reranking, grounded answer generation, evaluation, and deployment through a web interface.

The system focuses on improving answer accuracy and reducing hallucinations by grounding LLM responses in retrieved documents.
