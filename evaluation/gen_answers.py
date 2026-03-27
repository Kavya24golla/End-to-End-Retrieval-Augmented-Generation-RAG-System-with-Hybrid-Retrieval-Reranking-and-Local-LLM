import pandas as pd
from src.pipeline.rag_pipeline import rag_pipeline
from src.ingestion.load_documents import load_documents

print("Loading documents once...")
docs = load_documents("data/")

print("Loading questions...")
questions_df = pd.read_csv("evaluation/input.csv")

answers = []
contexts = []

total = len(questions_df)

for i, q in enumerate(questions_df["question"]):
    print(f"[{i+1}/{total}] Processing question...")

    answer, retrieved_docs = rag_pipeline(q, docs)

    answers.append(answer)

    context_text = " ".join([doc.page_content for doc in retrieved_docs])
    contexts.append(context_text)

questions_df["answer"] = answers
questions_df["contexts"] = contexts

questions_df.to_csv("evaluation/generated_answers.csv", index=False)

print("Finished generating answers.")