import pandas as pd
import ast
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load generated answers file
df = pd.read_csv("evaluation/generated_answers.csv")

# Convert contexts string → list
def parse_context(x):
    try:
        return ast.literal_eval(x)
    except:
        return [str(x)]

df["contexts"] = df["contexts"].apply(parse_context)

context_precision_scores = []
context_recall_scores = []
answer_similarity_scores = []

for _, row in df.iterrows():
    question = str(row["question"])
    answer = str(row["answer"])
    ground_truth = str(row["ground_truth"])
    contexts_list = row["contexts"]

    if not contexts_list:
        continue

    contexts = " ".join(contexts_list)

    try:
        q_emb = model.encode([question])
        a_emb = model.encode([answer])
        gt_emb = model.encode([ground_truth])
        ctx_emb = model.encode([contexts])

        context_precision = cosine_similarity(ctx_emb, q_emb)[0][0]
        context_recall = cosine_similarity(ctx_emb, gt_emb)[0][0]
        answer_similarity = cosine_similarity(a_emb, gt_emb)[0][0]

        context_precision_scores.append(context_precision)
        context_recall_scores.append(context_recall)
        answer_similarity_scores.append(answer_similarity)

    except:
        continue

print("Average Scores:")
print("Context Precision:", np.mean(context_precision_scores))
print("Context Recall:", np.mean(context_recall_scores))
print("Answer Similarity:", np.mean(answer_similarity_scores))