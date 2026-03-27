def build_prompt(query, context):
    prompt = f"""
You are a helpful AI assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know based on the documents."

Context:
{context}

Question:
{query}

Answer:
"""
    return prompt