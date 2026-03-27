import ollama
from .prompt_templates import build_prompt

def generate_answer(query, context):
    prompt = build_prompt(query, context)

    response = ollama.chat(
        model='phi3:mini ',
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response['message']['content']