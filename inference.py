"""Standalone inference client for Commerce-1-Order-AI via Ollama OpenAI-compatible API."""

import os
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Softsasi/commerce-1-order")
SYSTEM_PROMPT = 'You are Commerce-1-Order-AI, a trilingual (English, Bangla, Banglish) autonomous e-commerce ordering assistant. Help customers browse items, manage their cart, and place orders accurately.'


def predict(prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    sample = 'Bhai 2ta chicken biryani ar 1ta borhani cart e add koro, delivery Dhanmondi.'
    print(predict(sample))
