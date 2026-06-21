"""
embeddings.py - Batch embedding generation using Google Gemini text-embedding-004.
Updated to use the new google-genai SDK (replaces deprecated google-generativeai).
"""

import time
from typing import List

import google.genai as genai

from src.config import GEMINI_API_KEY, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE


def _get_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not set. "
            "Add it to your .env file: GEMINI_API_KEY=your_key_here\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of text strings in batches using google-genai.

    Args:
        texts: Plain strings to embed.

    Returns:
        List of embedding vectors (one per input string).
    """
    client = _get_client()
    all_embeddings: List[List[float]] = []
    total = len(texts)

    for batch_start in range(0, total, EMBEDDING_BATCH_SIZE):
        batch = texts[batch_start: batch_start + EMBEDDING_BATCH_SIZE]
        batch_num = batch_start // EMBEDDING_BATCH_SIZE + 1
        total_batches = (total + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
        print(f"    Embedding batch {batch_num}/{total_batches} "
              f"({len(batch)} chunks)...", end=" ", flush=True)

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        for emb in response.embeddings:
            all_embeddings.append(emb.values)
        print("done")

        if batch_start + EMBEDDING_BATCH_SIZE < total:
            time.sleep(0.3)

    return all_embeddings
