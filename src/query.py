"""
query.py - Retrieval and answer-generation pipeline.
Updated to use new google-genai SDK.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Any, List

import google.genai as genai

from src.config import GEMINI_API_KEY, GENERATION_MODEL, DEFAULT_TOP_K
from src.vectorstore import query_collection
from src.prompts import build_rag_prompt


def _get_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not set.\n"
            "Open your .env file and add: GEMINI_API_KEY=your_actual_key_here\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def query_rag_pipeline(
    user_query: str,
    k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """
    Full RAG query pipeline.

    Args:
        user_query: The user's natural-language question.
        k:          Number of context chunks to retrieve.

    Returns:
        {
            "answer":      str,
            "citations":   List[str],
            "raw_chunks":  List[str],
            "raw_metas":   List[dict],
        }
    """
    client = _get_client()

    # ── Step 1: Retrieve top-k chunks ─────────────────────────────────────────
    results = query_collection(user_query, k=k)

    docs: List[str] = results["documents"][0]
    metas: List[dict] = results["metadatas"][0]

    # ── Step 2: Build citation strings and context payload ────────────────────
    citations: List[str] = []
    context_blocks: List[str] = []

    for doc, meta in zip(docs, metas):
        citation = f"Source: {meta['source']}, Page: {meta['page']}"
        citations.append(citation)
        context_blocks.append(f"[{citation}]\n{doc}")

    context_payload = "\n\n---\n\n".join(context_blocks)

    # ── Step 3: Build prompt and call Gemini ──────────────────────────────────
    prompt = build_rag_prompt(context_payload, user_query)

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )

    return {
        "answer": response.text,
        "citations": citations,
        "raw_chunks": docs,
        "raw_metas": metas,
    }
