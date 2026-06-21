"""
vectorstore.py - ChromaDB persistent vector store operations.

Uses google.generativeai (older SDK) for embeddings, which has broader model support.
We embed manually and pass raw vectors to ChromaDB.
"""

from typing import List, Dict, Any
import warnings
import time

import chromadb
import google.generativeai as genai

from src.config import (
    GEMINI_API_KEY,
    DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
)

# Suppress the FutureWarning about google.generativeai
warnings.filterwarnings("ignore", category=FutureWarning)


def _setup_genai() -> None:
    """Configure the google.generativeai library."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not set.\n"
            "Open your .env file and add: GEMINI_API_KEY=your_actual_key_here\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )
    genai.configure(api_key=GEMINI_API_KEY)


def _embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts in batches using google.generativeai SDK.
    Returns a list of embedding vectors.
    Includes rate-limit friendly delays between batches.
    """
    _setup_genai()
    all_embeddings: List[List[float]] = []
    total = len(texts)

    for batch_start in range(0, total, EMBEDDING_BATCH_SIZE):
        batch = texts[batch_start: batch_start + EMBEDDING_BATCH_SIZE]
        batch_num = batch_start // EMBEDDING_BATCH_SIZE + 1
        total_batches = (total + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
        print(f"    Embedding batch {batch_num}/{total_batches} "
              f"({len(batch)} chunks)...", end=" ", flush=True)

        # Use google.generativeai.embed_content for better model support
        response = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=batch,
        )
        # response['embedding'] is a single vector, response['embeddings'] for multiple
        if 'embeddings' in response:
            all_embeddings.extend(response['embeddings'])
        else:
            all_embeddings.append(response['embedding'])
        print("done")
        
        # Add delay between batches to avoid rate limiting (free tier: 100 req/min)
        if batch_num < total_batches:
            time.sleep(2)  # 2 second delay between batches to respect rate limits

    return all_embeddings


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client pointing at DB_DIR."""
    return chromadb.PersistentClient(path=DB_DIR)


def get_or_create_collection(client: chromadb.PersistentClient):
    """Get or create the collection WITHOUT a ChromaDB embedding function.
    We embed manually and pass raw vectors, avoiding the deprecated SDK."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_collection(client: chromadb.PersistentClient):
    """Retrieve an existing collection."""
    return client.get_collection(name=COLLECTION_NAME)


def save_chunks(chunks: List[Dict[str, Any]]) -> None:
    """
    Embed chunks in batches and persist to ChromaDB.

    Args:
        chunks: Output of chunker.chunk_pages().
    """
    if not chunks:
        print("[WARNING] No chunks to save.")
        return

    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    # ── Batch embed all chunk texts ────────────────────────────────────────────
    print(f"  Generating embeddings for {len(chunks)} chunks...")
    embeddings = _embed_texts(documents)

    # ── Store in ChromaDB with pre-computed embeddings ─────────────────────────
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    print(f"  Saving to ChromaDB at '{DB_DIR}'...")
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,          # pass raw vectors directly
    )
    print(f"  Successfully indexed {len(chunks)} chunks.")


def query_collection(query_text: str, k: int = 4) -> Dict[str, Any]:
    """
    Embed the query and return the top-k most similar chunks.

    Args:
        query_text: The user's natural-language question.
        k:          Number of chunks to retrieve.
    """
    # Embed the query using the same model
    query_embedding = _embed_texts([query_text])[0]

    client = get_chroma_client()
    collection = get_collection(client)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )
    return results


def collection_exists() -> bool:
    """Return True if the vector store has been populated."""
    try:
        client = get_chroma_client()
        col = get_collection(client)
        return col.count() > 0
    except Exception:
        return False


def delete_collection() -> None:
    """Drop the collection (used for re-indexing from scratch)."""
    try:
        client = get_chroma_client()
        client.delete_collection(COLLECTION_NAME)
        print(f"  Deleted collection '{COLLECTION_NAME}'.")
    except Exception:
        pass
