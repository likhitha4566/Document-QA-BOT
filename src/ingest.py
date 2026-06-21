"""
ingest.py - One-shot indexing pipeline.

Run this ONCE to load, chunk, embed, and store all documents:
    python -m src.ingest

After this completes, the ./db/ folder contains the persisted vector index.
You never need to run this again unless you add new documents.

Pipeline:
    data/ folder → loaders.py → chunker.py → vectorstore.py (ChromaDB)
"""

import sys
import os

# ── Allow running as  python -m src.ingest  from the project root ─────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from src.loaders import load_all_documents
from src.chunker import chunk_pages
from src.vectorstore import save_chunks, delete_collection, collection_exists


def run_ingestion(force: bool = False) -> None:
    """
    Full ingestion pipeline.

    Args:
        force: If True, drop existing collection and re-index from scratch.
    """
    print("\n" + "=" * 60)
    print("  Document Q&A Bot — Ingestion Pipeline")
    print("=" * 60)

    # ── Guard: already indexed? ────────────────────────────────────────────────
    if collection_exists() and not force:
        print(
            "\n[INFO] Vector database already exists and contains documents.\n"
            "       To re-index from scratch, run:\n"
            "           python -m src.ingest --force\n"
        )
        return

    if force:
        print("\n[INFO] Force flag set — deleting existing collection...")
        delete_collection()

    # ── Step 1: Load documents ─────────────────────────────────────────────────
    print(f"\n[1/3] Loading documents from: {DATA_DIR}")
    pages = load_all_documents(DATA_DIR)

    if not pages:
        print("[ERROR] No documents found in the data/ folder.")
        print(f"        Place PDF, TXT, or DOCX files in: {DATA_DIR}")
        sys.exit(1)

    print(f"\n      Total pages extracted: {len(pages)}")

    # ── Step 2: Chunk ──────────────────────────────────────────────────────────
    print(f"\n[2/3] Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    print(f"      Total chunks created:   {len(chunks)}")

    # ── Step 3: Embed & Store ──────────────────────────────────────────────────
    print("\n[3/3] Embedding and storing in ChromaDB...")
    print("      (ChromaDB batches embedding calls automatically)")
    save_chunks(chunks)

    print("\n" + "=" * 60)
    print("  Ingestion complete!")
    print(f"  {len(chunks)} chunks indexed across {len(pages)} pages.")
    print("  You can now run: python -m src.main")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    run_ingestion(force=force_flag)
