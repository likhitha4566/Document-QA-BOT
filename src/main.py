"""
main.py - Interactive command-line chatbot interface.

Usage:
    python -m src.main

Commands:
    Type any question and press Enter.
    Type 'exit' or 'quit' to stop.
    Type 'sources' after an answer to see the raw retrieved chunks.
    Type 'k=N' to change the number of retrieved chunks (e.g. k=5).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEFAULT_TOP_K
from src.vectorstore import collection_exists
from src.query import query_rag_pipeline


BANNER = """
╔══════════════════════════════════════════════════════════╗
║          Document Q&A Bot  —  Powered by RAG             ║
║  Documents: Machine Learning | Cyber Security |           ║
║             Cloud Computing | AI Fundamentals             ║
╠══════════════════════════════════════════════════════════╣
║  Type your question and press Enter.                      ║
║  Commands:  exit | quit | sources | k=N                   ║
╚══════════════════════════════════════════════════════════╝
"""


def display_answer(result: dict) -> None:
    """Pretty-print the answer and citations."""
    print("\n" + "─" * 60)
    print("ANSWER:")
    print("─" * 60)
    print(result["answer"])
    print("\n" + "─" * 60)
    print("CITATIONS (sources used):")
    print("─" * 60)
    for i, cite in enumerate(result["citations"], 1):
        print(f"  [{i}] {cite}")
    print()


def display_sources(result: dict) -> None:
    """Show the raw retrieved chunks for transparency."""
    print("\n" + "═" * 60)
    print("RAW RETRIEVED CHUNKS:")
    print("═" * 60)
    for i, (chunk, meta) in enumerate(
        zip(result["raw_chunks"], result["raw_metas"]), 1
    ):
        print(f"\n[Chunk {i}] Source: {meta['source']}, Page: {meta['page']}")
        print("-" * 40)
        # Truncate very long chunks for readability
        preview = chunk[:500] + ("..." if len(chunk) > 500 else "")
        print(preview)
    print("═" * 60 + "\n")


def main() -> None:
    print(BANNER)

    # Safety check: make sure the index exists
    if not collection_exists():
        print(
            "[ERROR] No vector database found.\n"
            "        Please run the ingestion step first:\n"
            "            python -m src.ingest\n"
        )
        sys.exit(1)

    top_k = DEFAULT_TOP_K
    last_result = None

    print(f"[INFO] Vector database loaded. Retrieving top-{top_k} chunks per query.\n")

    while True:
        try:
            user_input = input("Ask a Question:\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Special commands ──────────────────────────────────────────────────
        lower = user_input.lower()

        if lower in {"exit", "quit"}:
            print("Goodbye!")
            break

        if lower == "sources":
            if last_result:
                display_sources(last_result)
            else:
                print("[INFO] No query has been made yet.\n")
            continue

        if lower.startswith("k="):
            try:
                top_k = int(lower.split("=")[1])
                print(f"[INFO] Top-K updated to {top_k}.\n")
            except ValueError:
                print("[ERROR] Usage: k=<integer>  e.g. k=5\n")
            continue

        # ── RAG query ─────────────────────────────────────────────────────────
        print("\n[Searching knowledge base...]\n")
        try:
            result = query_rag_pipeline(user_input, k=top_k)
            last_result = result
            display_answer(result)
        except Exception as exc:
            print(f"[ERROR] Query failed: {exc}\n")


if __name__ == "__main__":
    main()
