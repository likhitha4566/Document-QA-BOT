"""
config.py - Central configuration for the Document Q&A Bot.
All tuneable parameters live here. Change them once and every module picks them up.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR: str = os.path.join(BASE_DIR, "data")
DB_DIR: str = os.path.join(BASE_DIR, "db")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 1000        # characters per chunk
CHUNK_OVERLAP: int = 200      # overlap between consecutive chunks

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "models/gemini-embedding-001"
EMBEDDING_BATCH_SIZE: int = 20   # max chunks to embed in one API call (reduced for free tier)

# ── Vector Database ───────────────────────────────────────────────────────────
COLLECTION_NAME: str = "document_knowledge_base"

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K: int = 4        # number of chunks to retrieve per query

# ── Generation ────────────────────────────────────────────────────────────────
GENERATION_MODEL: str = "gemini-2.0-flash"

# ── Supported file extensions ─────────────────────────────────────────────────
SUPPORTED_EXTENSIONS: tuple = (".pdf", ".txt", ".docx")
