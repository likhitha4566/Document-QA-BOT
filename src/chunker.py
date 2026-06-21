"""
chunker.py - Recursive Character Text Splitting with overlap.

WHY THIS STRATEGY:
  Fixed-size splitting with overlap is simple, predictable, and works well for
  dense academic or technical documents.  We slice text into CHUNK_SIZE-character
  windows and slide by (CHUNK_SIZE - CHUNK_OVERLAP) characters each step, so
  every boundary region appears in two consecutive chunks.  This prevents a key
  sentence from being severed across chunks where neither half makes sense alone.

  We also preserve every metadata field from the source page dict so that, after
  retrieval, we can tell the user exactly which file and page a chunk came from.
"""

from typing import List, Dict, Any

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


ChunkDict = Dict[str, Any]


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[ChunkDict]:
    """
    Split a list of page dicts into smaller, overlapping chunks.

    Args:
        pages:        Output from any loader – list of {text, metadata} dicts.
        chunk_size:   Maximum characters per chunk (default from config).
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of chunk dicts, each containing:
            {
                "text":     str,       # chunk content
                "metadata": {
                    "source":      str,   # original filename
                    "page":        int,   # source page number
                    "chunk_index": int,   # position within that page's chunks
                }
            }
    """
    chunks: List[ChunkDict] = []

    for page in pages:
        text: str = page["text"]
        meta: Dict = page["metadata"]
        text_len = len(text)

        if text_len == 0:
            continue

        start = 0
        chunk_index = 0

        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "source": meta["source"],
                        "page": meta["page"],
                        "chunk_index": chunk_index,
                    }
                })
                chunk_index += 1

            # Slide forward by (chunk_size - overlap)
            stride = chunk_size - chunk_overlap
            start += stride

    return chunks
