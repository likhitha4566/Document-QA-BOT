"""
prompts.py - Prompt templates for the RAG pipeline.

GROUNDING STRATEGY:
  The system prompt instructs Gemini to answer ONLY from the provided context.
  If the answer is absent, it must say so — preventing hallucination entirely.
  Citations are baked into the instructions so the model learns to reference
  source file names and page numbers inline.
"""

SYSTEM_PROMPT = (
    "You are a precise, professional Document Q&A Assistant. "
    "Your ONLY knowledge source is the CONTEXT INFORMATION provided below. "
    "Rules you must follow without exception:\n"
    "1. Answer using ONLY facts stated in the provided context.\n"
    "2. After every fact you state, cite its source inline like this: "
    "(Source: filename.pdf, Page: N).\n"
    "3. If the user's question cannot be answered from the context, respond "
    "with exactly: 'I cannot find the answer in the provided documents.'\n"
    "4. Do NOT use your own training knowledge. Do NOT guess or extrapolate.\n"
    "5. Keep your answer clear, concise, and well-structured.\n"
)


def build_rag_prompt(context_payload: str, user_query: str) -> str:
    """
    Assemble the final prompt sent to Gemini.

    Args:
        context_payload: Pre-formatted string of retrieved chunks with citations.
        user_query:      The user's original question.

    Returns:
        Complete prompt string.
    """
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"CONTEXT INFORMATION:\n"
        f"{'=' * 60}\n"
        f"{context_payload}\n"
        f"{'=' * 60}\n\n"
        f"USER QUESTION: {user_query}\n\n"
        f"GROUNDED ANSWER:"
    )
