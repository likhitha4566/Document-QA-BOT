"""
streamlit_app.py - Bonus Streamlit web UI for the Document Q&A Bot.

Run with:
    streamlit run streamlit_app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from src.config import DEFAULT_TOP_K
from src.vectorstore import collection_exists
from src.query import query_rag_pipeline

st.set_page_config(
    page_title="Document Q&A Bot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document Q&A Bot")
st.markdown(
    "**Knowledge Base:** Machine Learning • Cyber Security • "
    "Cloud Computing • AI Fundamentals"
)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=10,
                      value=DEFAULT_TOP_K)
    show_chunks = st.checkbox("Show retrieved source chunks", value=False)
    st.divider()
    st.markdown("**How to use:**")
    st.markdown("1. Run `python -m src.ingest` first")
    st.markdown("2. Type your question below")
    st.markdown("3. Get grounded answers with citations!")

# ── Check index ───────────────────────────────────────────────────────────────
if not collection_exists():
    st.error(
        "⚠️ Vector database not found! "
        "Please run `python -m src.ingest` first, then restart this app."
    )
    st.stop()

# ── Chat history ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Input ─────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer..."):
            try:
                result = query_rag_pipeline(prompt, k=top_k)
                answer = result["answer"]
                st.markdown(answer)

                # Citations
                st.markdown("**📎 Sources:**")
                for i, cite in enumerate(result["citations"], 1):
                    st.markdown(f"- `[{i}]` {cite}")

                # Raw chunks (optional)
                if show_chunks:
                    with st.expander("🔍 Retrieved Chunks"):
                        for i, (chunk, meta) in enumerate(
                            zip(result["raw_chunks"], result["raw_metas"]), 1
                        ):
                            st.markdown(
                                f"**Chunk {i}** — "
                                f"`{meta['source']}` | Page {meta['page']}"
                            )
                            st.text(chunk[:600] + ("..." if len(chunk) > 600 else ""))
                            st.divider()

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as exc:
                st.error(f"Error: {exc}")
