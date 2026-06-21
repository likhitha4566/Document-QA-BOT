# 📚 Document Q&A Bot — RAG Pipeline

A production-quality **Retrieval-Augmented Generation (RAG)** system that lets you ask natural-language questions against a collection of documents and receive accurate, grounded answers with full source citations — powered by **Google Gemini** and **ChromaDB**.

---

## 🧠 What It Does

Large Language Models hallucinate when asked about private or domain-specific documents. This bot solves that by:

1. **Ingesting** your documents (PDF, TXT, DOCX)
2. **Chunking** them into overlapping segments
3. **Embedding** each chunk using Gemini `text-embedding-004`
4. **Storing** embeddings in a persistent local ChromaDB vector database
5. **Retrieving** the most relevant chunks for each user question
6. **Generating** a grounded answer via Gemini — citing exact sources and page numbers

---

## 🏗️ Architecture

```
Documents (PDF/TXT/DOCX)
        │
        ▼
  [loaders.py]          Extract clean text + metadata (source, page)
        │
        ▼
  [chunker.py]          Split into 1000-char chunks with 200-char overlap
        │
        ▼
  [vectorstore.py]      Embed via Gemini text-embedding-004 → ChromaDB (disk)
        │
        ▼  (ingestion complete — run once)
═══════════════════════════════════════════════
        │
   User Query
        │
        ▼
  [vectorstore.py]      Embed query → cosine similarity search → top-4 chunks
        │
        ▼
  [prompts.py]          Assemble grounded prompt with citations
        │
        ▼
  [query.py]            Call Gemini gemini-2.0-flash → Answer + Citations
        │
        ▼
  [main.py / streamlit] Display to user
```

---

## 📁 Project Structure

```
document-qa-bot/
├── .env                    # Your API key (never commit this)
├── .gitignore
├── README.md
├── requirements.txt
├── streamlit_app.py        # Bonus: web UI
├── data/                   # Your source documents (4–5 files)
│   ├── machine_learning.pdf
│   ├── cyber_security.pdf
│   ├── cloud_computing.pdf
│   └── ai_fundamentals.txt
├── db/                     # Auto-created: ChromaDB persistent store
└── src/
    ├── __init__.py
    ├── config.py           # All configuration constants
    ├── loaders.py          # PDF / TXT / DOCX text extraction
    ├── chunker.py          # Recursive character text splitter
    ├── embeddings.py       # Batch embedding via Gemini API
    ├── vectorstore.py      # ChromaDB read/write operations
    ├── ingest.py           # One-shot indexing pipeline (run once)
    ├── prompts.py          # Grounding prompt templates
    ├── query.py            # Retrieval + generation pipeline
    └── main.py             # Interactive CLI chatbot
```

---

## 🛠️ Tech Stack

| Component | Library | Version | Why |
|---|---|---|---|
| Language | Python | 3.11+ | Best compatibility with modern AI SDKs |
| LLM + Embeddings | `google-generativeai` | ≥0.8.0 | Gemini Flash for fast generation; text-embedding-004 for embeddings |
| Vector Database | `chromadb` | ≥0.5.0 | Lightweight, disk-persistent, no server needed |
| PDF Parsing | `pypdf` | ≥4.0.0 | Fast, reliable PDF text extraction with page tracking |
| DOCX Parsing | `python-docx` | ≥1.1.0 | Microsoft Word document support |
| Env Management | `python-dotenv` | ≥1.0.1 | Secure API key loading from .env |
| Progress | `tqdm` | ≥4.66.0 | Progress bars during ingestion |
| Web UI (bonus) | `streamlit` | ≥1.30.0 | Zero-boilerplate interactive UI |

---

## ⚙️ Chunking Strategy

**Strategy chosen: Recursive Character Splitting with Overlap**

- **Chunk size:** 1000 characters
- **Overlap:** 200 characters

**Why this approach:**  
Academic and technical documents have dense paragraphs. Fixed-size sliding windows are predictable and ensure every sentence appears in at least one complete chunk. The 200-character overlap guarantees that information sitting on a chunk boundary is never lost — the tail of chunk N becomes the head of chunk N+1.

A sentence-based splitter was considered but rejected because sentence tokenization can be unreliable for PDF-extracted text (which often has layout noise). Paragraph-based splitting was also considered but produces extremely variable chunk sizes, making retrieval results inconsistent.

---

## 🔑 Embedding Model & Vector DB

**Embedding model:** `models/text-embedding-004` (Google Gemini)  
**Why:** Produces 768-dimensional dense vectors optimized for retrieval tasks. Same model is used for both document chunks and query embedding — this is critical; using different models degrades retrieval quality.

**Vector database:** ChromaDB with cosine distance  
**Why:** Runs entirely locally with no server setup. PersistentClient writes the HNSW index to disk — no re-indexing on restart. Cosine distance ignores vector magnitude and compares only direction, which is ideal for semantic similarity.

---

## 🚀 Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/likhitha4566/Document-QA-BOT
cd document-qa-bot
```

### 2. Create and activate virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get your Gemini API key

1. Go to [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Click **"Create API Key"**
3. Copy the key

### 5. Configure environment

```bash
# Edit .env and paste your key:
GEMINI_API_KEY=your_actual_api_key_here
```

### 6. Add documents

Place your PDF, TXT, or DOCX files in the `data/` folder.  
The repo already includes 4 documents as the knowledge base.

---

## ▶️ Running the Project

### Step 1 — Index documents (run once)

```bash
python -m src.ingest
```

Expected output:
```
============================================================
  Document Q&A Bot — Ingestion Pipeline
============================================================

[1/3] Loading documents from: ./data
  Loading: ai_fundamentals.txt
    -> 1 page(s) extracted
  Loading: cloud_computing.pdf
    -> 19 page(s) extracted
  ...

[2/3] Chunking (size=1000, overlap=200)...
      Total chunks created:   247

[3/3] Embedding and storing in ChromaDB...
  Saving 247 chunks to ChromaDB at './db'...
  Successfully indexed 247 chunks.

  Ingestion complete!
```

To re-index (e.g., after adding new documents):
```bash
python -m src.ingest --force
```

### Step 2 — Run the chatbot

**CLI interface:**
```bash
python -m src.main
```

**Web UI (bonus):**
```bash
streamlit run streamlit_app.py
```

---

## 💬 Example Questions

| Question | Expected Theme |
|---|---|
| What are the three types of machine learning? | Supervised, Unsupervised, Reinforcement |
| What is the CIA Triad in cyber security? | Confidentiality, Integrity, Availability |
| Who invented cloud computing and when? | J.C.R. Licklider, early 1960s |
| What is a phishing attack? | Social engineering / credential theft |
| What are the advantages of cloud computing? | Cost, speed, accessibility, backup |
| What is reinforcement learning? | Reward-based learning strategy |
| What is the difference between supervised and unsupervised learning? | Labelled vs unlabelled data |
| What is a Trojan horse in cyber security? | Malware disguised as legitimate software |
| What are examples of cloud storage services? | Google Drive, Dropbox, iCloud |
| What year was Amazon Web Services launched? | 2002 |

**Unanswerable question example:**
> *"What is the current stock price of Google?"*  
> Bot responds: *"I cannot find the answer in the provided documents."*

---

## ⚠️ Known Limitations

- **PDF layout noise:** PDF text extraction sometimes merges words or splits sentences incorrectly due to complex layouts (columns, tables, images).
- **No conversation memory:** Each question is treated independently. The bot does not remember previous Q&A turns.
- **Image content ignored:** Text inside figures, diagrams, or scanned pages is not extracted.
- **Top-K sensitivity:** If K is too low (1–2), nuanced questions may miss relevant context. If too high (8+), irrelevant chunks dilute the answer.
- **Rate limits:** The Gemini free tier has per-minute rate limits. Large documents may require retry logic for ingestion.

---

## 🔮 Future Improvements

- Add conversation memory / multi-turn chat context
- Support scanned PDFs via OCR (pytesseract)
- Hybrid search: combine keyword (BM25) + semantic search
- Reranking layer (cross-encoder) before final answer generation
- Streaming responses in the Streamlit UI
- Docker containerization for easy deployment
- Automatic document monitoring for new files in data/

---

## 📄 License

MIT License — free to use, modify, and distribute.
