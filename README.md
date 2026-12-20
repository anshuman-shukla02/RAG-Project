# CiteGraph RAG

A production-structured **Multi-Document Retrieval-Augmented Generation (RAG)** assistant powered by **LangGraph**, **LangChain**, **FAISS**, local **HuggingFace sentence embeddings**, and **Google Gemini (`gemini-3.5-flash-lite`)**, complete with a **versioned YAML prompt library**, **Streamlit UI**, and automated **evaluation harness**.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> R[retrieve_node<br/>FAISS Top-K Search]
    R --> G[grade_documents_node<br/>Distance Gate + LLM JSON Grader]
    G --> C{route_after_grading<br/>filtered_docs > 0?}
    C -->|Yes| GEN[generate_node<br/>YAML Prompt + Gemini]
    C -->|No| FB[fallback_node<br/>Grounded Refusal]
    GEN --> OUT[Cited Answer + Structured Sources]
    FB --> OUT
```

## Key Features

- **Stateful LangGraph Pipeline:** Explicit `StateGraph` with typed `RAGState`, 4 modular nodes (`retrieve`, `grade_documents`, `generate`, `fallback`), and conditional routing to prevent hallucinations on out-of-scope queries.
- **Local Embeddings + Persistent FAISS:** Uses `sentence-transformers/all-MiniLM-L6-v2` (CPU / Apple Silicon) with L2-normalized embeddings and disk-persisted FAISS indexes (`save_local` / `load_local`).
- **Two-Stage Relevance Grading:** Fast local squared-L2 distance threshold filter followed by a lightweight Gemini binary JSON grader (`relevance_grader` mode) with graceful fallback if the API is unavailable or rate-limited.
- **Versioned YAML Prompt Library:** Decouples prompt design from application code (`prompts/prompt_library.yaml`) with 4 validated modes: `cited_qa`, `executive_summary`, `study_quiz`, and `relevance_grader`.
- **Clean Streamlit UI:** Multi-PDF upload, 1-click sample PDF indexing, dynamic prompt selector & inspector, latency/fallback badges, and expandable chunk-level citation cards.
- **Automated Evaluation Suite:** Measures **Retrieval Hit@4 (%)**, **Citation Rate (%)**, **Fallback Accuracy (%)**, and **Average Latency (ms)** across answerable and out-of-scope test cases (`--retrieval-only` works without an API key).

## Project Structure

```text
citegraph-rag/
├── app.py                     # Streamlit web UI
├── requirements.txt           # Clean, compatible dependencies
├── .env.example               # GOOGLE_API_KEY=your_key_here
├── .gitignore                 # Ignore .env, venv, pycache, vectorstore/
├── README.md                  # Architecture diagram, setup, usage, metrics
├── prompts/
│   └── prompt_library.yaml    # Versioned, reusable prompt templates
├── data/
│   └── sample_ai_notes.pdf    # 3-page sample PDF for instant testing
├── src/
│   ├── __init__.py
│   ├── config.py              # Central settings (chunk size, overlap, top_k, model names)
│   ├── ingest.py              # PDF loader, recursive chunker, FAISS index builder & loader
│   ├── prompt_manager.py      # Loads & renders versioned templates from prompt_library.yaml
│   └── graph.py               # LangGraph stateful RAG workflow with relevance grading
└── eval/
    ├── test_questions.json    # 8 ground-truth Q&A pairs tied to sample_ai_notes.pdf
    └── evaluate_rag.py        # Computes Retrieval Hit@K, citation rate, and avg latency
```

## Quick Start

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure your Gemini API key

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=your_actual_gemini_api_key
```

> **Note:** PDF ingestion and `evaluate_rag.py --retrieval-only` work fully locally without an API key.

### 3. Index the sample PDF

```bash
python -m src.ingest --path data/sample_ai_notes.pdf
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

## Running Evaluation

**Retrieval-only mode (no API key required):**

```bash
python eval/evaluate_rag.py --retrieval-only
```

**Full end-to-end mode (requires `GOOGLE_API_KEY` in `.env`):**

```bash
python eval/evaluate_rag.py
```

## Deploy on Streamlit Community Cloud (Free)

1. Push this repository to GitHub (`.env`, `.streamlit/secrets.toml`, `.venv/`, and `vectorstore/` are already ignored in `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**, select your repo/branch, and set **Main file path** to `app.py`.
3. Under **Advanced settings**, choose **Python 3.11** (recommended) and add your **Secrets**:
   ```toml
   GOOGLE_API_KEY = "your_actual_gemini_api_key"
   LLM_MODEL = "gemini-3.5-flash-lite"
   ```
4. Click **Deploy**. `requirements.txt` automatically uses CPU-only PyTorch wheels on Linux to stay well within free-tier disk and memory limits.

## Evaluation Results

Measured locally on `data/sample_ai_notes.pdf` (3 pages, 12 chunks, `all-MiniLM-L6-v2`, `TOP_K=4`, `RELEVANCE_DISTANCE_THRESHOLD=1.35`):

| Metric | Retrieval-Only (`--retrieval-only`) | Full End-to-End (`gemini-3.5-flash-lite`) |
| --- | --- | --- |
| Retrieval Hit@4 (%) | **100.0% (6/6)** | _Run with `GOOGLE_API_KEY`_ |
| Citation Rate (%) | N/A | _Run with `GOOGLE_API_KEY`_ |
| Fallback Accuracy (%) | **100.0% (8/8)** | _Run with `GOOGLE_API_KEY`_ |
| Average Latency (ms) | **505.57 ms** *(incl. Q1 cold start; 7.4–9.6 ms warm)* | _Run with `GOOGLE_API_KEY`_ |
