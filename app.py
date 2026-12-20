"""Streamlit web interface for CiteGraph RAG."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

# Sync Streamlit Cloud secrets into os.environ before importing src.config.
try:
    for _secret_key in ("GOOGLE_API_KEY", "LLM_MODEL"):
        if _secret_key in st.secrets and not os.environ.get(_secret_key):
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:  # noqa: BLE001 - secrets.toml is optional during local runs
    pass

from src.config import LLM_MODEL, SAMPLE_PDF_FILE, VECTORSTORE_PATH, get_google_api_key
from src.graph import run_rag
from src.ingest import build_vectorstore, vectorstore_exists
from src.prompt_manager import PromptManager

st.set_page_config(
    page_title="CiteGraph RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for status badges and metadata chips.
st.markdown(
    """
    <style>
      .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.4rem 0 0.65rem 0;
      }
      .cg-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background-color: rgba(100, 116, 139, 0.10);
      }
      .cg-badge-ok {
        border-color: rgba(16, 185, 129, 0.45);
        background-color: rgba(16, 185, 129, 0.12);
        color: #059669;
      }
      .cg-badge-warn {
        border-color: rgba(245, 158, 11, 0.5);
        background-color: rgba(245, 158, 11, 0.14);
        color: #b45309;
      }
      .chunk-card {
        border-left: 3px solid #6366f1;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.5rem;
        background-color: rgba(99, 102, 241, 0.05);
        border-radius: 0 6px 6px 0;
        font-size: 0.88rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed_sources" not in st.session_state:
        st.session_state.indexed_sources = []


def _render_badges(meta: dict[str, Any]) -> None:
    latency = meta.get("latency_ms", 0.0)
    fallback = meta.get("fallback_triggered", False)
    citation_count = len(meta.get("citations", []))
    kept = len(meta.get("filtered_docs", []))
    total = len(meta.get("retrieved_docs", []))
    mode_label = meta.get("mode_name", "Cited Q&A")

    status_class = "cg-badge-warn" if fallback else "cg-badge-ok"
    status_text = "Fallback Triggered (Refused)" if fallback else "Grounded Response"

    st.markdown(
        f"""
        <div class="badge-row">
          <span class="cg-badge {status_class}">{status_text}</span>
          <span class="cg-badge">Mode: {mode_label}</span>
          <span class="cg-badge">Latency: {latency:.0f} ms</span>
          <span class="cg-badge">Chunks Kept: {kept}/{total}</span>
          <span class="cg-badge">Citations: {citation_count}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sources_expander(meta: dict[str, Any]) -> None:
    retrieved = meta.get("retrieved_docs", [])
    filtered = meta.get("filtered_docs", [])
    citations = meta.get("citations", [])

    kept_keys = {(d["source"], d["page"], d["content"][:40]) for d in filtered}

    with st.expander("Retrieved Sources & Citations", expanded=False):
        if citations:
            st.markdown("**Cited in Answer**")
            for cite in citations:
                st.markdown(f"- `{cite['source']}`, **p. {cite['page']}**")
            st.divider()

        if not retrieved:
            st.info("No document chunks were retrieved for this query.")
            return

        st.markdown(f"**Retrieved Chunks (top {len(retrieved)})**")
        for idx, doc in enumerate(retrieved, start=1):
            is_kept = (doc["source"], doc["page"], doc["content"][:40]) in kept_keys
            tag = "Kept" if is_kept else "Filtered Out"
            reason = doc.get("grade_reason", "")
            reason_suffix = f" · {reason}" if reason else ""
            snippet = doc["content"].replace("<", "&lt;").replace(">", "&gt;")
            st.markdown(
                f"""
                <div class="chunk-card">
                  <strong>#{idx} {doc['source']} — p. {doc['page']}</strong>
                  &nbsp;·&nbsp;<code>cos={doc.get('similarity', 0):.3f}</code>
                  &nbsp;<code>L2²={doc.get('score', 0):.3f}</code>
                  &nbsp;·&nbsp;<em>{tag}{reason_suffix}</em>
                  <div style="margin-top:0.35rem; white-space:pre-wrap;">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _index_uploaded_files(uploaded_files: list[Any]) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_paths: list[Path] = []
        for uploaded in uploaded_files:
            dest = Path(tmp_dir) / uploaded.name
            dest.write_bytes(uploaded.getbuffer())
            saved_paths.append(dest)

        with st.spinner("Extracting text, chunking, and building FAISS index..."):
            stats = build_vectorstore(saved_paths)

    st.session_state.indexed_sources = [f.name for f in uploaded_files]
    st.sidebar.success(
        f"Indexed {stats['total_files']} PDF(s) · "
        f"{stats['total_pages']} pages · "
        f"{stats['total_chunks']} chunks ({stats['elapsed_seconds']:.2f}s)"
    )


def _index_sample_pdf() -> None:
    if not SAMPLE_PDF_FILE.exists():
        st.sidebar.error(f"Sample PDF not found at {SAMPLE_PDF_FILE}.")
        return
    with st.spinner("Indexing sample_ai_notes.pdf..."):
        stats = build_vectorstore([SAMPLE_PDF_FILE])
    st.session_state.indexed_sources = [SAMPLE_PDF_FILE.name]
    st.sidebar.success(
        f"Loaded sample PDF · "
        f"{stats['total_pages']} pages · "
        f"{stats['total_chunks']} chunks ({stats['elapsed_seconds']:.2f}s)"
    )


def main() -> None:
    _init_session_state()
    prompt_manager = PromptManager()
    available_prompts = prompt_manager.list_prompts(include_internal=False)
    prompt_by_label = {p.name: p for p in available_prompts}

    # Sidebar: Document Ingestion & Prompt Controls
    with st.sidebar:
        st.title("CiteGraph RAG")
        st.caption(f"LangGraph · FAISS · {LLM_MODEL}")

        if get_google_api_key():
            st.success("GOOGLE_API_KEY detected", icon="✅")
        else:
            st.warning(
                "GOOGLE_API_KEY not set. Retrieval & fallback still run locally, "
                "but generation requires a key in `.env`.",
                icon="⚠️",
            )

        st.subheader("1. Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        col_idx, col_sample = st.columns(2)
        with col_idx:
            if st.button(
                "Process & Index Documents",
                type="primary",
                disabled=not uploaded_files,
                use_container_width=True,
            ):
                _index_uploaded_files(uploaded_files)
        with col_sample:
            if st.button("Load Sample PDF", use_container_width=True):
                _index_sample_pdf()

        if vectorstore_exists(VECTORSTORE_PATH):
            sources_note = (
                ", ".join(st.session_state.indexed_sources)
                if st.session_state.indexed_sources
                else "persisted index ready"
            )
            st.caption(f"Index status: Ready ({sources_note})")
        else:
            st.caption("Index status: Not built yet. Upload PDFs or load the sample PDF.")

        st.divider()
        st.subheader("2. Prompt Mode")
        selected_label = st.selectbox(
            "Select template",
            options=list(prompt_by_label.keys()),
            index=0,
        )
        active_prompt = prompt_by_label[selected_label]
        st.caption(
            f"**v{active_prompt.version}** (library v{prompt_manager.library_version}) — "
            f"{active_prompt.description}"
        )

        with st.expander("Inspect active prompt template"):
            st.markdown("**System Instruction**")
            st.code(active_prompt.system_instruction, language="text")
            st.markdown("**User Template**")
            st.code(active_prompt.user_template, language="text")

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Main Area: Chat Interface
    st.header("Multi-Document RAG Assistant")
    st.caption(
        "Ask questions across indexed PDFs. Every answer passes through a stateful "
        "LangGraph workflow: Retrieve → Grade → [Generate | Fallback]."
    )

    if not st.session_state.messages:
        st.info(
            "Try asking: *\"What chunk size and overlap does RAG use?\"*, "
            "*\"Compare IndexFlatL2 and IndexHNSWFlat in FAISS.\"*, or "
            "*\"How does LangGraph prevent hallucinations?\"*"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "meta" in message:
                _render_badges(message["meta"])
                _render_sources_expander(message["meta"])

    user_query = st.chat_input("Ask a question about your indexed documents...")
    if user_query:
        if not vectorstore_exists(VECTORSTORE_PATH):
            st.warning(
                "No vector index found yet. Click **Load Sample PDF** or upload PDFs "
                "in the sidebar first."
            )
            return

        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Running CiteGraph workflow ({active_prompt.name})..."):
                try:
                    result = run_rag(user_query, mode=active_prompt.mode)
                    meta = {
                        "mode": active_prompt.mode,
                        "mode_name": active_prompt.name,
                        "latency_ms": result.get("latency_ms", 0.0),
                        "fallback_triggered": result.get("fallback_triggered", False),
                        "citations": result.get("citations", []),
                        "retrieved_docs": result.get("retrieved_docs", []),
                        "filtered_docs": result.get("filtered_docs", []),
                    }
                    answer = result.get("answer", "")
                except Exception as exc:  # noqa: BLE001
                    answer = f"Error executing RAG workflow: {exc}"
                    meta = {
                        "mode": active_prompt.mode,
                        "mode_name": active_prompt.name,
                        "latency_ms": 0.0,
                        "fallback_triggered": True,
                        "citations": [],
                        "retrieved_docs": [],
                        "filtered_docs": [],
                    }

            st.markdown(answer)
            _render_badges(meta)
            _render_sources_expander(meta)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "meta": meta}
        )


if __name__ == "__main__":
    main()
