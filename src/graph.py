"""Stateful LangGraph RAG workflow with relevance grading and grounded fallback."""

from __future__ import annotations

import json
import re
import time
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from src.config import (
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TEMPERATURE,
    RELEVANCE_DISTANCE_THRESHOLD,
    TOP_K,
    configure_logging,
    get_google_api_key,
)
from src.ingest import load_vectorstore
from src.prompt_manager import PromptManager

logger = configure_logging()

_CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]]+?),\s*p\.\s*(\d+)\]",
    re.IGNORECASE,
)

_FALLBACK_MESSAGE = (
    "I could not find enough relevant information in the uploaded documents to answer "
    "this question reliably. Please ask a question related to the indexed PDFs or upload "
    "additional source documents."
)


class RAGState(TypedDict):
    """Typed state passed through the CiteGraph LangGraph workflow."""

    question: str
    mode: str
    retrieved_docs: list[dict[str, Any]]
    filtered_docs: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    latency_ms: float
    fallback_triggered: bool


def _build_llm() -> ChatGoogleGenerativeAI | None:
    """Create a Gemini chat model instance when GOOGLE_API_KEY is available."""
    api_key = get_google_api_key()
    if not api_key:
        return None
    kwargs: dict[str, Any] = {
        "model": LLM_MODEL,
        "google_api_key": api_key,
        "max_retries": LLM_MAX_RETRIES,
    }
    # Newer Gemini 3.x models use fixed sampling defaults and ignore temperature.
    if "gemini-3" not in LLM_MODEL.lower():
        kwargs["temperature"] = LLM_TEMPERATURE
    return ChatGoogleGenerativeAI(**kwargs)


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (string or structured content blocks) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts).strip()
    return str(content).strip()


def _format_context(docs: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit source/page headers for citation grounding."""
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        blocks.append(
            f"[Excerpt {idx} | Source: {doc['source']}, p. {doc['page']}]\n{doc['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_citations(
    answer: str,
    filtered_docs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract structured, deduplicated citations from the model output."""
    seen: set[tuple[str, int]] = set()
    citations: list[dict[str, Any]] = []
    for source, page_str in _CITATION_PATTERN.findall(answer):
        key = (source.strip(), int(page_str))
        if key in seen:
            continue
        seen.add(key)
        matching_snippet = next(
            (
                doc["content"][:220].replace("\n", " ").strip()
                for doc in filtered_docs
                if doc["source"] == key[0] and int(doc["page"]) == key[1]
            ),
            "",
        )
        citations.append(
            {
                "source": key[0],
                "page": key[1],
                "snippet": matching_snippet,
            }
        )
    return citations


def _parse_grader_json(raw_text: str) -> dict[str, Any] | None:
    """Safely parse the JSON object returned by the relevance grader prompt."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("relevant"), bool):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict) and isinstance(parsed.get("relevant"), bool):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def retrieve_documents(question: str, k: int = TOP_K) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks and squared L2 distances from the persisted FAISS index."""
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search_with_score(question, k=k)
    docs: list[dict[str, Any]] = []
    for doc, score in results:
        distance = float(score)
        # For L2-normalized embeddings, cosine similarity = 1 - (d^2 / 2).
        cosine_similarity = round(max(-1.0, min(1.0, 1.0 - distance / 2.0)), 4)
        docs.append(
            {
                "content": doc.page_content,
                "source": str(doc.metadata.get("source", "unknown.pdf")),
                "page": int(doc.metadata.get("page", 0)),
                "score": round(distance, 4),
                "similarity": cosine_similarity,
            }
        )
    return docs


def retrieve_node(state: RAGState) -> dict[str, Any]:
    """Graph Node 1: Query FAISS for the top-k candidate document chunks."""
    question = state["question"]
    docs = retrieve_documents(question, k=TOP_K)
    logger.info("Retrieved %d candidate chunk(s) for query: %s", len(docs), question)
    return {"retrieved_docs": docs}


def grade_documents_node(state: RAGState) -> dict[str, Any]:
    """Graph Node 2: Filter low-relevance chunks using distance gating + optional LLM grading."""
    question = state["question"]
    retrieved_docs = state.get("retrieved_docs", [])

    # Step 1: Fast local distance threshold filter (no API cost).
    distance_passed = [
        doc for doc in retrieved_docs if doc["score"] <= RELEVANCE_DISTANCE_THRESHOLD
    ]
    if not distance_passed:
        logger.info(
            "All %d retrieved chunk(s) failed distance threshold (<= %.2f).",
            len(retrieved_docs),
            RELEVANCE_DISTANCE_THRESHOLD,
        )
        return {"filtered_docs": []}

    # Step 2: Lightweight LLM relevance check when Gemini API key is configured.
    llm = _build_llm()
    if llm is None:
        logger.warning(
            "GOOGLE_API_KEY not configured; using distance threshold grading only (%d kept).",
            len(distance_passed),
        )
        return {"filtered_docs": distance_passed}

    prompt_manager = PromptManager()
    graded_docs: list[dict[str, Any]] = []
    for doc in distance_passed:
        try:
            rendered = prompt_manager.render_prompt(
                "relevance_grader",
                question=question,
                document=doc["content"],
            )
            response = llm.invoke(
                [
                    SystemMessage(content=rendered["system_instruction"]),
                    HumanMessage(content=rendered["user_prompt"]),
                ]
            )
            parsed = _parse_grader_json(_extract_text_content(response.content))
            if parsed is None:
                logger.warning(
                    "Unparseable grader response for %s p.%d; keeping chunk by distance score.",
                    doc["source"],
                    doc["page"],
                )
                graded_docs.append({**doc, "grade_reason": "Fallback to distance gate"})
            elif parsed["relevant"]:
                graded_docs.append(
                    {**doc, "grade_reason": str(parsed.get("reason", "Relevant"))}
                )
            else:
                logger.info(
                    "Filtered out %s p.%d: %s",
                    doc["source"],
                    doc["page"],
                    parsed.get("reason", "Irrelevant"),
                )
        except Exception as exc:  # noqa: BLE001 - graceful degradation on API/rate-limit errors
            logger.warning(
                "LLM relevance grading unavailable (%s); falling back to distance gate.",
                exc,
            )
            graded_docs = distance_passed
            break

    logger.info(
        "Relevance grading kept %d / %d chunk(s).",
        len(graded_docs),
        len(retrieved_docs),
    )
    return {"filtered_docs": graded_docs}


def route_after_grading(state: RAGState) -> str:
    """Conditional edge: route to generation if relevant docs exist, else fallback."""
    if state.get("filtered_docs"):
        return "generate"
    return "fallback"


def generate_node(state: RAGState) -> dict[str, Any]:
    """Graph Node 3: Render the selected YAML prompt and generate a cited answer via Gemini."""
    mode = state.get("mode", "cited_qa")
    filtered_docs = state.get("filtered_docs", [])
    context = _format_context(filtered_docs)

    prompt_manager = PromptManager()
    rendered = prompt_manager.render_prompt(
        mode,
        context=context,
        question=state["question"],
    )

    llm = _build_llm()
    if llm is None:
        return {
            "answer": (
                "GOOGLE_API_KEY is not configured. Copy `.env.example` to `.env` and set "
                "your Gemini API key to enable generation."
            ),
            "citations": [],
            "fallback_triggered": False,
        }

    try:
        response = llm.invoke(
            [
                SystemMessage(content=rendered["system_instruction"]),
                HumanMessage(content=rendered["user_prompt"]),
            ]
        )
        answer_text = _extract_text_content(response.content)
    except Exception as exc:  # noqa: BLE001 - surface clean user-facing error
        logger.error("Gemini generation failed: %s", exc)
        return {
            "answer": f"Unable to generate a response from Gemini at the moment: {exc}",
            "citations": [],
            "fallback_triggered": False,
        }

    citations = _extract_citations(answer_text, filtered_docs)
    return {
        "answer": answer_text,
        "citations": citations,
        "fallback_triggered": False,
    }


def fallback_node(state: RAGState) -> dict[str, Any]:
    """Graph Node 4: Return a grounded refusal when no retrieved chunks pass grading."""
    logger.info("Fallback triggered for out-of-scope query: %s", state["question"])
    return {
        "answer": _FALLBACK_MESSAGE,
        "citations": [],
        "fallback_triggered": True,
    }


def build_rag_graph() -> Any:
    """Compile and return the stateful LangGraph RAG workflow."""
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("fallback", fallback_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)
    return workflow.compile()


_COMPILED_GRAPH = build_rag_graph()


def run_rag(question: str, mode: str = "cited_qa") -> dict[str, Any]:
    """Execute the CiteGraph RAG workflow end-to-end and return the final state dict."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    # Validate prompt mode upfront before touching vector store or LLM.
    PromptManager().get_prompt(mode)

    initial_state: RAGState = {
        "question": cleaned_question,
        "mode": mode,
        "retrieved_docs": [],
        "filtered_docs": [],
        "answer": "",
        "citations": [],
        "latency_ms": 0.0,
        "fallback_triggered": False,
    }

    start = time.perf_counter()
    final_state: dict[str, Any] = _COMPILED_GRAPH.invoke(initial_state)
    final_state["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return final_state
