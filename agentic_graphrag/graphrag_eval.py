"""
Eval questions + RAGAS for GraphRAG (vector and agentic paths).

Reuses RAGAS helpers from ``rag/rag_eval.py`` (adds ``rag/`` to ``sys.path`` when needed).
RAGAS judge defaults to ``gpt-5.4`` in ``run_ragas`` (override with ``RAGAS_JUDGE_MODEL``).
Requires ``init_graphrag()`` and a populated graph with chunk embeddings + vector index.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RAG_DIR = _REPO_ROOT / "rag"
if str(_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(_RAG_DIR))

from rag_eval import (  # noqa: E402
    load_eval_questions,
    print_eval_results,
    print_ragas_per_question,
    print_ragas_summary,
    run_ragas,
)

from graphrag_retrieval import (
    answer_with_context,
    build_embedding_input,
    dataframe_to_context_records,
    embed_for_retrieval,
    fetch_graphrag_chunk_context,
    format_context_for_llm,
)


def query_graphrag(
    question: str,
    *,
    top_k: int = 10,
    index_name: str = "chunk_embeddings",
    answer_model: str = "gpt-4o",
) -> Dict[str, Any]:
    """
    One GraphRAG turn: embed question → vector search → format context → LLM answer.

    Returns the same keys as ``rag_pipeline.query_rag`` for RAGAS compatibility.
    """
    start = time.perf_counter()
    to_embed = build_embedding_input(question)
    embedding = embed_for_retrieval(to_embed)
    ctx_df = fetch_graphrag_chunk_context(embedding, index_name=index_name, top_k=top_k)
    records = dataframe_to_context_records(ctx_df)
    context_block = format_context_for_llm(records)
    answer = answer_with_context(question, context_block, model=answer_model)

    contexts: List[str] = []
    for r in records:
        body = (r.get("chunk_text") or r.get("text") or "").strip()
        if body:
            contexts.append(body)
    if not contexts and context_block:
        contexts = [context_block]

    return {
        "answer": answer,
        "contexts": contexts,
        "num_chunks": len(contexts),
        "time_ms": int((time.perf_counter() - start) * 1000),
    }


def run_graphrag_eval(
    questions: List[Dict[str, Any]],
    *,
    top_k: int = 10,
    answer_model: str = "gpt-4o",
) -> List[Dict[str, Any]]:
    """Run ``query_graphrag`` on each eval row; return rows for ``run_ragas``."""
    results: List[Dict[str, Any]] = []
    for q in questions:
        out = query_graphrag(
            q["question"], top_k=top_k, answer_model=answer_model
        )
        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "answer": out["answer"],
                "contexts": out["contexts"],
                "time_ms": out["time_ms"],
                "num_chunks": out["num_chunks"],
                "category": q["category"],
                "hops": q["hops"],
            }
        )
    return results


_CHUNK_CONTEXT_SEP = "\n\n---\n\n"


def expand_tool_traces_to_ragas_contexts(tool_traces: List[str]) -> List[str]:
    """
    Turn tool message bodies into RAGAS ``contexts`` list entries.

    Splits chunk retrieval text on the same separator used in ``format_context_for_llm`` so
    each retrieved source is one context string. Other tools (Cypher JSON, schema) stay as
    whole blocks.
    """
    contexts: List[str] = []
    for block in tool_traces:
        b = block.strip()
        if not b:
            continue
        if _CHUNK_CONTEXT_SEP in block:
            parts = [p.strip() for p in block.split(_CHUNK_CONTEXT_SEP) if p.strip()]
            contexts.extend(parts)
        else:
            contexts.append(b)
    if not contexts:
        return ["(No tool output text was captured for this question.)"]
    return contexts


def tool_events_to_ragas_traces(
    tool_events: List[tuple[Optional[str], str]],
    *,
    chunk_tool_only: bool = True,
    chunk_tool_name: str = "search_handbook_chunks",
) -> List[str]:
    """
    Pick tool bodies to feed into ``expand_tool_traces_to_ragas_contexts``.

    When ``chunk_tool_only`` is True, use only ``search_handbook_chunks`` outputs if any exist;
    otherwise fall back to all tool bodies (previous behavior). That reduces noise from schema /
    Cypher JSON in RAGAS **context_precision** while keeping recall aligned with retrieved text.
    """
    bodies = [content for _, content in tool_events]
    if not chunk_tool_only or not tool_events:
        return bodies
    chunk_bodies = [c for name, c in tool_events if name == chunk_tool_name]
    return chunk_bodies if chunk_bodies else bodies


def agentic_eval_one(
    agent: Any,
    question: Dict[str, Any],
    *,
    ragas_contexts_chunk_tool_only: bool = True,
) -> Dict[str, Any]:
    """
    Run a single eval row through an existing ``TechCorpGraphRagAgent``.

    Uses ``thread_id=question['id']`` so the checkpointer does not mix turns across questions.
    """
    t0 = time.perf_counter()
    answer, tool_events = agent.invoke_for_eval(
        question["question"], thread_id=question["id"]
    )
    tool_traces = tool_events_to_ragas_traces(
        tool_events, chunk_tool_only=ragas_contexts_chunk_tool_only
    )
    contexts = expand_tool_traces_to_ragas_contexts(tool_traces)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "id": question["id"],
        "question": question["question"],
        "ground_truth": question["ground_truth"],
        "answer": answer,
        "contexts": contexts,
        "time_ms": elapsed_ms,
        "num_chunks": len(contexts),
        "category": question["category"],
        "hops": question["hops"],
    }


def run_agentic_graphrag_eval(
    questions: List[Dict[str, Any]],
    *,
    answer_model: str = "gpt-4o",
    ragas_contexts_chunk_tool_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run ``TechCorpGraphRagAgent`` on each eval row; contexts come from tool traces.

    Uses a fresh checkpoint thread per question (``thread_id=q['id']``) so runs do not share
    message history.

    ``ragas_contexts_chunk_tool_only``: when True (default), RAGAS contexts use only
    ``search_handbook_chunks`` tool output when the agent called it; otherwise all tool
    messages are included (noisier for context_precision).
    """
    from techcorp_graphrag_agent import TechCorpGraphRagAgent

    agent = TechCorpGraphRagAgent(model=answer_model)
    return [
        agentic_eval_one(
            agent,
            q,
            ragas_contexts_chunk_tool_only=ragas_contexts_chunk_tool_only,
        )
        for q in questions
    ]
