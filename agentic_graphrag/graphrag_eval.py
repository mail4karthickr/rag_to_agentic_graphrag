"""
Eval questions + result shaping for GraphRAG (vector and agentic paths).

Loads questions via ``evaluation.llm_judge`` (repo root on ``sys.path`` when needed).
For agentic runs, tool outputs are turned into ``contexts`` for ``evaluation.LLMJudgeEvaluator``;
JSON from ``read_neo4j_cypher`` gets a short prose line (see ``augment_json_tool_contexts``).

Requires ``init_graphrag()`` and a populated graph with chunk embeddings + vector index.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RAG_DIR = _REPO_ROOT / "rag"
if str(_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(_RAG_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.llm_judge import LLMJudgeEvaluator, load_eval_questions  # noqa: E402
from rag_eval import print_eval_results  # noqa: E402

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
    top_k: int = 8,
    index_name: str = "chunk_embeddings",
    answer_model: str = "gpt-4o",
) -> Dict[str, Any]:
    """
    One GraphRAG turn: embed question → vector search → format context → LLM answer.

    Returns the same keys as ``rag_pipeline.query_rag`` for eval / LLM judge compatibility.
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
    top_k: int = 8,
    answer_model: str = "gpt-4o",
) -> List[Dict[str, Any]]:
    """Run ``query_graphrag`` on each eval row; return rows for ``LLMJudgeEvaluator``."""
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

# Tool bodies used as judge ``contexts`` when ``evidence_tools_only`` is True (fallback: all tools).
EVIDENCE_TOOL_NAMES: tuple[str, ...] = (
    "search_handbook_chunks",
    "read_neo4j_cypher",
)


def expand_tool_traces_to_contexts(tool_traces: List[str]) -> List[str]:
    """
    Turn tool message bodies into judge ``contexts`` list entries.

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


def _rows_dicts_to_prose(rows: list[dict[str, Any]]) -> str:
    """Turn Cypher/JSON table rows into one short sentence for the LLM judge."""
    if not rows:
        return ""
    if len(rows) == 1:
        d = rows[0]
        parts = [f"{k} is {v}" for k, v in d.items() if v is not None and str(v).strip()]
        return "From the knowledge graph: " + "; ".join(parts) + "."
    chunks = []
    for i, d in enumerate(rows, 1):
        parts = [f"{k}={v}" for k, v in d.items() if v is not None and str(v).strip()]
        chunks.append(f"row {i}: " + ", ".join(parts))
    return "From the knowledge graph: " + " | ".join(chunks) + "."


def augment_json_tool_contexts(contexts: List[str]) -> List[str]:
    """
    Append a plain-language line when a context is JSON from tabular tool output (e.g. Cypher
    ``RETURN`` as JSON records). Easier for the judge model than raw brackets alone.
    """
    out: List[str] = []
    for raw in contexts:
        c = raw.strip()
        if not c:
            continue
        prose: Optional[str] = None
        if c.startswith("[") or c.startswith("{"):
            try:
                data = json.loads(c)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
                prose = _rows_dicts_to_prose(data)
        if prose and prose.lower() not in c.lower():
            out.append(f"{c}\n\n{prose}")
        else:
            out.append(c)
    return out if out else contexts


def tool_events_to_evidence_traces(
    tool_events: List[tuple[Optional[str], str]],
    *,
    evidence_tools_only: bool = True,
    evidence_tool_names: tuple[str, ...] = EVIDENCE_TOOL_NAMES,
) -> List[str]:
    """
    Pick tool bodies to feed into ``expand_tool_traces_to_contexts``.

    When ``evidence_tools_only`` is True, use only outputs from ``evidence_tool_names`` (default:
    chunk search + ``read_neo4j_cypher``) when any such tool ran; otherwise fall back to all tool bodies.
    """
    bodies = [content for _, content in tool_events]
    if not evidence_tools_only or not tool_events:
        return bodies
    picked = [c for name, c in tool_events if name in evidence_tool_names]
    return picked if picked else bodies


def _is_provider_rate_limit(exc: BaseException) -> bool:
    """True for Anthropic 429 / rate_limit_error and similar wrapped errors."""
    name = type(exc).__name__
    if "RateLimit" in name:
        return True
    msg = str(exc).lower()
    if "rate_limit" in msg or "429" in msg:
        return True
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    err = getattr(exc, "error", None)
    if isinstance(err, dict) and err.get("type") == "rate_limit_error":
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict) and inner.get("type") == "rate_limit_error":
            return True
    return False


def agentic_eval_one(
    agent: Any,
    question: Dict[str, Any],
    *,
    evidence_tools_only: bool = True,
    augment_json_contexts: bool = True,
    print_tools: bool = True,
) -> Dict[str, Any]:
    """
    Run a single eval row through an existing ``TechCorpGraphRagAgent``.

    Uses ``thread_id=question['id']`` so the checkpointer does not mix turns across questions.

    ``print_tools``: when True (default), logs each tool call and result size during the run.
    Set False for silent batch evaluation (see ``run_agentic_graphrag_eval``).

    ``augment_json_contexts``: when True (default), append a prose line to JSON tabular tool output
    for the LLM judge.
    """
    t0 = time.perf_counter()
    answer, tool_events = agent.invoke_for_eval(
        question["question"],
        thread_id=question["id"],
        print_tools=print_tools,
    )
    tool_traces = tool_events_to_evidence_traces(
        tool_events, evidence_tools_only=evidence_tools_only
    )
    contexts = expand_tool_traces_to_contexts(tool_traces)
    if augment_json_contexts:
        contexts = augment_json_tool_contexts(contexts)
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
    answer_model: Optional[str] = None,
    evidence_tools_only: bool = True,
    augment_json_contexts: bool = True,
    print_tools: bool = False,
    delay_between_questions_sec: Optional[float] = None,
    max_retries_on_rate_limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Run ``TechCorpGraphRagAgent`` on each eval row; contexts come from tool traces.

    Uses a fresh checkpoint thread per question (``thread_id=q['id']``) so runs do not share
    message history.

    ``answer_model``: Claude API model id for the ReAct agent (default: env ``AGENT_CHAT_MODEL``
    or ``claude-sonnet-4-6``). Requires ``ANTHROPIC_API_KEY`` in ``.env``.

    ``evidence_tools_only``: when True (default), judge contexts prefer chunk + Cypher tool bodies;
    otherwise all tool messages are included (noisier context bundles).

    ``print_tools``: when True, logs tool usage for every question (verbose for long evals).

    ``delay_between_questions_sec``: optional pause between questions (after the first) to reduce
    Anthropic 429s. Default **0** (no pause); set env ``AGENT_EVAL_DELAY_SEC`` (e.g. ``10`` or ``20``)
    if your org hits TPM limits—**429 retries with backoff** still apply when a call is rate-limited.

    ``max_retries_on_rate_limit``: retries per question on 429 / rate limit errors, with exponential
    backoff. Default from env ``AGENT_EVAL_429_RETRIES`` (default **8**).
    """
    from techcorp_graphrag_agent import TechCorpGraphRagAgent

    delay = delay_between_questions_sec
    if delay is None:
        raw = os.getenv("AGENT_EVAL_DELAY_SEC", "0").strip()
        delay = float(raw) if raw else 0.0
    delay = max(0.0, delay)

    retries = max_retries_on_rate_limit
    if retries is None:
        raw = os.getenv("AGENT_EVAL_429_RETRIES", "8").strip()
        retries = int(raw) if raw else 8
    retries = max(1, retries)

    agent = TechCorpGraphRagAgent(model=answer_model)
    results: List[Dict[str, Any]] = []
    for i, q in enumerate(questions):
        if i > 0 and delay > 0:
            time.sleep(delay)
        for attempt in range(retries):
            try:
                results.append(
                    agentic_eval_one(
                        agent,
                        q,
                        evidence_tools_only=evidence_tools_only,
                        augment_json_contexts=augment_json_contexts,
                        print_tools=print_tools,
                    )
                )
                break
            except BaseException as e:
                if not _is_provider_rate_limit(e) or attempt >= retries - 1:
                    raise
                wait = min(120.0, 15.0 * (2**attempt))
                print(
                    f"⚠️ Rate limited on {q.get('id', '?')}; sleeping {wait:.0f}s "
                    f"(attempt {attempt + 1}/{retries})…",
                    flush=True,
                )
                time.sleep(wait)
    return results
