"""
Non-agentic GraphRAG query path: embed question, vector search in Neo4j, format context, LLM answer.

Requires ``graphrag_setup.init_graphrag()`` first.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
from openai import OpenAI

import graphrag_setup as _gs

_retrieval_embed_client: OpenAI | None = None


def build_embedding_input(
    user_question: str, focus_entity_id: Optional[str] = None
) -> str:
    q = user_question.strip()
    if focus_entity_id:
        return f"Entity: {focus_entity_id}\nQuestion: {q}"
    return q


def embed_for_retrieval(text: str) -> list[float]:
    global _retrieval_embed_client
    if _retrieval_embed_client is None:
        _retrieval_embed_client = OpenAI()
    r = _retrieval_embed_client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
        dimensions=768,
    )
    return r.data[0].embedding


def merge_scoped_with_global_pad(
    scoped: pd.DataFrame,
    global_df: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """
    Prefer entity-scoped rows (order preserved), then append global vector hits until ``top_k``
    unique ``chunk_id`` values. Used when MENTIONS links are sparse so scoped search returns
    fewer rows than ``top_k`` even though other chunks answer the question.
    """
    if scoped is None or scoped.empty:
        return (
            global_df.head(top_k)
            if global_df is not None and not global_df.empty
            else pd.DataFrame()
        )
    if global_df is None or global_df.empty:
        return scoped.head(top_k)
    if "chunk_id" not in scoped.columns or "chunk_id" not in global_df.columns:
        return scoped.head(top_k)
    seen = set(scoped["chunk_id"].astype(str).tolist())
    extra = global_df[~global_df["chunk_id"].astype(str).isin(seen)]
    merged = pd.concat([scoped, extra], ignore_index=True)
    return merged.head(top_k)


def fetch_graphrag_chunk_context(
    embedding: list[float],
    *,
    index_name: str = "chunk_embeddings",
    top_k: int = 8,
) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before fetch_graphrag_chunk_context().")
    _gs.ensure_chunk_vector_index()
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=_gs.retrieval_queries["retrieve_graphrag_chunks"],
        parameters={
            "index_name": index_name,
            "top_k": top_k,
            "embedding": embedding,
        },
    )


def fetch_graphrag_chunk_context_entity_scoped(
    seed_entity_id: str,
    embedding: list[float],
    *,
    index_name: str = "chunk_embeddings",
    top_k: int = 8,
    candidate_k: int | None = None,
) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError(
            "Call init_graphrag() before fetch_graphrag_chunk_context_entity_scoped()."
        )
    _gs.ensure_chunk_vector_index()
    if candidate_k is None:
        candidate_k = min(256, max(96, top_k * 24))
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=_gs.retrieval_queries["retrieve_vector_chunks_entity_scoped"],
        parameters={
            "index_name": index_name,
            "candidate_k": candidate_k,
            "top_k": top_k,
            "embedding": embedding,
            "seed_entity_id": seed_entity_id,
        },
    )


def dataframe_to_context_records(df: pd.DataFrame) -> list[dict]:
    if df is None or df.empty:
        return []
    return [dict(r) for r in df.to_dict(orient="records")]


def format_context_for_llm(records: list[dict]) -> str:
    if not records:
        return "(No chunks were retrieved.)"
    parts: list[str] = []
    for r in records:
        body = (r.get("chunk_text") or r.get("text") or "").strip()
        if body:
            parts.append(body)
    return "\n\n---\n\n".join(parts) if parts else "(No chunk text in retrieved rows.)"


def answer_with_context(
    question: str, context_block: str, *, model: str = "gpt-4o"
) -> str:
    client = OpenAI()
    user_content = (
        "Use only the following context to answer. If the answer is not in the context, say you do not know. "
        "Answer in plain prose only—do not cite sources, chunk ids, or document names.\n"
        "Address every part of the question. Include relevant names, dates, locations, and roles from the context. "
        "Be concise: no long tangents or unrelated background unless the question asks for it.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question.strip()}"
    )
    r = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise assistant for internal engineering handbook questions. "
                    "Do not include citations or source references. "
                    "Give complete but concise factual answers aligned with the question."
                ),
            },
            {"role": "user", "content": user_content},
        ],
        temperature=0,
    )
    return (r.choices[0].message.content or "").strip()
