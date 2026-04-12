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


def fetch_graphrag_chunk_context(
    embedding: list[float],
    *,
    index_name: str = "chunk_embeddings",
    top_k: int = 10,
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
    top_k: int = 10,
) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError(
            "Call init_graphrag() before fetch_graphrag_chunk_context_entity_scoped()."
        )
    _gs.ensure_chunk_vector_index()
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=_gs.retrieval_queries["retrieve_vector_chunks_entity_scoped"],
        parameters={
            "index_name": index_name,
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
