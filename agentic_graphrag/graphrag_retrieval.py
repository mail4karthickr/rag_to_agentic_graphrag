"""
Non-agentic GraphRAG query path: embed question, vector search in Neo4j, format context, LLM answer.

Requires ``graphrag_setup.init_graphrag()`` first.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Optional

import pandas as pd
from openai import OpenAI

try:
    from . import graphrag_setup as _gs
except ImportError:  # pragma: no cover - allows running as a top-level script/module
    import graphrag_setup as _gs

_retrieval_embed_client: OpenAI | None = None
CHUNK_CONTEXT_SEP = "\n\n---\n\n"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_INCIDENT_ID_RE = re.compile(r"\bINC-\d{4}-\d{3}\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_LOW_SIGNAL_PATTERNS = (
    "table of contents",
    "appendix",
    "end of document",
    "confidential and intended for internal use only",
    "for questions, contact the office of the cto",
)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "all",
    "any",
    "can",
    "could",
    "did",
    "does",
    "every",
    "happened",
    "how",
    "improve",
    "into",
    "list",
    "more",
    "need",
    "only",
    "question",
    "should",
    "such",
    "than",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "what",
    "when",
    "which",
    "who",
    "why",
}

_BROAD_QUESTION_TERMS = {
    "all",
    "every",
    "full",
    "complete",
    "entire",
    "involved",
    "meeting",
    "attend",
    "invite",
    "recommend",
    "reliability",
    "incident",
    "incidents",
    "problem",
    "problems",
}


def default_evidence_budget() -> int:
    raw = (os.getenv("GRAPH_EVIDENCE_BUDGET") or "8").strip()
    try:
        v = int(raw)
    except ValueError:
        v = 10
    return max(4, min(v, 20))


def suggest_evidence_budget(question: str, base_budget: Optional[int] = None) -> int:
    """
    Increase evidence budget for broader or decision-heavy questions.

    This stays generic: exhaustive questions and recommendation/stakeholder questions need
    more evidence rows than narrow factual prompts.
    """
    if base_budget is not None:
        return max(1, min(int(base_budget), 20))

    budget = default_evidence_budget()
    budget = max(4, min(budget, 20))
    q = (question or "").lower()
    tokens = set(_ordered_question_tokens(question))

    if "who should" in q or "in the meeting" in q or "who must" in q:
        return min(18, max(budget, 14))
    if "customer" in q and "impact" in q:
        return min(16, max(budget, 12))
    if ("people" in q or "teams" in q) and ("involved" in q or "resolving" in q or "resolution" in q):
        return min(16, max(budget, 12))
    if tokens & _BROAD_QUESTION_TERMS:
        return min(18, max(budget, 14))
    if "reporting chain" in q or "full chain" in q:
        return min(12, max(budget, 10))
    return budget


def _default_candidate_multiplier() -> int:
    raw = (os.getenv("GRAPH_EVIDENCE_CANDIDATE_MULTIPLIER") or "6").strip()
    try:
        v = int(raw)
    except ValueError:
        v = 6
    return max(2, min(v, 12))


def default_candidate_k(top_k: int) -> int:
    mult = _default_candidate_multiplier()
    return max(top_k, min(128, top_k * mult))


def _default_fulltext_terms() -> int:
    raw = (os.getenv("GRAPH_FULLTEXT_QUERY_TERMS") or "12").strip()
    try:
        v = int(raw)
    except ValueError:
        v = 12
    return max(4, min(v, 24))


def _default_min_relevance() -> float:
    raw = (os.getenv("GRAPH_EVIDENCE_MIN_RELEVANCE") or "0.12").strip()
    try:
        v = float(raw)
    except ValueError:
        v = 0.12
    return max(0.0, min(v, 1.0))


def _default_scoped_global_pad_limit(top_k: int) -> int:
    raw = (os.getenv("GRAPH_SCOPED_GLOBAL_PAD_LIMIT") or "").strip()
    if raw:
        try:
            v = int(raw)
        except ValueError:
            v = max(2, top_k // 3)
        return max(0, min(v, top_k))
    return max(2, top_k // 3)


def _max_evidence_chars() -> int:
    raw = (os.getenv("GRAPH_EVIDENCE_MAX_CHARS") or "1200").strip()
    try:
        v = int(raw)
    except ValueError:
        v = 1200
    return max(300, min(v, 5000))


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _is_low_signal_text(text: str) -> bool:
    t = (text or "").lower()
    return any(p in t for p in _LOW_SIGNAL_PATTERNS)


def _truncate(text: str, limit: int) -> str:
    t = _normalize_text(text)
    if len(t) <= limit:
        return t
    return t[: max(0, limit - 1)].rstrip() + "…"


def _token_set(text: str) -> set[str]:
    toks = []
    for t in _TOKEN_RE.findall((text or "").lower()):
        if len(t) > 4 and t.endswith("s"):
            t = t[:-1]
        if len(t) < 3 or t in _STOPWORDS:
            continue
        toks.append(t)
    return set(toks)


def _ordered_question_tokens(question: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in _TOKEN_RE.findall((question or "").lower()):
        if len(t) > 4 and t.endswith("s"):
            t = t[:-1]
        if len(t) < 3 or t in _STOPWORDS:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def question_to_lucene_query(question: str, *, max_terms: Optional[int] = None) -> str:
    terms_limit = _default_fulltext_terms() if max_terms is None else max_terms
    toks = _ordered_question_tokens(question)
    incident_ids = [m.group(0).upper() for m in _INCIDENT_ID_RE.finditer(question or "")]
    parts: list[str] = []
    for iid in incident_ids:
        parts.append(f'"{iid}"')
    for t in toks:
        if len(parts) >= terms_limit:
            break
        parts.append(t)
    if not parts:
        return ""
    return " OR ".join(parts)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    u = a | b
    if not u:
        return 0.0
    return len(a & b) / len(u)


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _source_priority(source: Optional[str]) -> float:
    src = (source or "").strip()
    if src == "read_neo4j_cypher":
        return 0.08
    if src == "search_handbook_chunks":
        return 0.04
    if src == "entity_neighborhood":
        return 0.02
    return 0.0


def _row_to_text(row: dict[str, Any]) -> str:
    parts = []
    for k, v in row.items():
        if v is None:
            continue
        sv = _normalize_text(str(v))
        if not sv:
            continue
        parts.append(f"{k}: {sv}")
    if not parts:
        return ""
    return "; ".join(parts)


def _normalize_tool_event(event: Any) -> dict[str, Any]:
    if isinstance(event, dict):
        return {
            "name": event.get("name"),
            "content": event.get("content"),
            "tool_call_id": event.get("tool_call_id"),
            "args": event.get("args") or {},
        }
    if isinstance(event, tuple) and len(event) == 2:
        name, content = event
        return {"name": name, "content": content, "tool_call_id": None, "args": {}}
    return {"name": None, "content": str(event), "tool_call_id": None, "args": {}}


def _candidate_relevance(
    weighted_overlap: float,
    source_score: Optional[float],
    source: Optional[str],
) -> float:
    source_boost = _source_priority(source)
    if source_score is None:
        return min(1.0, weighted_overlap + source_boost)
    # Vector search scores are generally cosine-like in [0,1].
    score = max(0.0, min(source_score, 1.0))
    return min(1.0, (0.55 * score) + (0.45 * weighted_overlap) + source_boost)


def _weighted_overlap(
    question_tokens: set[str],
    text_tokens: set[str],
    token_doc_freq: dict[str, int],
    doc_count: int,
) -> float:
    if not question_tokens or not text_tokens or doc_count <= 0:
        return 0.0
    inter = question_tokens & text_tokens
    if not inter:
        return 0.0
    weighted_hit = 0.0
    weighted_total = 0.0
    for t in question_tokens:
        df = token_doc_freq.get(t, 0)
        idf = math.log((doc_count + 1.0) / (df + 1.0)) + 1.0
        weighted_total += idf
        if t in inter:
            weighted_hit += idf
    if weighted_total <= 0:
        return 0.0
    return weighted_hit / weighted_total


def _select_with_mmr(candidates: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    remaining = list(candidates)
    while remaining and len(selected) < budget:
        best_idx = 0
        best_score = -1.0
        for idx, c in enumerate(remaining):
            novelty = 1.0
            if selected:
                novelty = 1.0 - max(
                    _jaccard(c["token_set"], s["token_set"]) for s in selected
                )
            rank_score = (0.7 * c["relevance_score"]) + (0.3 * novelty)
            if rank_score > best_score:
                best_score = rank_score
                best_idx = idx
        picked = remaining.pop(best_idx)
        picked["selection_score"] = round(best_score, 6)
        selected.append(picked)
    return selected


def _build_evidence_pack(
    *,
    question: str,
    raw_candidates: list[dict[str, Any]],
    budget: Optional[int] = None,
) -> dict[str, Any]:
    evidence_budget = budget if budget is not None else default_evidence_budget()
    evidence_budget = max(1, evidence_budget)
    question_tokens = _token_set(question)

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in raw_candidates:
        text = _normalize_text(c.get("text") or "")
        if not text:
            continue
        if _is_low_signal_text(text):
            continue
        chunk_id = _normalize_text(str(c.get("chunk_id") or ""))
        key = chunk_id.lower() if chunk_id else text.lower()
        if key in seen:
            continue
        seen.add(key)
        c["token_set"] = _token_set(text)
        deduped.append(c)

    token_doc_freq: dict[str, int] = {}
    doc_count = max(1, len(deduped))
    if question_tokens:
        for t in question_tokens:
            token_doc_freq[t] = sum(
                1 for c in deduped if t in (c.get("token_set") or set())
            )
    for c in deduped:
        c["weighted_overlap"] = round(
            _weighted_overlap(
                question_tokens,
                c.get("token_set") or set(),
                token_doc_freq,
                doc_count,
            ),
            6,
        )
        c["relevance_score"] = round(
            _candidate_relevance(
                c["weighted_overlap"],
                c.get("score"),
                c.get("source"),
            ),
            6,
        )

    min_rel = _default_min_relevance()
    filtered = [c for c in deduped if c["relevance_score"] >= min_rel]
    if len(filtered) < min(3, evidence_budget):
        filtered = deduped

    filtered.sort(
        key=lambda x: (x["relevance_score"], x.get("score") or 0.0, len(x["text"])),
        reverse=True,
    )
    selected = _select_with_mmr(filtered, evidence_budget)

    items: list[dict[str, Any]] = []
    for i, c in enumerate(selected, 1):
        items.append(
            {
                "rank": i,
                "text": c["text"],
                "source": c.get("source") or "unknown",
                "score": c.get("score"),
                "weighted_overlap": c.get("weighted_overlap"),
                "relevance_score": c.get("relevance_score"),
                "selection_score": c.get("selection_score"),
                "entity_ids": c.get("entity_ids") or [],
                "tool_call_id": c.get("tool_call_id"),
                "chunk_id": c.get("chunk_id"),
            }
        )

    total = len(raw_candidates)
    deduped_n = len(deduped)
    dedup_ratio = 0.0 if total == 0 else (1.0 - (deduped_n / total))
    usage = 0.0 if evidence_budget <= 0 else (len(items) / evidence_budget)
    return {
        "budget": evidence_budget,
        "candidate_count": total,
        "deduped_count": deduped_n,
        "dedup_ratio": round(dedup_ratio, 6),
        "selected_count": len(items),
        "budget_usage": round(usage, 6),
        "items": items,
    }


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
    *,
    max_global_pad: int | None = None,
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
    if len(scoped) >= top_k:
        return scoped.head(top_k)

    pad_limit = _default_scoped_global_pad_limit(top_k) if max_global_pad is None else max_global_pad
    if pad_limit <= 0:
        return scoped.head(top_k)

    seen = set(scoped["chunk_id"].astype(str).tolist())
    extra = global_df[~global_df["chunk_id"].astype(str).isin(seen)]
    scoped_scores = (
        scoped["score"].astype(float).tolist()
        if "score" in scoped.columns and len(scoped) > 0
        else []
    )
    if scoped_scores and "score" in extra.columns:
        min_scoped = min(scoped_scores)
        cutoff = max(0.0, min_scoped * 0.97)
        extra = extra[extra["score"].astype(float) >= cutoff]
    extra = extra.head(pad_limit)
    merged = pd.concat([scoped, extra], ignore_index=True)
    return merged.head(top_k)


def fetch_graphrag_chunk_context_fulltext(
    lucene_q: str,
    *,
    index_name: str = "chunk_text",
    limit: int = 32,
) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before fetch_graphrag_chunk_context_fulltext().")
    q = (_gs.retrieval_queries or {}).get("retrieve_chunks_fulltext")
    if not q:
        return pd.DataFrame()
    if not lucene_q.strip():
        return pd.DataFrame()
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=q,
        parameters={
            "index_name": index_name,
            "lucene_q": lucene_q.strip(),
            "limit": int(max(1, limit)),
        },
    )


def merge_vector_and_fulltext_records(
    vector_records: list[dict[str, Any]],
    fulltext_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    vector_max = max(
        (float(r.get("score")) for r in vector_records if _safe_float(r.get("score")) is not None),
        default=1.0,
    )
    full_max = max(
        (float(r.get("score")) for r in fulltext_records if _safe_float(r.get("score")) is not None),
        default=1.0,
    )

    for r in vector_records:
        chunk_id = _normalize_text(str(r.get("chunk_id") or ""))
        if not chunk_id:
            continue
        raw_score = _safe_float(r.get("score")) or 0.0
        v_norm = raw_score / max(1e-9, vector_max)
        merged[chunk_id] = {
            "chunk_id": chunk_id,
            "chunk_text": r.get("chunk_text") or r.get("text") or "",
            "score": 0.75 * v_norm,
            "vector_score": raw_score,
            "fulltext_score": 0.0,
            "document_id": r.get("document_id"),
            "document_title": r.get("document_title"),
        }

    for r in fulltext_records:
        chunk_id = _normalize_text(str(r.get("chunk_id") or ""))
        if not chunk_id:
            continue
        raw_score = _safe_float(r.get("score")) or 0.0
        f_norm = raw_score / max(1e-9, full_max)
        row = merged.get(chunk_id)
        if row is None:
            merged[chunk_id] = {
                "chunk_id": chunk_id,
                "chunk_text": r.get("chunk_text") or r.get("text") or "",
                "score": 0.45 * f_norm,
                "vector_score": 0.0,
                "fulltext_score": raw_score,
                "document_id": r.get("document_id"),
                "document_title": r.get("document_title"),
            }
            continue
        row["fulltext_score"] = max(float(row.get("fulltext_score") or 0.0), raw_score)
        row["score"] = max(
            float(row.get("score") or 0.0),
            (0.6 * (float(row.get("vector_score") or 0.0) / max(1e-9, vector_max)))
            + (0.4 * f_norm),
        )
        if not row.get("chunk_text") and (r.get("chunk_text") or r.get("text")):
            row["chunk_text"] = r.get("chunk_text") or r.get("text") or ""

    out = list(merged.values())
    out.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
    return out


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


def build_evidence_pack_from_context_records(
    question: str,
    records: list[dict[str, Any]],
    *,
    source: str = "vector_retrieval",
    budget: Optional[int] = None,
    seed_entity_id: Optional[str] = None,
) -> dict[str, Any]:
    budget = suggest_evidence_budget(question, budget)
    max_chars = _max_evidence_chars()
    cands: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        body = (r.get("chunk_text") or r.get("text") or "").strip()
        if not body:
            continue
        cands.append(
            {
                "text": _truncate(body, max_chars),
                "source": source,
                "score": _safe_float(r.get("score")),
                "entity_ids": [seed_entity_id] if seed_entity_id else [],
                "tool_call_id": None,
                "record_index": i,
                "chunk_id": _normalize_text(str(r.get("chunk_id") or "")) or None,
            }
        )
    return _build_evidence_pack(question=question, raw_candidates=cands, budget=budget)


def build_evidence_pack_from_tool_events(
    question: str,
    tool_events: list[Any],
    *,
    budget: Optional[int] = None,
) -> dict[str, Any]:
    budget = suggest_evidence_budget(question, budget)
    max_chars = _max_evidence_chars()
    raw: list[dict[str, Any]] = []
    for idx, event in enumerate(tool_events):
        ev = _normalize_tool_event(event)
        name = ev.get("name")
        content = (ev.get("content") or "").strip()
        if not name or not content:
            continue

        if name == "search_handbook_chunks":
            parsed = None
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = None

            seed_entity_id = (ev.get("args") or {}).get("seed_entity_id")
            if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                for pidx, row in enumerate(parsed):
                    text = _normalize_text(str(row.get("text") or row.get("chunk_text") or ""))
                    if not text:
                        continue
                    entity_ids = row.get("entity_ids")
                    if not isinstance(entity_ids, list):
                        entity_ids = [seed_entity_id] if seed_entity_id else []
                    raw.append(
                        {
                            "text": _truncate(text, max_chars),
                            "source": name,
                            "score": _safe_float(row.get("score")),
                            "entity_ids": entity_ids,
                            "tool_call_id": ev.get("tool_call_id"),
                            "record_index": f"{idx}:{pidx}",
                            "chunk_id": _normalize_text(str(row.get("chunk_id") or "")) or None,
                        }
                    )
                continue

            parts = [p.strip() for p in content.split(CHUNK_CONTEXT_SEP) if p.strip()]
            if not parts:
                parts = [content]
            for pidx, part in enumerate(parts):
                raw.append(
                    {
                        "text": _truncate(part, max_chars),
                        "source": name,
                        "score": None,
                        "entity_ids": [seed_entity_id] if seed_entity_id else [],
                        "tool_call_id": ev.get("tool_call_id"),
                        "record_index": f"{idx}:{pidx}",
                        "chunk_id": None,
                    }
                )
            continue

        if name in {"read_neo4j_cypher", "entity_neighborhood"}:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                if parsed and all("step" in x for x in parsed):
                    ordered = sorted(
                        parsed,
                        key=lambda d: _safe_float(d.get("step")) or 0.0,
                    )
                    parts: list[str] = []
                    for row in ordered:
                        n = _normalize_text(str(row.get("name") or row.get("id") or ""))
                        role = _normalize_text(str(row.get("role") or ""))
                        if n and role:
                            parts.append(f"{n} ({role})")
                        elif n:
                            parts.append(n)
                    if parts:
                        raw.append(
                            {
                                "text": _truncate(" -> ".join(parts), max_chars),
                                "source": name,
                                "score": None,
                                "entity_ids": [],
                                "tool_call_id": ev.get("tool_call_id"),
                                "record_index": f"{idx}:chain",
                                "chunk_id": None,
                            }
                        )
                        continue
                for pidx, row in enumerate(parsed):
                    row_text = _row_to_text(row)
                    if not row_text:
                        continue
                    raw.append(
                        {
                            "text": _truncate(row_text, max_chars),
                            "source": name,
                            "score": None,
                            "entity_ids": [],
                            "tool_call_id": ev.get("tool_call_id"),
                            "record_index": f"{idx}:{pidx}",
                            "chunk_id": None,
                        }
                    )
            elif isinstance(parsed, dict):
                row_text = _row_to_text(parsed)
                if row_text:
                    raw.append(
                        {
                            "text": _truncate(row_text, max_chars),
                            "source": name,
                            "score": None,
                            "entity_ids": [],
                            "tool_call_id": ev.get("tool_call_id"),
                            "record_index": f"{idx}:0",
                            "chunk_id": None,
                        }
                    )
            else:
                raw.append(
                    {
                        "text": _truncate(content, max_chars),
                        "source": name,
                        "score": None,
                        "entity_ids": [],
                        "tool_call_id": ev.get("tool_call_id"),
                        "record_index": f"{idx}:0",
                        "chunk_id": None,
                    }
                )
            continue

        # Non-evidence tools (schema/resolve) are intentionally excluded.

    return _build_evidence_pack(question=question, raw_candidates=raw, budget=budget)


def evidence_pack_to_contexts(evidence_pack: dict[str, Any]) -> list[str]:
    items = evidence_pack.get("items") or []
    out: list[str] = []
    for item in items:
        text = _normalize_text(str(item.get("text") or ""))
        if text:
            out.append(text)
    return out


def format_evidence_pack_for_prompt(evidence_pack: dict[str, Any]) -> str:
    items = evidence_pack.get("items") or []
    if not items:
        return "(No retrieved evidence.)"
    blocks: list[str] = []
    for i, item in enumerate(items, 1):
        src = item.get("source") or "unknown"
        call_id = item.get("tool_call_id") or "n/a"
        body = _normalize_text(str(item.get("text") or ""))
        blocks.append(f"[Evidence {i} | source={src} | call={call_id}]\n{body}")
    return CHUNK_CONTEXT_SEP.join(blocks)


def filter_answer_by_evidence(
    answer: str,
    evidence_texts: list[str],
    *,
    min_overlap_ratio: float = 0.15,
) -> dict[str, Any]:
    text = (answer or "").strip()
    if not text:
        return {
            "answer": "unknown",
            "kept_count": 0,
            "dropped_count": 0,
            "total_sentences": 0,
        }
    evidence_tokens: set[str] = set()
    for c in evidence_texts:
        evidence_tokens |= _token_set(c)
    if not evidence_tokens:
        return {
            "answer": "unknown",
            "kept_count": 0,
            "dropped_count": 0,
            "total_sentences": 0,
        }

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    kept: list[str] = []
    dropped = 0
    for s in sentences:
        stoks = _token_set(s)
        if len(stoks) <= 2:
            kept.append(s)
            continue
        ratio = len(stoks & evidence_tokens) / max(1, len(stoks))
        if ratio >= min_overlap_ratio:
            kept.append(s)
        else:
            dropped += 1
    filtered = " ".join(kept).strip()
    if not filtered:
        filtered = "unknown"
    return {
        "answer": filtered,
        "kept_count": len(kept),
        "dropped_count": dropped,
        "total_sentences": len(sentences),
    }


def format_context_for_llm(records: list[dict]) -> str:
    if not records:
        return "(No chunks were retrieved.)"
    parts: list[str] = []
    for r in records:
        body = (r.get("chunk_text") or r.get("text") or "").strip()
        if body:
            parts.append(body)
    return CHUNK_CONTEXT_SEP.join(parts) if parts else "(No chunk text in retrieved rows.)"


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
