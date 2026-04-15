"""
Agentic GraphRAG: LangGraph ReAct agent with read-only Neo4j tools for the TechCorp handbook graph.

Follows the tool + ``create_react_agent`` pattern from:
https://github.com/neo4j-field/pubmed-knowledge-graph-generation/blob/main/agent.py
(Here we use ``pyneoinstance`` + YAML retrieval queries instead of MCP.)
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

try:
    from . import graphrag_retrieval as gr
    from . import graphrag_setup as gs
except ImportError:  # pragma: no cover - allows running as a top-level script/module
    import graphrag_retrieval as gr
    import graphrag_setup as gs

DEFAULT_AGENT_CHAT_MODEL = "gpt-5"
DEFAULT_AGENT_GROUNDING_MODEL = "gpt-4o"


def default_agent_chat_model() -> str:
    """Model id for ``TechCorpGraphRagAgent``; override with env ``AGENT_CHAT_MODEL``."""
    load_dotenv()
    return (os.getenv("AGENT_CHAT_MODEL") or DEFAULT_AGENT_CHAT_MODEL).strip()


def default_agent_grounding_model() -> str:
    """
    Model id for grounding/check passes.

    Keep this on a GPT-4 class model by default (faster + lower cost) while the primary
    planning/tool agent uses GPT-5.
    """
    load_dotenv()
    return (os.getenv("AGENT_GROUNDING_MODEL") or DEFAULT_AGENT_GROUNDING_MODEL).strip()


def _require_openai_api_key() -> str:
    load_dotenv()
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key or key == "sk-your-openai-api-key-here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or still a placeholder. Set it in `.env` (see `.env.example`). "
            "Keys: https://platform.openai.com/api-keys"
        )
    return key


_FORBIDDEN_CYPHER = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|INSERT|LOAD\s+CSV|"
    r"GRANT|DENY|REVOKE|ALTER|FOREACH"
    r")\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a Neo4j expert that knows how to write Cypher queries to address questions about TechCorp's internal engineering handbook and organization graph.

As a Cypher expert, when writing queries:
* Call **get_neo4j_schema_digest** when you are unsure of labels or relationship types; base every **read_neo4j_cypher** query on actual schema, not guesses.
* Use **read-only** patterns: MATCH / OPTIONAL MATCH / RETURN / WITH / ORDER BY / LIMIT / CALL … read procedures only (no writes).
* **Parameterize** filters: pass values as Cypher parameters (e.g. `$name`) instead of concatenating user text into the query string.
* Use **modern Cypher property checks**: prefer `n.prop IS NULL` / `IS NOT NULL` for optional properties. Do **not** use deprecated or brittle forms such as `exists(n.prop)` or `NOT exists(r.prop)` for property existence checks.
* Keep Cypher **syntax conservative and portable**: avoid clever one-liners when a few simple `MATCH` / `WITH` steps are clearer and less error-prone.
* For **graph traversal** (multi-hop paths, reporting chains, “who connects to whom”, project–team–person linkage, dependencies): design **read_neo4j_cypher** queries case by case—use explicit relationship types and variable-length paths when appropriate (e.g. `-[:REPORTS_TO*0..15]->`, `-[:WORKS_ON*1..3]-`), constrained labels (`:Person`, `:Team`, …). For **reporting chains**, **RETURN each `Person`’s `name` and `role`** (and `id` if helpful) along the path, not names alone; pick the path that matches the question (e.g. to org root / CEO). You decide when the question needs the graph vs vector search alone.
* For traversal on noisy edges (especially `REPORTS_TO`), exclude self-loops and prefer strongest edges using available relationship properties (`canonical`, `evidence_count`, `confidence`) before returning a single canonical chain. If `canonical` is present, filter to canonical edges.
* If an error or empty result is returned, refine the query (broader match, correct label/rel name from the digest, or resolve_entities to get canonical **id** values) and retry.
* On **Cypher ClientError** or syntax-style failures, first simplify the query before retrying: reduce nesting, remove optional complexity, replace property-existence checks with `IS NULL` / `IS NOT NULL`, and verify each `WITH` only carries variables used by the next clause.

If using a tool that does NOT require writing a Cypher query, you do not need the database schema for that step—but you may still combine chunk search with Cypher in the same turn sequence.

Tool-selection policy (must be dynamic by question intent):
* First decide if the question can be answered from chunk text alone. If yes, use **search_handbook_chunks** (optionally entity-scoped) and do not run Cypher.
* Use **read_neo4j_cypher** only when the question needs graph structure: reporting lines, path traversal, cross-entity joins, ownership mapping, aggregation, counts, or multi-hop dependencies.
* For graph-heavy questions, resolve explicit names with **resolve_entities**, then write the Cypher dynamically from the question. Do not rely on fixed query templates.
* Treat **entity_neighborhood** as a lightweight debug/disambiguation aid, not primary evidence for final answers.
* For role/title-sensitive answers, verify key names and titles with **search_handbook_chunks** if Cypher results are incomplete.
* Avoid path explosion: add clear constraints and `LIMIT` in Cypher. Do not dump every possible path if one canonical answer is requested.

When answering questions about the handbook and org context:
* Answers must be grounded only in tool output and context you retrieved
* Do not include citations, source titles, chunk ids, document names, or bracketed references in your final answer—reply in plain prose only

For **resolve_entities** (full-text entity lookup):
* Pass a **phrase that literally appears in the user question** (or a clear synonym you still treat as one lookup), e.g. a person’s full name or team name. The tool cannot resolve **pronouns** or **anaphora** (“that person”, “their manager”, “the VP”)—those refer to someone you only know **after** you query the graph or read context. So a question like “Who does **Alex Kim** report to, and who does **that person** report to?” contains **one** explicit entity string (**Alex Kim**); resolving that is correct, then use **read_neo4j_cypher** (or another hop) to find who “that person” is.
* If the user names **several** distinct people, teams, or projects, you may call **resolve_entities** once per distinct name when you need canonical **id**s (e.g. comparing two people). Do not invent extra phrases that do not appear in the question unless you are disambiguating after a failed lookup.

For **search_handbook_chunks** (vector retrieval):
* Use for narrative, definitions, incidents, and prose that may not be fully modeled as graph edges.
* If the question is about a **specific team, person, project, product, or vendor**, call **resolve_entities** first with a short phrase, pick the best-matching entity **id**, then call **search_handbook_chunks** with **seed_entity_id** when chunk context helps.
* For broad or cross-cutting questions (e.g. "summarize all incidents in 2024"), you may omit **seed_entity_id** and rely on the question text alone.
* For stakeholder or recommendation questions, gather enough chunk context to cover ownership, actions, and affected stakeholders before answering.
* The tool returns a JSON array of evidence rows sorted by relevance (`score`, `relevance_score`, `text`); ground your answer in the `text` fields.

For **entity_neighborhood**: use for quick one-hop inspection around known entity ids; for longer chains prefer a single **read_neo4j_cypher** path query.

For your final answer to the user (after tools, if any):
* Address every part of the question (including clauses joined with "and").
* Include concrete facts from retrieved text that are relevant: dates, names, locations, roles, versions, team names—omitting requested facts is worse than being slightly verbose.
* Stay concise: avoid long background, unrelated sections, funding history, or product vision unless the question clearly asks for them; prefer a short paragraph or a few tight sentences over an essay.
* If the question is narrowly factual, lead with the direct answer first.
* If evidence is missing for a required part, state `unknown` for that part instead of inferring.

**Grounding and precision (reduces wrong extras and wrong titles):**
* Do **not** name tools, frameworks, vendors, or products (e.g. a specific HTTP library or GraphQL server) unless that exact detail appears in **tool output you relied on** for this answer. If evidence does not mention it, **omit** it—never fill gaps from general knowledge.
* For **reporting chains** (“who reports to whom” up to CEO / full chain): use **resolve_entities** for the anchor person’s id, then **read_neo4j_cypher** with a query **you write** to traverse `REPORTS_TO` and **RETURN ordered steps with `name` and `role`** from each `:Person` node. Prefer `REPORTS_TO` edges with `canonical = true` when that property exists, then highest `confidence` / `evidence_count`, and among plausible routes prefer the shortest canonical chain to the org root. **Use those roles verbatim** in the final answer. If any `role` is empty in the result, use **search_handbook_chunks** for that person—do **not** guess titles.
* If the graph returns multiple plausible paths, apply query constraints and pick the most evidence-supported path (avoid dumping all alternatives by default).
* For other **org structure** questions, state titles **exactly** as in handbook text or **Cypher RETURN** fields; do **not** paraphrase “Manager” vs “Team Lead”.
* For **“who is involved” / team lists** for a **named project or initiative**, anchor the list to evidence that **explicitly ties** those people or teams to that name; include contributors only when chunks or graph results link them to the same project or decision scope. Do not broaden the list with executives, QA, product, or adjacent collaborators unless the retrieved evidence explicitly says they are part of that project’s work.
* If the user asks for **“all”**, **“every”**, or a **complete** list of problems/incidents/issues in a scope, **merge** facts from **every** relevant chunk and query result in the turn before answering—include **each** distinct issue the evidence mentions (including smaller or follow-on items), not only the first narrative block you see. Do not assume formal incident records are exhaustive if retrieved chunks describe additional recurring or customer-specific technical problems.
* For **stakeholder or recommendation questions**, prefer the **smallest evidence-backed participant set** that covers ownership, action items, and directly affected accountability roles. If retrieved evidence ties the scope to customer escalations, account risk, or business impact, include the relevant customer-facing owner as well. Exclude optional or adjacent participants unless the evidence shows a direct responsibility, incident role, or decision authority for the scope. Do not use generic project membership alone as a reason to include someone, and do not add likely stakeholders from general intuition."""


def _df_to_json_records(df: Any) -> str:
    if df is None or getattr(df, "empty", False):
        return "[]"
    return json.dumps(df.to_dict(orient="records"), indent=2, default=str)


def _assert_read_only_cypher(cypher: str) -> None:
    q = cypher.strip()
    if not q:
        raise ValueError("Empty Cypher string.")
    core = q.rstrip().rstrip(";")
    if ";" in core:
        raise ValueError("Only a single Cypher statement is allowed (no semicolon-separated batches).")
    if _FORBIDDEN_CYPHER.search(core):
        raise ValueError(
            "Write or admin-style Cypher is not allowed. Use MATCH / RETURN / CALL to read-only procedures only."
        )


def _schema_digest() -> str:
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    db = gs.db_info["database"]
    labels = gs.graph.execute_read_query(
        "CALL db.labels() YIELD label RETURN collect(label) AS labels", database=db
    )
    rels = gs.graph.execute_read_query(
        "CALL db.relationshipTypes() YIELD relationshipType AS rt RETURN collect(rt) AS types",
        database=db,
    )
    parts = [f"Labels: {labels.to_dict(orient='records')}", f"Relationship types: {rels.to_dict(orient='records')}"]
    return "\n".join(parts)


def _read_cypher(cypher: str, parameters: Optional[dict[str, Any]] = None) -> str:
    _assert_read_only_cypher(cypher)
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    df = gs.graph.execute_read_query(
        cypher.strip(),
        database=gs.db_info["database"],
        parameters=parameters if parameters else None,
    )
    return _df_to_json_records(df)


def _search_handbook_chunks(
    question: str,
    seed_entity_id: Optional[str] = None,
    top_k: int = 10,
    index_name: str = "chunk_embeddings",
) -> str:
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    gs.ensure_chunk_vector_index()
    q = question.strip()
    text = gr.build_embedding_input(q, focus_entity_id=seed_entity_id)
    emb = gr.embed_for_retrieval(text)
    candidate_k = gr.default_candidate_k(top_k)
    hybrid_records: list[dict[str, Any]]
    if seed_entity_id:
        df_scoped = gr.fetch_graphrag_chunk_context_entity_scoped(
            seed_entity_id.strip(),
            emb,
            index_name=index_name,
            top_k=candidate_k,
            candidate_k=max(candidate_k, top_k * 12),
        )
        df_global = gr.fetch_graphrag_chunk_context(
            emb, index_name=index_name, top_k=candidate_k
        )
        df = gr.merge_scoped_with_global_pad(df_scoped, df_global, candidate_k)
        hybrid_records = gr.dataframe_to_context_records(df)
    else:
        df_vec = gr.fetch_graphrag_chunk_context(
            emb, index_name=index_name, top_k=candidate_k
        )
        vec_records = gr.dataframe_to_context_records(df_vec)
        lucene_q = gr.question_to_lucene_query(q)
        df_ft = gr.fetch_graphrag_chunk_context_fulltext(
            lucene_q, limit=max(24, candidate_k // 2)
        )
        ft_records = gr.dataframe_to_context_records(df_ft)
        hybrid_records = gr.merge_vector_and_fulltext_records(vec_records, ft_records)
    evidence_pack = gr.build_evidence_pack_from_context_records(
        q,
        hybrid_records,
        source="search_handbook_chunks",
        budget=top_k,
        seed_entity_id=seed_entity_id.strip() if seed_entity_id else None,
    )
    rows = [
        {
            "chunk_id": item.get("chunk_id"),
            "score": item.get("score"),
            "weighted_overlap": item.get("weighted_overlap"),
            "relevance_score": item.get("relevance_score"),
            "text": item.get("text"),
            "entity_ids": item.get("entity_ids") or [],
        }
        for item in (evidence_pack.get("items") or [])
    ]
    return json.dumps(rows, ensure_ascii=True)


def _resolve_entities(phrase: str, top_k: int = 8, index_name: str = "entity_names") -> str:
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    q = gs.retrieval_queries.get("resolve_entities_fulltext")
    if not q:
        raise RuntimeError("pyneoinstance_config.yaml missing retrieval_queries.resolve_entities_fulltext")
    df = gs.graph.execute_read_query(
        database=gs.db_info["database"],
        query=q,
        parameters={"index_name": index_name, "lucene_q": phrase.strip(), "top_k": top_k},
    )
    return _df_to_json_records(df)


def _entity_neighborhood(entity_ids: list[str], limit: int = 40) -> str:
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    q = gs.retrieval_queries.get("graph_one_hop_triples")
    if not q:
        raise RuntimeError("pyneoinstance_config.yaml missing retrieval_queries.graph_one_hop_triples")
    df = gs.graph.execute_read_query(
        database=gs.db_info["database"],
        query=q,
        parameters={"ids": entity_ids, "limit": limit},
    )
    return _df_to_json_records(df)


class ReadCypherInput(BaseModel):
    cypher: str = Field(
        ...,
        description=(
            "Single read-only Cypher statement. Use for graph traversal (variable-length paths, typed rels), "
            "aggregations, and any question best answered from nodes/relationships. Reference literals via "
            "$parameters (see parameters field), not string concatenation."
        ),
    )
    parameters: Optional[dict[str, Any]] = Field(
        None,
        description='Optional map for Cypher parameters, e.g. {"person_key": "Alex Kim"} for $person_key in cypher.',
    )


class SearchChunksInput(BaseModel):
    question: str = Field(..., description="User question or search intent for semantic chunk retrieval.")
    seed_entity_id: Optional[str] = Field(
        None,
        description=(
            "Domain entity id from resolve_entities. When set, only chunks that MENTIONS this entity are kept "
            "(after a wider vector candidate pool). Use for team/person/project-scoped questions to reduce irrelevant chunks."
        ),
    )
    top_k: int = Field(
        10,
        ge=1,
        le=50,
        description="Max chunks to return after ranking (deduped scoped+global when seed_entity_id is set).",
    )


class ResolveEntitiesInput(BaseModel):
    phrase: str = Field(..., description="Name or phrase to match against the entity full-text index.")
    top_k: int = Field(8, ge=1, le=30)


class NeighborhoodInput(BaseModel):
    entity_ids: list[str] = Field(..., description="Entity `id` values from resolve_entities or the graph.")
    limit: int = Field(40, ge=1, le=200)


def _build_default_tools() -> list:
    return [
        StructuredTool.from_function(
            name="get_neo4j_schema_digest",
            description="Return node labels and relationship types present in the database (lightweight schema).",
            func=_schema_digest,
        ),
        StructuredTool.from_function(
            name="read_neo4j_cypher",
            description=(
                "Execute one read-only Cypher query; returns JSON records. Use this whenever the answer "
                "depends on graph structure: multi-hop paths (e.g. reporting chains via REPORTS_TO), "
                "joins across entity types, counts, or patterns—not only vector search. Inspect "
                "get_neo4j_schema_digest first if labels or relationship types are unknown. "
                "Always constrain path queries (typed rels + LIMIT) to avoid noisy result sets."
            ),
            func=_read_cypher,
            args_schema=ReadCypherInput,
        ),
        StructuredTool.from_function(
            name="search_handbook_chunks",
            description=(
                "Vector-search handbook chunks and return a JSON array of ranked evidence rows "
                "with score/relevance/text. For team/person/project questions, call resolve_entities "
                "first and pass seed_entity_id: scoped hits are prioritized, with a limited global "
                "pad only when scoped evidence is sparse."
            ),
            func=_search_handbook_chunks,
            args_schema=SearchChunksInput,
        ),
        StructuredTool.from_function(
            name="resolve_entities",
            description=(
                "Full-text lookup: map an explicit phrase (e.g. a person or team name from the question) to entity ids. "
                "Does not resolve pronouns like 'that person'—use graph/Cypher after resolving the named anchor."
            ),
            func=_resolve_entities,
            args_schema=ResolveEntitiesInput,
        ),
        StructuredTool.from_function(
            name="entity_neighborhood",
            description=(
                "One-hop triples around the given domain entity ids for quick inspection/disambiguation. "
                "Prefer read_neo4j_cypher for production answers that need specific paths or constraints."
            ),
            func=_entity_neighborhood,
            args_schema=NeighborhoodInput,
        ),
    ]


def describe_default_tools() -> list[dict[str, str]]:
    """
    Return the default tool inventory as plain metadata for notebooks and docs.

    This gives instructional code a stable public helper instead of importing the
    private tool-builder directly.
    """
    tool_rows: list[dict[str, str]] = []
    for tool in _build_default_tools():
        tool_rows.append(
            {
                "name": str(getattr(tool, "name", "")).strip(),
                "description": str(getattr(tool, "description", "")).strip(),
            }
        )
    return tool_rows


def _print_new_messages(messages: list, start_index: int) -> None:
    """Print LangChain messages added since start_index (for verbose streaming)."""
    from langchain_core.messages import BaseMessage

    tail = messages[start_index:]
    if not tail:
        return
    for m in tail:
        if isinstance(m, BaseMessage) and hasattr(m, "pretty_print"):
            m.pretty_print()
        else:
            print(m, flush=True)


def _tool_call_preview(tool_call: Any) -> tuple[str, str]:
    """Return (tool_name, short args string) for logging."""
    if isinstance(tool_call, dict):
        name = tool_call.get("name") or "?"
        args = tool_call.get("args", {})
    else:
        name = getattr(tool_call, "name", None) or "?"
        args = getattr(tool_call, "args", None) or {}
    try:
        s = json.dumps(args, default=str)
    except TypeError:
        s = str(args)
    if len(s) > 240:
        s = s[:237] + "..."
    return name, s


def _compact_preview(text: str, *, limit: int = 420) -> str:
    """Single-line output preview capped to a small number of characters."""
    one_line = " ".join((text or "").split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."


def _describe_read_cypher(cypher: str) -> str:
    """Short plain-language description for logging Cypher intent."""
    q = " ".join((cypher or "").split())
    if not q:
        return "Reads from the graph (empty query)."
    labels = sorted(
        {
            m.group(1)
            for m in re.finditer(r"\([^)]*:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", q)
            if m.group(1)
        }
    )
    rel_types: set[str] = set()
    for m in re.finditer(r"\[[^\]]*:\s*`?([A-Za-z0-9_|`]+)", q):
        raw = m.group(1).replace("`", "")
        rel_types.update(part for part in raw.split("|") if part)
    bits: list[str] = []
    if "shortestPath(" in q:
        bits.append("shortest-path traversal")
    if "*" in q:
        bits.append("variable-length traversal")
    if re.search(r"\bWHERE\b", q, flags=re.IGNORECASE):
        bits.append("with filters")
    m_limit = re.search(r"\bLIMIT\s+(\d+)", q, flags=re.IGNORECASE)
    limit_s = f", LIMIT {m_limit.group(1)}" if m_limit else ""
    action = ", ".join(bits) if bits else "pattern match"
    labels_s = ", ".join(labels) if labels else "nodes"
    rel_s = ", ".join(sorted(rel_types)) if rel_types else "relationships"
    return f"Reads {labels_s} via {rel_s} ({action}{limit_s})."


def _print_tool_activity(messages: list, start_index: int) -> None:
    """Print only model tool calls and tool results (compact), not full message bodies."""
    from langchain_core.messages import AIMessage, ToolMessage

    calls_by_id: dict[str, dict[str, Any]] = {}
    for m in messages[start_index:]:
        if isinstance(m, AIMessage):
            calls = getattr(m, "tool_calls", None) or []
            for tc in calls:
                name, arg_s = _tool_call_preview(tc)
                print(f"  → {name}  {arg_s}", flush=True)
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    tc_name = tc.get("name")
                    tc_args = tc.get("args") or {}
                else:
                    tc_id = getattr(tc, "id", None)
                    tc_name = getattr(tc, "name", None)
                    tc_args = getattr(tc, "args", None) or {}
                if tc_id:
                    calls_by_id[str(tc_id)] = {"name": tc_name, "args": tc_args}
                if (tc_name or name) == "read_neo4j_cypher":
                    cypher = str((tc_args or {}).get("cypher") or "").strip()
                    if cypher:
                        print(f"    cypher: {_compact_preview(cypher, limit=500)}", flush=True)
                        print(f"    plain: {_describe_read_cypher(cypher)}", flush=True)
        elif isinstance(m, ToolMessage):
            tc_id = getattr(m, "tool_call_id", None)
            tc_meta = calls_by_id.get(str(tc_id)) if tc_id is not None else None
            name = getattr(m, "name", None) or (tc_meta or {}).get("name") or "tool"
            content = m.content
            body = content if isinstance(content, str) else str(content)
            print(f"  ← {name}  ({len(body)} chars)", flush=True)
            preview = _compact_preview(body, limit=600)
            if preview:
                print(f"    output: {preview}", flush=True)


def _final_text_from_invoke_result(result: dict) -> str:
    from langchain_core.messages import AIMessage

    messages = result.get("messages") or []
    for m in reversed(messages):
        if not isinstance(m, AIMessage):
            continue
        c = m.content
        if isinstance(c, str) and c.strip():
            return c.strip()
        if isinstance(c, list):
            parts = []
            for block in c:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            if parts:
                return "\n".join(parts).strip()
    return ""


def _message_to_text(message: Any) -> str:
    c = getattr(message, "content", "")
    if isinstance(c, str):
        return c.strip()
    if isinstance(c, list):
        parts = []
        for block in c:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return str(c).strip()


def _extract_first_json_object(text: str) -> Optional[dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return None
    candidate = s[start : end + 1]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _question_answer_style(question: str) -> str:
    q = (question or "").lower()
    if "reporting chain" in q or ("report to" in q and "who" in q):
        return "chain"
    if "customer" in q and "impact" in q:
        return "customer_impact"
    if ("people" in q or "teams" in q) and ("involved" in q or "resolving" in q or "resolution" in q):
        return "participants"
    if "who should" in q or "meeting" in q or "who must attend" in q or "who should be" in q:
        return "recommendation"
    if "all " in q or "every " in q or "full " in q or "complete " in q:
        return "exhaustive"
    return "default"


def _looks_structured_answer(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if s.startswith("{") or s.startswith("["):
        return True
    if re.search(r"['\"]?[A-Za-z_][A-Za-z0-9_ ]*['\"]?\s*:\s*\[", s):
        return True
    if re.search(r"['\"]incident['\"]\s*:", s):
        return True
    return False


def _collect_tool_events(messages: list[Any]) -> list[dict[str, Any]]:
    from langchain_core.messages import AIMessage, ToolMessage

    calls_by_id: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in getattr(m, "tool_calls", None) or []:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    tc_name = tc.get("name")
                    tc_args = tc.get("args") or {}
                else:
                    tc_id = getattr(tc, "id", None)
                    tc_name = getattr(tc, "name", None)
                    tc_args = getattr(tc, "args", None) or {}
                if tc_id:
                    calls_by_id[str(tc_id)] = {"name": tc_name, "args": tc_args}
            continue
        if isinstance(m, ToolMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            body = content.strip()
            if not body:
                continue
            tc_id = getattr(m, "tool_call_id", None)
            tc_id_s = str(tc_id) if tc_id is not None else None
            call_meta = calls_by_id.get(tc_id_s) if tc_id_s else None
            events.append(
                {
                    "name": getattr(m, "name", None) or (call_meta or {}).get("name"),
                    "content": body,
                    "tool_call_id": tc_id_s,
                    "args": (call_meta or {}).get("args") or {},
                }
            )
    return events


class TechCorpGraphRagAgent:
    """
    Reusable LangGraph ReAct agent over the TechCorp GraphRAG Neo4j graph.

    Uses **OpenAI Chat Models** (default ``gpt-5`` for the main agent, overridable via env
    ``AGENT_CHAT_MODEL``) and ``OPENAI_API_KEY`` in ``.env``.

    Expects ``init_graphrag()`` (and ingestion through step 4) to have been run in the same process.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        temperature: float = 0.0,
        system_prompt: str = SYSTEM_PROMPT,
        thread_id: str = "notebook",
        tools: Optional[list] = None,
        checkpointer: Optional[Any] = None,
        extra_tool_builder: Optional[Callable[[], list]] = None,
        max_tokens: int = 8192,
    ) -> None:
        if gs.graph is None:
            raise RuntimeError("Call graphrag_setup.init_graphrag() before TechCorpGraphRagAgent().")

        self._thread_id = thread_id
        self._checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self._last_run_metadata: dict[str, Any] = {}
        tool_list = list(tools) if tools is not None else _build_default_tools()
        if extra_tool_builder:
            tool_list.extend(extra_tool_builder())

        resolved_model = (model or default_agent_chat_model()).strip()
        grounding_model = default_agent_grounding_model().strip()
        api_key = _require_openai_api_key()
        llm = ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )
        self._grounding_enabled = (
            (os.getenv("GRAPH_GROUNDING_ENABLED") or "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self._grounding_llm = ChatOpenAI(
            model=grounding_model,
            temperature=0,
            max_tokens=2048,
            api_key=api_key,
        )
        self._app = create_react_agent(
            llm,
            tool_list,
            prompt=system_prompt,
            checkpointer=self._checkpointer,
        )

    @property
    def app(self):
        """Compiled LangGraph (for ``invoke`` / ``astream`` / ``get_graph``)."""
        return self._app

    def last_run_metadata(self) -> dict[str, Any]:
        """Metadata from the latest invoke/invoke_for_eval call."""
        return dict(self._last_run_metadata)

    def _extract_required_claims(self, question: str, draft_answer: str) -> list[str]:
        prompt = (
            "Extract only atomic factual claims required to answer the question. "
            "Do not include style or hedging language. Return strict JSON: "
            '{"claims": ["..."]}.'
        )
        message = self._grounding_llm.invoke(
            [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question.strip()}\n\n"
                        f"Draft answer:\n{draft_answer.strip()}\n"
                    ),
                },
            ]
        )
        parsed = _extract_first_json_object(_message_to_text(message)) or {}
        claims = parsed.get("claims") if isinstance(parsed, dict) else None
        if not isinstance(claims, list):
            return []
        out: list[str] = []
        for c in claims:
            s = str(c).strip()
            if s:
                out.append(s)
        return out

    def _ground_answer_with_evidence(
        self,
        question: str,
        draft_answer: str,
        evidence_pack: dict[str, Any],
    ) -> dict[str, Any]:
        evidence_texts = gr.evidence_pack_to_contexts(evidence_pack)
        answer_style = _question_answer_style(question)
        if not evidence_texts:
            return {
                "answer": "unknown",
                "supported_claim_count": 0,
                "unsupported_claim_count": 0,
                "claim_count": 0,
                "filter_dropped_count": 0,
                "used_unknown": True,
                "error": None,
            }

        claim_list: list[str] = []
        error: Optional[str] = None
        final_answer = draft_answer.strip() if draft_answer else ""
        supported_count = 0
        unsupported_count = 0

        try:
            if self._grounding_enabled:
                claim_list = self._extract_required_claims(question, draft_answer)
            if self._grounding_enabled and claim_list:
                style_rules = {
                    "chain": (
                        "Output one plain-text chain or short bullet list using the ordered evidence. "
                        "Keep names/titles exact, do not skip intermediate people, and do not add alternates."
                    ),
                    "customer_impact": (
                        "Return the affected customers and the impact in plain text or bullets. "
                        "Name specific customers when evidence gives them, and also include aggregate affected-customer "
                        "counts or phrases like 'all customers' when evidence mentions them. "
                        "If the evidence says the issue directly triggered a remediation, migration, or vendor switch, "
                        "include that consequence too. Do not replace customer impact with only internal system "
                        "or pipeline impact."
                    ),
                    "participants": (
                        "Return only the people, teams, and external parties explicitly involved in the incident or "
                        "resolution evidence. Prefer named responders and directly involved teams over adjacent owners "
                        "or project members. Do not broaden the list with unrelated teams or later incidents."
                    ),
                    "recommendation": (
                        "Return a concise attendee list with specific named people when evidence identifies them. "
                        "Prefer named owners over generic roles or team labels. "
                        "Prefer named internal owners over unnamed external stakeholders or placeholders. "
                        "Include decision-makers, budget authority, and customer-facing/accountability owners when "
                        "the evidence ties them to incidents, approvals, or escalations. "
                        "Do not include adjacent subsystem owners unless evidence ties them directly to reliability "
                        "failures, active fixes, or accountability for the scope."
                        "Include only evidence-backed reasons tied to ownership, active fixes, decision authority, "
                        "or customer/accountability impact."
                    ),
                    "exhaustive": (
                        "Return a concise plain-text or bullet summary of all distinct evidence-backed items. "
                        "Do not collapse multiple incidents/issues into one, and do not omit smaller follow-on issues "
                        "if evidence explicitly lists them. Include named owners and concrete actions when evidence "
                        "provides them, not just incident titles."
                    ),
                    "default": (
                        "Return concise plain prose or bullets that directly answer the question."
                    ),
                }
                review_prompt = (
                    "You must answer using only evidence snippets. "
                    "Given a question and candidate claims, keep only supported claims. "
                    "If required information is missing, use the literal token 'unknown'. "
                    "The final_answer must be plain prose or simple bullets, never JSON, never a Python dict/list, "
                    "never a table, and never code. "
                    "Return strict JSON with keys: final_answer, supported_claim_count, "
                    "unsupported_claim_count, unsupported_claims."
                )
                evidence_block = gr.format_evidence_pack_for_prompt(evidence_pack)
                review_message = self._grounding_llm.invoke(
                    [
                        {"role": "system", "content": review_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"Question:\n{question.strip()}\n\n"
                                f"Answer style:\n{style_rules.get(answer_style, style_rules['default'])}\n\n"
                                f"Claims:\n{json.dumps(claim_list, ensure_ascii=True)}\n\n"
                                f"Draft answer:\n{draft_answer.strip()}\n\n"
                                f"Evidence:\n{evidence_block}\n"
                            ),
                        },
                    ]
                )
                parsed = _extract_first_json_object(_message_to_text(review_message)) or {}
                final_answer = str(parsed.get("final_answer") or final_answer).strip()
                try:
                    supported_count = int(parsed.get("supported_claim_count") or 0)
                except (TypeError, ValueError):
                    supported_count = 0
                try:
                    unsupported_count = int(parsed.get("unsupported_claim_count") or 0)
                except (TypeError, ValueError):
                    unsupported_count = 0
        except Exception as e:  # pragma: no cover - provider/runtime dependent
            error = repr(e)

        filtered = gr.filter_answer_by_evidence(final_answer, evidence_texts)
        filtered_answer = (filtered.get("answer") or "").strip()
        if not filtered_answer:
            filtered_answer = "unknown"
        # Avoid collapsing strong draft answers to "unknown" due brittle overlap checks.
        if (
            filtered_answer.lower() == "unknown"
            and (draft_answer or "").strip()
            and len(evidence_texts) > 0
        ):
            filtered_answer = draft_answer.strip()

        if self._grounding_enabled and _looks_structured_answer(filtered_answer):
            rewrite_prompt = (
                "Rewrite the answer into plain prose or simple markdown bullets using only the evidence. "
                "Do not output JSON, Python dict/list syntax, tables, or code. "
                "Prefer specific named people over generic role labels when the evidence identifies them. "
                "Prefer named internal owners over unnamed external stakeholders or placeholders. "
                "If a required fact is missing, say unknown."
            )
            evidence_block = gr.format_evidence_pack_for_prompt(evidence_pack)
            rewrite_message = self._grounding_llm.invoke(
                [
                    {"role": "system", "content": rewrite_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{question.strip()}\n\n"
                            f"Current answer:\n{filtered_answer}\n\n"
                            f"Evidence:\n{evidence_block}\n"
                        ),
                    },
                ]
            )
            rewritten = _message_to_text(rewrite_message).strip()
            if rewritten and not _looks_structured_answer(rewritten):
                filtered_answer = rewritten

        claim_count = len(claim_list)
        if claim_count and supported_count <= 0 and unsupported_count <= 0:
            unsupported_count = max(0, claim_count - supported_count)
        return {
            "answer": filtered_answer,
            "supported_claim_count": supported_count,
            "unsupported_claim_count": unsupported_count,
            "claim_count": claim_count,
            "filter_dropped_count": int(filtered.get("dropped_count") or 0),
            "used_unknown": "unknown" in filtered_answer.lower(),
            "error": error,
        }

    def _build_grounded_output(
        self,
        *,
        question: str,
        draft_answer: str,
        messages: list[Any],
    ) -> tuple[str, list[tuple[Optional[str], str]], dict[str, Any]]:
        tool_events = _collect_tool_events(messages)
        evidence_pack = gr.build_evidence_pack_from_tool_events(question, tool_events)
        grounding = self._ground_answer_with_evidence(question, draft_answer, evidence_pack)
        answer = grounding.get("answer") or "unknown"

        raw_tool_traces = [
            (ev.get("name"), ev.get("content"))
            for ev in tool_events
            if (ev.get("content") or "").strip()
        ]
        self._last_run_metadata = {
            "tool_events": tool_events,
            "evidence_pack": evidence_pack,
            "grounding": grounding,
            "raw_tool_event_count": len(raw_tool_traces),
        }
        return answer, raw_tool_traces, self.last_run_metadata()

    def config(self, thread_id: Optional[str] = None) -> dict:
        return {"configurable": {"thread_id": thread_id or self._thread_id}}

    def invoke_for_eval(
        self,
        user_message: str,
        *,
        thread_id: Optional[str] = None,
        print_tools: bool = False,
    ) -> tuple[str, list[tuple[Optional[str], str]]]:
        """
        Run the agent once and return (final answer, tool traces).

        Each trace is ``(tool_name, content)`` from a ``ToolMessage`` (``tool_name`` may be
        ``None`` on older message payloads). Eval callers can keep only
        ``search_handbook_chunks`` / Cypher tool bodies for judge ``contexts`` vs dumping all tools.

        Set ``print_tools=True`` to log each tool invocation and result size while the ReAct loop runs.
        """
        from langchain_core.messages import HumanMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)
        last_n = 0
        final_state: dict = {}
        if print_tools:
            print("\n🔧 Tools (compact)\n", flush=True)
        for state in self._app.stream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n and print_tools:
                _print_tool_activity(msgs, last_n)
            last_n = len(msgs)
        if print_tools:
            print("", flush=True)
        draft = _final_text_from_invoke_result(final_state)
        messages = list(final_state.get("messages") or [])
        answer, tool_events, _ = self._build_grounded_output(
            question=user_message.strip(),
            draft_answer=draft,
            messages=messages,
        )
        return answer, tool_events

    def invoke(
        self,
        user_message: str,
        *,
        thread_id: Optional[str] = None,
        verbose: bool = False,
        print_tools: bool = False,
    ) -> str:
        from langchain_core.messages import HumanMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)

        if not verbose and not print_tools:
            result = self._app.invoke(payload, config=cfg)
            draft = _final_text_from_invoke_result(result)
            messages = list(result.get("messages") or [])
            answer, _, _ = self._build_grounded_output(
                question=user_message.strip(),
                draft_answer=draft,
                messages=messages,
            )
            return answer

        if verbose:
            print("--- Agent run (verbose): streaming graph state ---\n", flush=True)
        elif print_tools:
            print("\n🔧 Tools (compact)\n", flush=True)
        last_n = 0
        final_state: dict = {}
        for state in self._app.stream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n:
                if verbose:
                    _print_new_messages(msgs, last_n)
                elif print_tools:
                    _print_tool_activity(msgs, last_n)
                last_n = len(msgs)
        if verbose:
            print("\n--- End tool / model steps ---\n", flush=True)
        elif print_tools:
            print("", flush=True)
        draft = _final_text_from_invoke_result(final_state)
        messages = list(final_state.get("messages") or [])
        answer, _, _ = self._build_grounded_output(
            question=user_message.strip(),
            draft_answer=draft,
            messages=messages,
        )
        return answer

    async def ainvoke(
        self,
        user_message: str,
        *,
        thread_id: Optional[str] = None,
        verbose: bool = False,
        print_tools: bool = False,
    ) -> str:
        from langchain_core.messages import HumanMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)

        if not verbose and not print_tools:
            result = await self._app.ainvoke(payload, config=cfg)
            draft = _final_text_from_invoke_result(result)
            messages = list(result.get("messages") or [])
            answer, _, _ = self._build_grounded_output(
                question=user_message.strip(),
                draft_answer=draft,
                messages=messages,
            )
            return answer

        if verbose:
            print("--- Agent run (verbose): streaming graph state ---\n", flush=True)
        elif print_tools:
            print("\n🔧 Tools (compact)\n", flush=True)
        last_n = 0
        final_state: dict = {}
        async for state in self._app.astream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n:
                if verbose:
                    _print_new_messages(msgs, last_n)
                elif print_tools:
                    _print_tool_activity(msgs, last_n)
                last_n = len(msgs)
        if verbose:
            print("\n--- End tool / model steps ---\n", flush=True)
        elif print_tools:
            print("", flush=True)
        draft = _final_text_from_invoke_result(final_state)
        messages = list(final_state.get("messages") or [])
        answer, _, _ = self._build_grounded_output(
            question=user_message.strip(),
            draft_answer=draft,
            messages=messages,
        )
        return answer
