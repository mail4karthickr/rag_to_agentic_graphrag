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
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

import graphrag_retrieval as gr
import graphrag_setup as gs

DEFAULT_AGENT_CHAT_MODEL = "claude-sonnet-4-6"


def default_agent_chat_model() -> str:
    """Model id for ``TechCorpGraphRagAgent``; override with env ``AGENT_CHAT_MODEL``."""
    load_dotenv()
    return (os.getenv("AGENT_CHAT_MODEL") or DEFAULT_AGENT_CHAT_MODEL).strip()


def _require_anthropic_api_key() -> str:
    load_dotenv()
    key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    if not key or key == "your-anthropic-api-key-here":
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing or still a placeholder. Set it in `.env` (see `.env.example`). "
            "Keys: https://console.anthropic.com/"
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
* For **graph traversal** (multi-hop paths, reporting chains, “who connects to whom”, project–team–person linkage, dependencies): design **read_neo4j_cypher** queries case by case—use explicit relationship types and variable-length paths when appropriate (e.g. `-[:REPORTS_TO*0..15]->`, `-[:WORKS_ON*1..3]-`), constrained labels (`:Person`, `:Team`, …). For **reporting chains**, **RETURN each `Person`’s `name` and `role`** (and `id` if helpful) along the path, not names alone; pick the path that matches the question (e.g. to org root / CEO). You decide when the question needs the graph vs vector search alone.
* If an error or empty result is returned, refine the query (broader match, correct label/rel name from the digest, or resolve_entities to get canonical **id** values) and retry.

If using a tool that does NOT require writing a Cypher query, you do not need the database schema for that step—but you may still combine chunk search with Cypher in the same turn sequence.

When answering questions about the handbook and org context:
* Answers must be grounded only in tool output and context you retrieved
* Do not include citations, source titles, chunk ids, document names, or bracketed references in your final answer—reply in plain prose only

For **resolve_entities** (full-text entity lookup):
* Pass a **phrase that literally appears in the user question** (or a clear synonym you still treat as one lookup), e.g. a person’s full name or team name. The tool cannot resolve **pronouns** or **anaphora** (“that person”, “their manager”, “the VP”)—those refer to someone you only know **after** you query the graph or read context. So a question like “Who does **Arjun Reddy** report to, and who does **that person** report to?” contains **one** explicit entity string (**Arjun Reddy**); resolving that is correct, then use **read_neo4j_cypher** (or another hop) to find who “that person” is.
* If the user names **several** distinct people, teams, or projects, you may call **resolve_entities** once per distinct name when you need canonical **id**s (e.g. comparing two people). Do not invent extra phrases that do not appear in the question unless you are disambiguating after a failed lookup.

For **search_handbook_chunks** (vector retrieval):
* Use for narrative, definitions, incidents, and prose that may not be fully modeled as graph edges.
* If the question is about a **specific team, person, project, product, or vendor**, call **resolve_entities** first with a short phrase, pick the best-matching entity **id**, then call **search_handbook_chunks** with **seed_entity_id** when chunk context helps.
* For broad or cross-cutting questions (e.g. "summarize all incidents in 2024"), you may omit **seed_entity_id** and rely on the question text alone.

For **entity_neighborhood**: use for quick one-hop inspection around known entity ids; for longer chains prefer a single **read_neo4j_cypher** path query.

For your final answer to the user (after tools, if any):
* Address every part of the question (including clauses joined with "and").
* Include concrete facts from retrieved text that are relevant: dates, names, locations, roles, versions, team names—omitting requested facts is worse than being slightly verbose.
* Stay concise: avoid long background, unrelated sections, funding history, or product vision unless the question clearly asks for them; prefer a short paragraph or a few tight sentences over an essay.
* If the question is narrowly factual, lead with the direct answer first.

**Grounding and precision (reduces wrong extras and wrong titles):**
* Do **not** name tools, frameworks, vendors, or products (e.g. a specific HTTP library or GraphQL server) unless that exact detail appears in **tool output you relied on** for this answer. If evidence does not mention it, **omit** it—never fill gaps from general knowledge.
* For **reporting chains** (“who reports to whom” up to CEO / full chain): use **resolve_entities** for the anchor person’s id, then **read_neo4j_cypher** with a query **you write** to traverse `REPORTS_TO` and **RETURN ordered steps with `name` and `role`** from each `:Person` node. **Use those roles verbatim** in the final answer. If any `role` is empty in the result, use **search_handbook_chunks** for that person—do **not** guess titles.
* For other **org structure** questions, state titles **exactly** as in handbook text or **Cypher RETURN** fields; do **not** paraphrase “Manager” vs “Team Lead”.
* For **“who is involved” / team lists** for a **named project or initiative**, anchor the list to evidence that **explicitly ties** those people or teams to that name; include **secondary contributors** (e.g. shared services, sync/migration owners) when chunks or graph results link them to the same project—do not drop them if the text ties them to it.
* If the user asks for **“all”**, **“every”**, or a **complete** list of problems/incidents/issues in a scope, **merge** facts from **every** relevant chunk and query result in the turn before answering—include **each** distinct issue the evidence mentions (including smaller or follow-on items), not only the first narrative block you see.
* For **reliability, incidents, or “who should be in the meeting”**, include **customer- or revenue-facing** leadership when the handbook connects the situation to **named customers, accounts, or sales context**—not only engineering and product."""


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
    top_k: int = 8,
    index_name: str = "chunk_embeddings",
) -> str:
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    gs.ensure_chunk_vector_index()
    text = gr.build_embedding_input(question.strip(), focus_entity_id=seed_entity_id)
    emb = gr.embed_for_retrieval(text)
    if seed_entity_id:
        df_scoped = gr.fetch_graphrag_chunk_context_entity_scoped(
            seed_entity_id.strip(), emb, index_name=index_name, top_k=top_k
        )
        df_global = gr.fetch_graphrag_chunk_context(
            emb, index_name=index_name, top_k=top_k
        )
        df = gr.merge_scoped_with_global_pad(df_scoped, df_global, top_k)
    else:
        df = gr.fetch_graphrag_chunk_context(emb, index_name=index_name, top_k=top_k)
    recs = gr.dataframe_to_context_records(df)
    return gr.format_context_for_llm(recs)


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
        description='Optional map for Cypher parameters, e.g. {"person_key": "Arjun Reddy"} for $person_key in cypher.',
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
        8,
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
                "get_neo4j_schema_digest first if labels or relationship types are unknown."
            ),
            func=_read_cypher,
            args_schema=ReadCypherInput,
        ),
        StructuredTool.from_function(
            name="search_handbook_chunks",
            description=(
                "Vector-search handbook chunks. For team/person/project questions, call resolve_entities first "
                "and pass seed_entity_id: scoped hits are returned first; if fewer than top_k match the entity "
                "(sparse MENTIONS links), the rest are filled from global vector search (deduped)."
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
            description="One-hop triples around the given domain entity ids (for graph context).",
            func=_entity_neighborhood,
            args_schema=NeighborhoodInput,
        ),
    ]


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


def _print_tool_activity(messages: list, start_index: int) -> None:
    """Print only model tool calls and tool results (compact), not full message bodies."""
    from langchain_core.messages import AIMessage, ToolMessage

    for m in messages[start_index:]:
        if isinstance(m, AIMessage):
            calls = getattr(m, "tool_calls", None) or []
            for tc in calls:
                name, arg_s = _tool_call_preview(tc)
                print(f"  → {name}  {arg_s}", flush=True)
        elif isinstance(m, ToolMessage):
            name = getattr(m, "name", None) or "tool"
            content = m.content
            body = content if isinstance(content, str) else str(content)
            print(f"  ← {name}  ({len(body)} chars)", flush=True)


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


class TechCorpGraphRagAgent:
    """
    Reusable LangGraph ReAct agent over the TechCorp GraphRAG Neo4j graph.

    Uses **Anthropic Claude** (default ``claude-sonnet-4-6``, overridable via env ``AGENT_CHAT_MODEL``)
    and ``ANTHROPIC_API_KEY`` in ``.env``.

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
        tool_list = list(tools) if tools is not None else _build_default_tools()
        if extra_tool_builder:
            tool_list.extend(extra_tool_builder())

        resolved_model = (model or default_agent_chat_model()).strip()
        llm = ChatAnthropic(
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            anthropic_api_key=_require_anthropic_api_key(),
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
        from langchain_core.messages import HumanMessage, ToolMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)
        last_n = 0
        tool_events: list[tuple[Optional[str], str]] = []
        final_state: dict = {}
        if print_tools:
            print("\n🔧 Tools (compact)\n", flush=True)
        for state in self._app.stream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n and print_tools:
                _print_tool_activity(msgs, last_n)
            for m in msgs[last_n:]:
                if isinstance(m, ToolMessage):
                    c = m.content
                    if isinstance(c, str) and c.strip():
                        name = getattr(m, "name", None)
                        tool_events.append((name, c.strip()))
            last_n = len(msgs)
        if print_tools:
            print("", flush=True)
        return _final_text_from_invoke_result(final_state), tool_events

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
            return _final_text_from_invoke_result(result)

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
        return _final_text_from_invoke_result(final_state)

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
            return _final_text_from_invoke_result(result)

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
        return _final_text_from_invoke_result(final_state)
