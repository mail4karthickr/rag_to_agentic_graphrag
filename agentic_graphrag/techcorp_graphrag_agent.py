"""
Agentic GraphRAG: LangGraph ReAct agent with read-only Neo4j tools for the TechCorp handbook graph.

Follows the tool + ``create_react_agent`` pattern from:
https://github.com/neo4j-field/pubmed-knowledge-graph-generation/blob/main/agent.py
(Here we use ``pyneoinstance`` + YAML retrieval queries instead of MCP.)
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

import graphrag_retrieval as gr
import graphrag_setup as gs

_FORBIDDEN_CYPHER = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|INSERT|LOAD\s+CSV|"
    r"GRANT|DENY|REVOKE|ALTER|FOREACH"
    r")\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a Neo4j expert that knows how to write Cypher queries to address questions about TechCorp's internal engineering handbook and organization graph.

As a Cypher expert, when writing queries:
* You must always ensure you have the data model schema to inform your queries
* If an error is returned from the database, you may refactor your query or ask the user to provide additional information
* If an empty result is returned, use your best judgement to determine if the query is correct.

If using a tool that does NOT require writing a Cypher query, you do not need the database schema.

When answering questions about the handbook and org context:
* Answers must be grounded only in tool output and context you retrieved
* Do not include citations, source titles, chunk ids, document names, or bracketed references in your final answer—reply in plain prose only

For your final answer to the user (after tools, if any):
* Address every part of the question (including clauses joined with "and").
* Include concrete facts from retrieved text that are relevant: dates, names, locations, roles, versions, team names—omitting requested facts is worse than being slightly verbose.
* Stay concise: avoid long background, unrelated sections, funding history, or product vision unless the question clearly asks for them; prefer a short paragraph or a few tight sentences over an essay.
* If the question is narrowly factual, lead with the direct answer first."""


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


def _read_cypher(cypher: str) -> str:
    _assert_read_only_cypher(cypher)
    if gs.graph is None:
        raise RuntimeError("Call init_graphrag() before using the agent.")
    df = gs.graph.execute_read_query(cypher.strip(), database=gs.db_info["database"])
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
    text = gr.build_embedding_input(question.strip(), focus_entity_id=seed_entity_id)
    emb = gr.embed_for_retrieval(text)
    if seed_entity_id:
        df = gr.fetch_graphrag_chunk_context_entity_scoped(
            seed_entity_id.strip(), emb, index_name=index_name, top_k=top_k
        )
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
    cypher: str = Field(..., description="Single read-only Cypher statement (MATCH/RETURN/CALL read procedures).")


class SearchChunksInput(BaseModel):
    question: str = Field(..., description="User question or search intent for semantic chunk retrieval.")
    seed_entity_id: Optional[str] = Field(
        None,
        description="Optional domain entity id (from resolve_entities) to scope vector hits to chunks that MENTIONS it.",
    )
    top_k: int = Field(
        10,
        ge=1,
        le=50,
        description="Number of chunks returned from the vector index (no next-chunk expansion in retrieval Cypher).",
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
            description="Run one read-only Cypher statement; results as JSON records.",
            func=_read_cypher,
            args_schema=ReadCypherInput,
        ),
        StructuredTool.from_function(
            name="search_handbook_chunks",
            description=(
                "Vector-search handbook chunks (with optional next-chunk expansion). "
                "Optionally pass seed_entity_id to restrict to chunks linked to that entity."
            ),
            func=_search_handbook_chunks,
            args_schema=SearchChunksInput,
        ),
        StructuredTool.from_function(
            name="resolve_entities",
            description="Resolve a phrase to domain entity ids using the entity full-text index.",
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

    Expects ``init_graphrag()`` (and ingestion through step 4) to have been run in the same process.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        system_prompt: str = SYSTEM_PROMPT,
        thread_id: str = "notebook",
        tools: Optional[list] = None,
        checkpointer: Optional[Any] = None,
        extra_tool_builder: Optional[Callable[[], list]] = None,
    ) -> None:
        if gs.graph is None:
            raise RuntimeError("Call graphrag_setup.init_graphrag() before TechCorpGraphRagAgent().")

        self._thread_id = thread_id
        self._checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        tool_list = list(tools) if tools is not None else _build_default_tools()
        if extra_tool_builder:
            tool_list.extend(extra_tool_builder())

        llm = ChatOpenAI(model=model, temperature=temperature)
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
    ) -> tuple[str, list[tuple[Optional[str], str]]]:
        """
        Run the agent once and return (final answer, tool traces).

        Each trace is ``(tool_name, content)`` from a ``ToolMessage`` (``tool_name`` may be
        ``None`` on older message payloads). RAGAS callers can keep only
        ``search_handbook_chunks`` rows to improve context precision vs dumping schema/Cypher JSON.
        """
        from langchain_core.messages import HumanMessage, ToolMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)
        last_n = 0
        tool_events: list[tuple[Optional[str], str]] = []
        final_state: dict = {}
        for state in self._app.stream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            for m in msgs[last_n:]:
                if isinstance(m, ToolMessage):
                    c = m.content
                    if isinstance(c, str) and c.strip():
                        name = getattr(m, "name", None)
                        tool_events.append((name, c.strip()))
            last_n = len(msgs)
        return _final_text_from_invoke_result(final_state), tool_events

    def invoke(
        self,
        user_message: str,
        *,
        thread_id: Optional[str] = None,
        verbose: bool = False,
    ) -> str:
        from langchain_core.messages import HumanMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)

        if not verbose:
            result = self._app.invoke(payload, config=cfg)
            return _final_text_from_invoke_result(result)

        print("--- Agent run (verbose): streaming graph state ---\n", flush=True)
        last_n = 0
        final_state: dict = {}
        for state in self._app.stream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n:
                _print_new_messages(msgs, last_n)
                last_n = len(msgs)
        print("\n--- End tool / model steps ---\n", flush=True)
        return _final_text_from_invoke_result(final_state)

    async def ainvoke(
        self,
        user_message: str,
        *,
        thread_id: Optional[str] = None,
        verbose: bool = False,
    ) -> str:
        from langchain_core.messages import HumanMessage

        payload = {"messages": [HumanMessage(content=user_message.strip())]}
        cfg = self.config(thread_id)

        if not verbose:
            result = await self._app.ainvoke(payload, config=cfg)
            return _final_text_from_invoke_result(result)

        print("--- Agent run (verbose): streaming graph state ---\n", flush=True)
        last_n = 0
        final_state: dict = {}
        async for state in self._app.astream(payload, config=cfg, stream_mode="values"):
            final_state = state if isinstance(state, dict) else {}
            msgs = list(final_state.get("messages") or [])
            if len(msgs) > last_n:
                _print_new_messages(msgs, last_n)
                last_n = len(msgs)
        print("\n--- End tool / model steps ---\n", flush=True)
        return _final_text_from_invoke_result(final_state)
