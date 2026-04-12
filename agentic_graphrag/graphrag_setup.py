"""
Neo4j + pyneoinstance YAML wiring for the GraphRAG tutorial.

Call ``init_graphrag()`` once (from the notebook) before other graphrag_* modules.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pyneoinstance import Neo4jInstance, load_yaml_file

# Populated by init_graphrag()
graph: Optional[Neo4jInstance] = None
db_info: dict[str, Any] = {}
constraints: dict[str, Any] = {}
indexes: dict[str, Any] = {}
node_load_queries: dict[str, Any] = {}
relationship_load_queries: dict[str, Any] = {}
processing_queries: dict[str, Any] = {}
retrieval_queries: dict[str, Any] = {}

# Set True after ensure_chunk_vector_index() succeeds (reset in init_graphrag).
_chunk_vector_index_ensured: bool = False


def agentic_graphrag_dir() -> Path:
    """Resolve the ``agentic_graphrag/`` folder whether cwd is repo root or that folder."""
    cwd = Path.cwd().resolve()
    if cwd.name == "agentic_graphrag":
        return cwd
    ag = cwd / "agentic_graphrag"
    if ag.is_dir():
        return ag
    return cwd


def default_pyneoinstance_yaml_path() -> Path:
    return agentic_graphrag_dir() / "pyneoinstance_config.yaml"


def init_graphrag(*, yaml_path: Optional[str | Path] = None) -> None:
    """
    Load .env, parse ``pyneoinstance_config.yaml``, open Neo4j driver, and set module-level
    ``graph``, ``db_info``, and query maps used across the pipeline.
    """
    global graph, db_info, constraints, indexes
    global node_load_queries, relationship_load_queries, processing_queries, retrieval_queries
    global _chunk_vector_index_ensured

    _chunk_vector_index_ensured = False
    load_dotenv()

    neo4j_uri = os.environ["NEO4J_URI"]
    neo4j_user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.environ["NEO4J_PASSWORD"]

    db_info = {
        "uri": neo4j_uri,
        "database": "neo4j",
        "user": neo4j_user,
        "password": neo4j_password,
    }

    path = Path(yaml_path) if yaml_path is not None else default_pyneoinstance_yaml_path()
    config = load_yaml_file(str(path))

    constraints = config["initializing_queries"]["constraints"]
    indexes = config["initializing_queries"]["indexes"]
    node_load_queries = config["loading_queries"]["nodes"]
    relationship_load_queries = config["loading_queries"]["relationships"]
    processing_queries = config["processing_queries"]
    retrieval_queries = config["retrieval_queries"]

    graph = Neo4jInstance(
        db_info.get("uri", os.getenv("NEO4J_URI", "neo4j://localhost:7687")),
        db_info.get("user", os.getenv("NEO4J_USER", "neo4j")),
        db_info.get("password", os.getenv("NEO4J_PASSWORD", "password")),
    )


def create_constraints_and_indexes() -> None:
    """Create constraints and indexes from YAML ``initializing_queries``."""
    if graph is None:
        raise RuntimeError("Call init_graphrag() before create_constraints_and_indexes().")
    try:
        if constraints and len(constraints) > 0:
            graph.execute_write_queries(
                database=db_info["database"], queries=list(constraints.values())
            )
    except Exception as e:
        print(e)

    try:
        if indexes and len(indexes) > 0:
            graph.execute_write_queries(
                database=db_info["database"], queries=list(indexes.values())
            )
    except Exception as e:
        print(f"WARNING: index creation failed (vector / fulltext queries may break): {e}")


def ensure_chunk_vector_index() -> None:
    """
    Create the ``chunk_embeddings`` vector index if it is missing.

    ``create_constraints_and_indexes`` can fail silently for indexes on some setups; retrieval
    requires this index for ``db.index.vector.queryNodes``. Safe to call multiple times.
    """
    global _chunk_vector_index_ensured

    if graph is None:
        raise RuntimeError("Call init_graphrag() before ensure_chunk_vector_index().")
    if _chunk_vector_index_ensured:
        return

    q = indexes.get("vector_index")
    if not q or not str(q).strip():
        raise RuntimeError(
            "pyneoinstance_config.yaml missing initializing_queries.indexes.vector_index"
        )
    try:
        graph.execute_write_queries(
            database=db_info["database"], queries=[str(q).strip()]
        )
    except Exception as e:
        raise RuntimeError(
            "Could not create vector index 'chunk_embeddings' on :Chunk(embedding). "
            "Requires Neo4j 5.11+ with vector indexes. Original error: "
            f"{e}"
        ) from e
    _chunk_vector_index_ensured = True
