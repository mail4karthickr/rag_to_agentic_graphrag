"""
Chunk embeddings, domain entity extraction (Instructor), and domain MERGE into Neo4j.

Requires ``graphrag_setup.init_graphrag()`` first.
"""
from __future__ import annotations

import asyncio
from math import ceil
from typing import Any, Optional, get_args

import instructor
import pandas as pd
from instructor.exceptions import (
    IncompleteOutputException,
    InstructorRetryException,
)
from openai import AsyncOpenAI
from pydantic import ValidationError

import graphrag_setup as _gs
from graphrag_lexical import get_partition
from techcorp_domain_schema import (
    ENTITY_FIELD_MAPPING,
    RELATIONSHIP_MAPPING,
    ResponseModel,
)

# Labels and rel types allowed in generated Cypher (no APOC; avoids injection).
_ALLOWED_ENTITY_LABELS = frozenset(ENTITY_FIELD_MAPPING.keys())
_ALLOWED_REL_TYPES = frozenset(t[2] for t in RELATIONSHIP_MAPPING.values())


def _cypher_merge_entity_batch(neo4j_label: str) -> str:
    if neo4j_label not in _ALLOWED_ENTITY_LABELS:
        raise ValueError(f"Disallowed Neo4j label: {neo4j_label!r}")
    return (
        "UNWIND $rows AS row\n"
        f"MERGE (n:`{neo4j_label}` {{id: row.id}})\n"
        "SET n += row.properties\n"
        "RETURN count(*) AS merged"
    )


def _cypher_merge_relationship_batch(neo_rel_type: str) -> str:
    if neo_rel_type not in _ALLOWED_REL_TYPES:
        raise ValueError(f"Disallowed relationship type: {neo_rel_type!r}")
    return (
        "UNWIND $rows AS row\n"
        "MATCH (source {id: row.source_id}), (target {id: row.target_id})\n"
        f"MERGE (source)-[r:`{neo_rel_type}`]->(target)\n"
        "SET r += row.properties\n"
        "RETURN count(*) AS merged"
    )

_embedding_client: AsyncOpenAI | None = None
_instructor_client: Any = None

system_prompt = """You are a knowledge engineer extracting structured data from TechCorp engineering handbook text.
Populate the ResponseModel from techcorp_domain_schema: all entity lists and relationship lists the schema defines.
Only extract what is explicitly stated in the chunk. Use consistent names; capture org, project, and operational relationships where the schema asks for them.
For every relationship, include the corresponding entity records in the appropriate entity lists.
Whenever the text states that one person reports to another (manager, VP, CTO, etc.), emit a **reports_to** relationship with **subordinate_ref** and **manager_ref** matching the **person_name** values you output for those people so the graph has accurate **REPORTS_TO** edges for downstream queries.
For **person_role**, copy the **full job title as written** in the text (including team or scope when given, e.g. "QA Team Lead", "Engineering Manager, QA", "VP of Engineering")—do not shorten to generic titles like "Team Lead" or "Manager" if the handbook is more specific.
**Org / roster tables:** If the chunk uses column headers such as "Team", "Manager", "Team Lead(s)" and a **team name** appears on the same row (e.g. "Quality Assurance" with Pooja as manager and Sanjay as lead), the prose may only say generic "Team Lead" or "Engineering Manager". In that case **still** set **person_role** to the **scoped** form implied by the row: e.g. **"QA Team Lead"** or **"Engineering Manager, QA"** (use the handbook team label: Quality Assurance → QA in the title). Put the plain team name in **person_team** as usual. Do not output bare **"Team Lead"** or **"Engineering Manager"** for people defined only through such a table row."""

user_prompt = """Rules:
* Follow field descriptions on ResponseModel and nested models strictly.
* For each relationship, also output the entity nodes it connects (same chunk).
* Omit unknown fields (use empty lists / omit optional fields per schema defaults).
* If nothing applies, return a ResponseModel with empty lists everywhere.
* **Reporting table rows:** When a person's role comes from a team roster row (team name + manager / team lead columns), set **person_role** to the scoped title (e.g. QA Team Lead; Engineering Manager, QA), not the generic phrase from the introductory sentence alone.

Text chunk:
{text_chunk}"""

MAX_EXTRACTION_CHARS = 28_000


def _get_embedding_client() -> AsyncOpenAI:
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = AsyncOpenAI()
    return _embedding_client


def _get_instructor_client() -> Any:
    global _instructor_client
    if _instructor_client is None:
        _instructor_client = instructor.from_openai(AsyncOpenAI())
    return _instructor_client


def get_chunks_to_embed(min_length: int = 20) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before get_chunks_to_embed().")
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=_gs.processing_queries["get_chunk_nodes_to_embed"],
        parameters={"min_length": min_length},
    )


async def create_single_chunk_embedding(
    chunk_text: str, chunk_id: str, failed_cache: list[tuple[str, str]]
) -> Optional[list[float]]:
    try:
        response = await _get_embedding_client().embeddings.create(
            model="text-embedding-3-small",
            input=chunk_text,
            encoding_format="float",
            dimensions=768,
        )
        return response.data[0].embedding
    except Exception as e:
        print(e)
        failed_cache.append((chunk_id, chunk_text))
        return None


async def create_chunk_embeddings(
    chunk_nodes_dataframe: pd.DataFrame, batch_size: int = 100
) -> list[tuple[str, list[float]]]:
    if chunk_nodes_dataframe.empty:
        print("No chunk rows to embed; skipping.")
        return []

    async def _create_embeddings_for_batch(
        batch: pd.DataFrame, failed_cache: list[tuple[str, str]]
    ) -> list[tuple[str, list[float]]]:
        tasks = [
            create_single_chunk_embedding(row["text"], row["id"], failed_cache)
            for _, row in batch.iterrows()
        ]
        embedding_results = await asyncio.gather(*tasks)
        return [
            (i, emb)
            for i, emb in zip(batch["id"], embedding_results)
            if emb is not None
        ]

    async def _create_embeddings_in_batches(
        chunk_nodes_dataframe: pd.DataFrame, batch_size: int
    ) -> tuple[list[tuple[str, list[float]]], list[tuple[str, str]]]:
        results: list[tuple[str, list[float]]] = []
        failed_cache: list[tuple[str, str]] = []
        for batch_idx, i in enumerate(range(0, len(chunk_nodes_dataframe), batch_size)):
            print(
                f"Processing batch {batch_idx + 1} of {ceil(len(chunk_nodes_dataframe) / (batch_size))}  ",
                end="\r",
            )
            if i + batch_size >= len(chunk_nodes_dataframe):
                batch = chunk_nodes_dataframe.iloc[i:]
            else:
                batch = chunk_nodes_dataframe.iloc[i : i + batch_size]
            batch_results = await _create_embeddings_for_batch(batch, failed_cache)
            results.extend(batch_results)

        return results, failed_cache

    results, failed = await _create_embeddings_in_batches(chunk_nodes_dataframe, batch_size)
    print(f"Successful chunks : {len(results)}")
    print(f"Failed chunks     : {len(failed)}")
    print("--------------------------------")
    print("Retrying failed chunks...")

    retry_df = pd.DataFrame(failed, columns=["id", "text"])
    retry_results, failed = await _create_embeddings_in_batches(retry_df, batch_size)
    print(f"Successful retries : {len(retry_results)}")
    print(f"Failed retries     : {len(failed)}")

    print("--------------------------------")
    print(
        f"Overall Success Rate : {round(len(results + retry_results) / len(chunk_nodes_dataframe) * 100, 2)}%"
    )

    return results + retry_results


def write_embeddings_to_chunks(df: pd.DataFrame) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before write_embeddings_to_chunks().")
    if df.empty:
        print("No embeddings to write.")
        return

    _gs.graph.execute_write_query_with_data(
        database=_gs.db_info["database"],
        query=_gs.processing_queries["write_embeddings_by_chunk_id"],
        data=df,
        partitions=get_partition(df, batch_size=100),
    )


def get_chunk_nodes_to_process(min_length: int = 100) -> pd.DataFrame:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before get_chunk_nodes_to_process().")
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=_gs.processing_queries["get_chunk_nodes_to_extract_entities"],
        parameters={"min_length": min_length},
    )


async def extract_entities_from_text_chunk(
    text_chunk: str, chunk_id: str, failed_cache: list[tuple[str, str]]
) -> ResponseModel | None:
    if len(text_chunk) > MAX_EXTRACTION_CHARS:
        text_for_model = (
            text_chunk[:MAX_EXTRACTION_CHARS]
            + f"\n\n[...truncated for extraction; original length {len(text_chunk)} chars]"
        )
    else:
        text_for_model = text_chunk

    client = _get_instructor_client()

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt.format(text_chunk=text_for_model)},
            ],
            response_model=ResponseModel,
            max_completion_tokens=16_384,
            max_retries=8,
        )
        return response
    except IncompleteOutputException:
        print(f"* Response output truncated. Skipping chunk {chunk_id}.")
        failed_cache.append((chunk_id, text_chunk))
        return None
    except InstructorRetryException as e:
        print(
            f"* Failed after {e.n_attempts} attempts. Skipping chunk {chunk_id}. Error: {e!r}"
        )
        failed_cache.append((chunk_id, text_chunk))
        return None
    except ValidationError as e:
        print(f"* Validation failed. Skipping chunk {chunk_id}.\nError: {e}")
        failed_cache.append((chunk_id, text_chunk))
        return None


async def extract_entities_from_chunk_nodes(
    chunk_nodes_dataframe: pd.DataFrame,
    batch_size: int = 20,
    max_concurrent: int = 10,
) -> list[tuple[str, ResponseModel]]:
    if chunk_nodes_dataframe.empty:
        print("No chunk rows to extract entities from; skipping.")
        return []

    async def _extract_batch(
        batch: pd.DataFrame, failed_cache: list[tuple[str, str]]
    ) -> list[tuple[str, ResponseModel]]:
        sem = asyncio.Semaphore(max_concurrent)

        async def _run(row: pd.Series):
            async with sem:
                return await extract_entities_from_text_chunk(
                    row["text"], row["id"], failed_cache
                )

        tasks = [_run(row) for _, row in batch.iterrows()]
        extraction_results = await asyncio.gather(*tasks)

        return [
            (i, entities)
            for i, entities in zip(batch["id"], extraction_results)
            if entities is not None
        ]

    async def _extract_in_batches(
        chunk_nodes_dataframe: pd.DataFrame, batch_size: int
    ) -> tuple[list[tuple[str, ResponseModel]], list[tuple[str, str]]]:
        results: list[tuple[str, ResponseModel]] = []
        failed_cache: list[tuple[str, str]] = []
        for batch_idx, i in enumerate(range(0, len(chunk_nodes_dataframe), batch_size)):
            print(
                f"Processing batch {batch_idx + 1} of {ceil(len(chunk_nodes_dataframe) / (batch_size))}  ",
                end="\r",
            )
            if i + batch_size >= len(chunk_nodes_dataframe):
                batch = chunk_nodes_dataframe.iloc[i:]
            else:
                batch = chunk_nodes_dataframe.iloc[i : i + batch_size]
            batch_results = await _extract_batch(batch, failed_cache)
            results.extend(batch_results)

        return results, failed_cache

    results, failed = await _extract_in_batches(chunk_nodes_dataframe, batch_size)
    print(f"Successful chunks : {len(results)}")
    print(f"Failed chunks     : {len(failed)}")
    print("--------------------------------")
    print("Retrying failed chunks...")

    retry_df = pd.DataFrame(failed, columns=["id", "text"])
    retry_results, failed = await _extract_in_batches(retry_df, batch_size)
    print(f"Successful retries : {len(retry_results)}")
    print(f"Failed retries     : {len(failed)}")

    print("--------------------------------")
    print(
        f"Overall Success Rate : {round(len(results + retry_results) / len(chunk_nodes_dataframe) * 100, 2)}%"
    )

    return results + retry_results


def _list_inner_type_name(field_info) -> str | None:
    args = get_args(field_info.annotation)
    if not args:
        return None
    inner = args[0]
    return getattr(inner, "__name__", None)


ENTITY_RELS = {
    fname
    for fname, finfo in ResponseModel.model_fields.items()
    if (n := _list_inner_type_name(finfo)) is not None and n in RELATIONSHIP_MAPPING
}
ENTITY_LABELS = {
    fname
    for fname, finfo in ResponseModel.model_fields.items()
    if (n := _list_inner_type_name(finfo)) is not None and n in ENTITY_FIELD_MAPPING
}


def prepare_entities_for_ingestion_from_response_models(
    response_models: list[tuple[str, ResponseModel]],
) -> dict[str, dict[str, pd.DataFrame]]:
    records_node_dict = {lbl: [] for lbl in ENTITY_LABELS}
    records_rel_dict = {lbl: [] for lbl in ENTITY_RELS}

    for chunk_id, response_model in response_models:
        for label in ENTITY_LABELS:
            to_add = [x.model_dump() for x in getattr(response_model, label)]
            for x in to_add:
                x.update({"chunk_id": chunk_id})
            records_node_dict[label].extend(to_add)

        for rel in ENTITY_RELS:
            to_add = [x.model_dump() for x in getattr(response_model, rel)]
            for x in to_add:
                x.update({"chunk_id": chunk_id})
            records_rel_dict[rel].extend(to_add)

    for key, value in records_node_dict.items():
        records_node_dict[key] = pd.DataFrame(value).replace({float("nan"): None})

    for key, value in records_rel_dict.items():
        records_rel_dict[key] = pd.DataFrame(value).replace({float("nan"): None})

    return {"nodes": records_node_dict, "relationships": records_rel_dict}


def _get_entity_id_field(cls) -> str:
    fields = list(cls.model_fields.keys())
    for f in fields:
        if f.endswith("_id"):
            return f
    for f in fields:
        if f.endswith("_name"):
            return f
    return fields[0]


def load_entity_nodes(nodes_dict: dict[str, pd.DataFrame]) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before load_entity_nodes().")

    for field_name, df in nodes_dict.items():
        if df is None or getattr(df, "empty", False) or len(df) == 0:
            print(f"Skipping {field_name}: no rows")
            continue

        finfo = ResponseModel.model_fields.get(field_name)
        if finfo is None:
            print(f"Skipping {field_name}: field not found in ResponseModel")
            continue
        cls = get_args(finfo.annotation)[0]
        class_name = cls.__name__

        field_map = ENTITY_FIELD_MAPPING.get(class_name, {})
        neo4j_label = class_name

        id_field = _get_entity_id_field(cls)

        rows = []
        for _, row in df.iterrows():
            row_dict = {k: v for k, v in row.to_dict().items() if v is not None}
            row_dict.pop("chunk_id", None)
            entity_id = row_dict.get(id_field)
            if not entity_id:
                continue
            properties = {
                (field_map[k] if k in field_map else k): v for k, v in row_dict.items()
            }
            rows.append(
                {
                    "label": neo4j_label,
                    "id": str(entity_id),
                    "properties": properties,
                }
            )

        if not rows:
            print(f"Skipping {field_name}: no valid id values in column '{id_field}'")
            continue

        rows_df = pd.DataFrame(rows)
        print(f"Loading {len(rows_df)} {neo4j_label} nodes...")
        # Native Cypher (no apoc.merge.node); works without the APOC plugin.
        query = _cypher_merge_entity_batch(neo4j_label)
        res = _gs.graph.execute_write_query_with_data(
            database=_gs.db_info["database"],
            data=rows_df,
            query=query,
            partitions=get_partition(rows_df, batch_size=500),
            parallel=True,
            workers=2,
        )
        print(res)


def load_entity_relationships(rels_dict: dict[str, pd.DataFrame]) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before load_entity_relationships().")

    for field_name, df in rels_dict.items():
        if df is None or getattr(df, "empty", False) or len(df) == 0:
            print(f"Skipping {field_name}: no rows")
            continue

        finfo = ResponseModel.model_fields.get(field_name)
        if finfo is None:
            print(f"Skipping {field_name}: field not found in ResponseModel")
            continue
        cls = get_args(finfo.annotation)[0]
        class_name = cls.__name__

        rel_entry = RELATIONSHIP_MAPPING.get(class_name)
        if not rel_entry:
            print(f"Skipping {field_name}: no RELATIONSHIP_MAPPING entry for '{class_name}'")
            continue

        source_field, target_field, neo_rel_type = rel_entry

        rows = []
        for _, row in df.iterrows():
            row_dict = {k: v for k, v in row.to_dict().items() if v is not None}
            row_dict.pop("chunk_id", None)
            source_id = row_dict.pop(source_field, None)
            target_id = row_dict.pop(target_field, None)
            if not source_id or not target_id:
                continue
            rows.append(
                {
                    "source_id": str(source_id),
                    "target_id": str(target_id),
                    "type": neo_rel_type,
                    "properties": row_dict,
                }
            )

        if not rows:
            print(f"Skipping {field_name}: no valid source/target values")
            continue

        rows_df = pd.DataFrame(rows)
        print(f"Loading {len(rows_df)} {neo_rel_type} relationships...")
        # Native Cypher (no apoc.merge.relationship); works without the APOC plugin.
        query = _cypher_merge_relationship_batch(neo_rel_type)
        res = _gs.graph.execute_write_query_with_data(
            database=_gs.db_info["database"],
            data=rows_df,
            query=query,
            partitions=get_partition(rows_df, batch_size=500),
            parallel=False,
        )
        print(res)


def link_entities_to_chunks(nodes_dict: dict[str, pd.DataFrame]) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before link_entities_to_chunks().")

    for field_name, df in nodes_dict.items():
        if df is None or getattr(df, "empty", False) or len(df) == 0:
            print(f"Skipping mentions for {field_name}: no rows")
            continue
        if "chunk_id" not in df.columns:
            print(f"Skipping mentions for {field_name}: no chunk_id column")
            continue

        finfo = ResponseModel.model_fields.get(field_name)
        if finfo is None:
            continue
        cls = get_args(finfo.annotation)[0]
        class_name = cls.__name__
        id_field = _get_entity_id_field(cls)

        if id_field not in df.columns:
            print(f"Skipping mentions for {field_name}: id column '{id_field}' not present")
            continue

        mentions_df = (
            df[["chunk_id", id_field]]
            .dropna()
            .rename(columns={id_field: "entity_id"})
            .assign(
                chunk_id=lambda d: d["chunk_id"].astype(str),
                entity_id=lambda d: d["entity_id"].astype(str),
            )
            .drop_duplicates(subset=["chunk_id", "entity_id"], keep="first")
            .reset_index(drop=True)
        )

        if mentions_df.empty:
            print(f"Skipping mentions for {field_name}: no valid rows after dropna")
            continue

        print(f"Linking {len(mentions_df)} {field_name} ({class_name}) → chunks via MENTIONS...")
        res = _gs.graph.execute_write_query_with_data(
            database=_gs.db_info["database"],
            data=mentions_df,
            query=_gs.relationship_load_queries["load_mentions"],
            partitions=get_partition(mentions_df, batch_size=500),
            parallel=False,
        )
        print(res)


def fetch_lexical_chunks_df(
    *,
    chunk_id: Optional[str] = None,
    text_contains: Optional[str] = None,
    limit: int = 1,
) -> pd.DataFrame:
    """
    Load :Chunk rows from the lexical graph for targeted debugging.

    Pass exactly one of ``chunk_id`` or ``text_contains`` (case-sensitive substring match).
    """
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before fetch_lexical_chunks_df().")
    if bool(chunk_id) == bool(text_contains):
        raise ValueError("Pass exactly one of chunk_id= or text_contains=.")
    if chunk_id:
        q = "MATCH (c:Chunk {id: $chunk_id}) RETURN c.id AS id, c.text AS text"
        return _gs.graph.execute_read_query(
            database=_gs.db_info["database"],
            query=q,
            parameters={"chunk_id": chunk_id.strip()},
        )
    q = (
        "MATCH (c:Chunk) WHERE c.text CONTAINS $needle "
        "RETURN c.id AS id, c.text AS text LIMIT $limit"
    )
    return _gs.graph.execute_read_query(
        database=_gs.db_info["database"],
        query=q,
        parameters={"needle": text_contains, "limit": int(limit)},
    )


async def debug_extract_entities_for_chunk(
    *,
    chunk_id: Optional[str] = None,
    text_contains: Optional[str] = None,
    limit: int = 1,
    preview_chars: int = 1_500,
) -> Optional[ResponseModel]:
    """
    Run the same Instructor extraction as bulk ingest on one lexical chunk; print preview + JSON.

    Use to verify whether bad ``Person.role`` / duplicate ``reports_to`` come from the model or from
    merging many chunks.
    """
    df = fetch_lexical_chunks_df(
        chunk_id=chunk_id, text_contains=text_contains, limit=limit
    )
    if df.empty:
        print("No matching Chunk found in Neo4j.")
        return None
    row = df.iloc[0]
    cid, text = str(row["id"]), str(row["text"])
    print(f"chunk_id={cid!r} | text_length={len(text)}")
    head = text[:preview_chars] + ("…" if len(text) > preview_chars else "")
    print(f"--- text preview ---\n{head}\n--- end preview ---\n")
    failed: list[tuple[str, str]] = []
    result = await extract_entities_from_text_chunk(text, cid, failed)
    if result is None:
        print("Extraction returned None (see errors above).")
        return None
    persons = [p.model_dump() for p in result.persons]
    reports = [r.model_dump() for r in result.reports_to]
    print(f"persons: {len(persons)} | reports_to: {len(reports)}")
    key_names = (
        "Sanjay Iyer",
        "Pooja Verma",
        "Sneha Patel",
        "Vikram Rao",
        "Arun Mehta",
    )
    print("\n-- persons (Q6-relevant names, if any) --")
    for p in persons:
        name = p.get("person_name") or ""
        if any(k in name for k in key_names) or name in key_names:
            print(pd.Series(p).to_json())
    print("\n-- all reports_to --")
    for r in reports:
        print(r)
    return result


def run_debug_extract_entities_cli() -> None:
    """CLI entrypoint; see ``debug_extract_one_chunk.py`` in this package."""
    import argparse
    import asyncio

    from graphrag_setup import create_constraints_and_indexes, init_graphrag

    parser = argparse.ArgumentParser(
        description="Run entity extraction on one :Chunk from Neo4j (lexical graph)."
    )
    parser.add_argument("--chunk-id", default=None, help="Exact Chunk.id")
    parser.add_argument(
        "--contains",
        default=None,
        help="Substring of c.text (case-sensitive); first LIMIT match(es) use first row only",
    )
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if not args.chunk_id and not args.contains:
        args.contains = "3.1 Reporting Hierarchy"
    init_graphrag()
    create_constraints_and_indexes()
    asyncio.run(
        debug_extract_entities_for_chunk(
            chunk_id=args.chunk_id,
            text_contains=args.contains,
            limit=args.limit,
        )
    )
