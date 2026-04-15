"""
Chunk embeddings, domain entity extraction (Instructor), and domain MERGE into Neo4j.

Requires ``graphrag_setup.init_graphrag()`` first.
"""
from __future__ import annotations

import asyncio
from collections import Counter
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

try:
    from . import graphrag_setup as _gs
    from .graphrag_lexical import get_partition
    from .techcorp_domain_schema import (
        ENTITY_FIELD_MAPPING,
        RELATIONSHIP_ENDPOINT_LABELS,
        RELATIONSHIP_MAPPING,
        ResponseModel,
    )
except ImportError:  # pragma: no cover - allows running as a top-level script/module
    import graphrag_setup as _gs
    from graphrag_lexical import get_partition
    from techcorp_domain_schema import (
        ENTITY_FIELD_MAPPING,
        RELATIONSHIP_ENDPOINT_LABELS,
        RELATIONSHIP_MAPPING,
        ResponseModel,
    )

# Labels and rel types allowed in generated Cypher (no APOC; avoids injection).
_ALLOWED_ENTITY_LABELS = frozenset(ENTITY_FIELD_MAPPING.keys())
_ALLOWED_REL_TYPES = frozenset(t[2] for t in RELATIONSHIP_MAPPING.values())


def _clean_scalar(value: Any) -> Any:
    if isinstance(value, str):
        v = value.strip()
        return v if v else None
    return value


def _pick_consensus(values: list[Any]) -> Any:
    cleaned = [_clean_scalar(v) for v in values]
    cleaned = [v for v in cleaned if v is not None]
    if not cleaned:
        return None
    first = cleaned[0]
    if all(isinstance(v, str) for v in cleaned):
        counts = Counter(cleaned)
        return max(counts.keys(), key=lambda v: (counts[v], len(v)))
    if all(isinstance(v, (int, float)) for v in cleaned):
        counts = Counter(cleaned)
        return max(counts.keys(), key=lambda v: (counts[v], v))
    # Fallback for mixed types: prefer most common, preserve original object.
    key_counts = Counter(str(v) for v in cleaned)
    winner_key = max(key_counts.keys(), key=lambda k: (key_counts[k], len(k)))
    for v in cleaned:
        if str(v) == winner_key:
            return v
    return first


def _aggregate_rows_for_entity(
    rows: list[dict[str, Any]],
    *,
    neo4j_label: str,  # kept for API stability and future hooks
) -> list[dict[str, Any]]:
    _ = neo4j_label
    if not rows:
        return rows
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row["properties"])

    merged_rows: list[dict[str, Any]] = []
    for entity_id, props_list in grouped.items():
        by_key: dict[str, list[Any]] = {}
        for props in props_list:
            for key, value in props.items():
                by_key.setdefault(key, []).append(value)

        merged: dict[str, Any] = {}
        for key, vals in by_key.items():
            merged_val = _pick_consensus(vals)
            if merged_val is not None:
                merged[key] = merged_val

        merged_rows.append({"label": neo4j_label, "id": entity_id, "properties": merged})
    return merged_rows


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
        "WHERE any(lbl IN row.source_labels WHERE lbl IN labels(source))\n"
        "  AND any(lbl IN row.target_labels WHERE lbl IN labels(target))\n"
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
        chunk_entity_labels: dict[str, set[str]] = {}
        for label in ENTITY_LABELS:
            finfo = ResponseModel.model_fields.get(label)
            cls = get_args(finfo.annotation)[0] if finfo is not None else None
            class_name = cls.__name__ if cls is not None else None
            to_add = [x.model_dump() for x in getattr(response_model, label)]
            for x in to_add:
                x.update({"chunk_id": chunk_id})
                if cls is not None:
                    entity_id_field = _get_entity_id_field(cls)
                    entity_id = x.get(entity_id_field)
                    if entity_id:
                        chunk_entity_labels.setdefault(str(entity_id), set()).add(class_name)
            records_node_dict[label].extend(to_add)

        for rel in ENTITY_RELS:
            finfo = ResponseModel.model_fields.get(rel)
            cls = get_args(finfo.annotation)[0] if finfo is not None else None
            class_name = cls.__name__ if cls is not None else None
            rel_entry = RELATIONSHIP_MAPPING.get(class_name or "")
            to_add = [x.model_dump() for x in getattr(response_model, rel)]
            for x in to_add:
                x.update({"chunk_id": chunk_id})
                if rel_entry:
                    source_field, target_field, _ = rel_entry
                    source_id = x.get(source_field)
                    target_id = x.get(target_field)
                    if source_id:
                        x["source_labels"] = sorted(
                            chunk_entity_labels.get(str(source_id), set())
                        )
                    if target_id:
                        x["target_labels"] = sorted(
                            chunk_entity_labels.get(str(target_id), set())
                        )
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
            row_dict = {
                k: _clean_scalar(v)
                for k, v in row.to_dict().items()
                if _clean_scalar(v) is not None
            }
            row_dict.pop("chunk_id", None)
            entity_id = row_dict.get(id_field)
            if not entity_id:
                continue
            properties = {
                (field_map[k] if k in field_map else k): v for k, v in row_dict.items()
            }
            # Canonical key for dedup (lowercased name/id when available)
            key_source = properties.get("name") or properties.get("id") or entity_id
            if isinstance(key_source, str):
                properties["canonical_key"] = key_source.strip().lower()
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

        rows = _aggregate_rows_for_entity(rows, neo4j_label=neo4j_label)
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
        endpoint_labels = RELATIONSHIP_ENDPOINT_LABELS.get(class_name)
        if not endpoint_labels:
            print(f"Skipping {field_name}: no RELATIONSHIP_ENDPOINT_LABELS entry for '{class_name}'")
            continue

        source_field, target_field, neo_rel_type = rel_entry
        source_labels, target_labels = endpoint_labels

        # Aggregate duplicate edge extractions across chunks instead of using first-write-wins.
        edge_values: dict[tuple[str, str, str], dict[str, list[Any]]] = {}
        edge_conf_sums: dict[tuple[str, str, str], float] = {}
        edge_counts: dict[tuple[str, str, str], int] = {}
        edge_chunk_ids: dict[tuple[str, str, str], set[str]] = {}
        for _, row in df.iterrows():
            row_dict = {
                k: _clean_scalar(v)
                for k, v in row.to_dict().items()
                if _clean_scalar(v) is not None
            }
            chunk_id = row_dict.pop("chunk_id", None)
            row_source_labels = row_dict.pop("source_labels", None)
            row_target_labels = row_dict.pop("target_labels", None)
            source_id = row_dict.pop(source_field, None)
            target_id = row_dict.pop(target_field, None)
            if not source_id or not target_id:
                continue
            source_id_s = str(source_id)
            target_id_s = str(target_id)
            edge_key = (source_id_s, target_id_s, neo_rel_type)
            if chunk_id:
                edge_chunk_ids.setdefault(edge_key, set()).add(str(chunk_id))
            conf_raw = row_dict.pop("confidence", 1.0)
            try:
                conf_val = float(conf_raw) if conf_raw is not None else 1.0
            except (TypeError, ValueError):
                conf_val = 1.0
            edge_conf_sums[edge_key] = edge_conf_sums.get(edge_key, 0.0) + conf_val
            edge_counts[edge_key] = edge_counts.get(edge_key, 0) + 1
            bucket = edge_values.setdefault(edge_key, {})
            for key, value in row_dict.items():
                bucket.setdefault(key, []).append(value)

        rows = []
        for edge_key, values_by_prop in edge_values.items():
            source_id_s, target_id_s, rel_t = edge_key
            props: dict[str, Any] = {}
            for pkey, pvals in values_by_prop.items():
                pval = _pick_consensus(pvals)
                if pval is not None:
                    props[pkey] = pval
            cnt = edge_counts.get(edge_key, 1)
            conf_avg = edge_conf_sums.get(edge_key, float(cnt)) / max(1, cnt)
            props["confidence"] = round(conf_avg, 4)
            props["evidence_count"] = cnt
            props["evidence_chunk_ids"] = sorted(edge_chunk_ids.get(edge_key, set()))
            rows.append(
                {
                    "source_id": source_id_s,
                    "target_id": target_id_s,
                    "source_labels": (
                        sorted(set(source_labels) & set(row_source_labels))
                        or source_labels
                    ) if isinstance(row_source_labels, list) and row_source_labels else source_labels,
                    "target_labels": (
                        sorted(set(target_labels) & set(row_target_labels))
                        or target_labels
                    ) if isinstance(row_target_labels, list) and row_target_labels else target_labels,
                    "type": rel_t,
                    "properties": props,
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
                entity_label=class_name,
            )
            .drop_duplicates(subset=["chunk_id", "entity_id", "entity_label"], keep="first")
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

    _gs.canonicalize_reporting_edges()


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
    print("\n-- sample persons (up to 10) --")
    for p in persons[:10]:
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
