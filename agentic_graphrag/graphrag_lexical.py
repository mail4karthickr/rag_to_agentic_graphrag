"""
Lexical graph: Pydantic models, PDF partitioning, and MERGE of document/chunk/element data.
Requires ``graphrag_setup.init_graphrag()`` first.
"""
from __future__ import annotations

import hashlib
import os
from math import ceil
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from unstructured.documents.elements import CompositeElement
from unstructured.partition.pdf import partition_pdf

try:
    from . import graphrag_setup as _gs
except ImportError:  # pragma: no cover - allows running as a top-level script/module
    import graphrag_setup as _gs


# ------------
# Nodes
# ------------


class Document(BaseModel):
    """
    A Document.
    This is the top level node in our knowledge graph.
    Documents are made of many Chunks.
    """

    id: str = Field(..., description="The id of the document")
    name: str = Field(..., description="The name of the document")
    source: str = Field(..., description="The source of the document")


class Chunk(BaseModel):
    """
    A Chunk.
    This is a collection of `UnstructuredElements`.
    Unstructured.IO represents Chunks as `CompositeElement` objects.
    """

    id: str = Field(..., description="The id of the chunk")
    type: str = Field(..., description="The type of the chunk")
    text: str = Field(..., description="The text of the chunk")


class ChunkWithEmbedding(Chunk):
    """
    A Chunk with an embedding.
    This is used to represent chunks that have been embedded.
    """

    embedding: list[float] = Field(..., description="The embedding of the chunk text field")


class UnstructuredElement(BaseModel):
    """
    A base class for all unstructured elements.
    These are the smallest units in our chunking process.
    One or more of these elements are combined to form a Chunk.
    """

    id: str = Field(..., description="The id of the element")
    text: str = Field(..., description="The text of the element")
    type: str = Field(..., description="The type of the element")
    page_number: int = Field(..., description="The page number of the element")


class TextElement(UnstructuredElement):
    """A TextElement. Structurally identical to the UnstructuredElement class."""


class ImageElement(UnstructuredElement):
    """An ImageElement."""

    image_base64: str = Field(..., description="The base64 encoded image")
    image_mime_type: str = Field(..., description="The mime type of the image")


class TableElement(UnstructuredElement):
    """A TableElement. This may also optionally have image features."""

    image_base64: str | None = Field(None, description="The base64 encoded table")
    image_mime_type: str | None = Field(None, description="The mime type of the table")
    text_as_html: str | None = Field(None, description="The text of the table as HTML")


# -------------
# Relationships
# -------------


class ChunkPartOfDocument(BaseModel):
    """
    (:Chunk {id: $chunk_id})-[:PART_OF_DOCUMENT]->(:Document {id: $document_id})
    """

    chunk_id: str = Field(..., description="The id of the chunk")
    document_id: str = Field(..., description="The id of the document")


class UnstructuredElementPartOfChunk(BaseModel):
    """
    (:UnstructuredElement {id: $unstructured_element_id})-[:PART_OF_CHUNK]->(:Chunk {id: $chunk_id})

    This covers TextElement, ImageElement and TableElement nodes since they all share the UnstructuredElement label.
    """

    unstructured_element_id: str = Field(..., description="The id of the unstructured element")
    chunk_id: str = Field(..., description="The id of the chunk")


def pdf_article_path(file_name: str) -> str:
    """
    Resolve the PDF path for ``process_pdf_article``.

    This project keeps the handbook PDF at the **project root** (parent of ``agentic_graphrag/``). Resolution order:

    1. Absolute ``file_name`` if it exists.
    2. ``<project_root>/<file_name>``
    3. ``<project_root>/articles/pdf/<file_name>``
    4. ``<agentic_graphrag>/articles/pdf/<file_name>``
    """
    root = _gs.agentic_graphrag_dir().parent
    ag = _gs.agentic_graphrag_dir()
    p_in = Path(file_name)

    if p_in.is_absolute():
        resolved = p_in.resolve()
        if resolved.is_file():
            return str(resolved)
        raise FileNotFoundError(f"PDF not found at absolute path: {resolved}")

    candidates = [
        (root / file_name).resolve(),
        (root / "articles" / "pdf" / file_name).resolve(),
        (ag / "articles" / "pdf" / file_name).resolve(),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    raise FileNotFoundError(
        f"PDF not found: {file_name!r}. Tried:\n  "
        + "\n  ".join(str(c) for c in candidates)
    )


def _document_id_from_pdf(pdf_path: str) -> str:
    """Hash PDF bytes so document ids change when the handbook content changes."""
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()


def print_partitioned_doc(partitioned_doc) -> None:
    print(f"Total elements: {len(partitioned_doc)}")
    print(f"Element types found: {set(type(el).__name__ for el in partitioned_doc)}\n")

    for i, el in enumerate(partitioned_doc):
        print(f"── Element [{i}] ──────────────────────────────")
        print(f"  Class      : {type(el).__name__}")
        print(f"  Category   : {el.category}")
        print(f"  Text       : {repr(el.text)}")

        meta = el.metadata
        print(f"  Page nos.  : {meta.page_number}")
        print(f"  Filename   : {meta.filename}")

        if hasattr(meta, "image_base64") and meta.image_base64:
            print(f"  Image b64  : {meta.image_base64[:40]}...  ({len(meta.image_base64)} chars)")

        if hasattr(meta, "text_as_html") and meta.text_as_html:
            print(f"  HTML table : {meta.text_as_html}...")

        print(f"  Metadata   : {meta.to_dict()}\n")


def create_chunk_has_next_chunk_relationship_dataframe(
    chunk_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    df = chunk_dataframe.copy()
    df["next_id"] = df["id"].shift(-1)
    df.dropna(inplace=True)
    return df[["id", "next_id"]].rename({"id": "source_id", "next_id": "target_id"}, axis=1)


def extract_document_title(text_elements_dataframe: pd.DataFrame) -> str:
    if text_elements_dataframe is None or getattr(text_elements_dataframe, "empty", False):
        return "unknown title"
    try:
        title_rows = text_elements_dataframe[text_elements_dataframe["type"] == "Title"]
        if not title_rows.empty:
            return str(title_rows.iloc[0]["text"]).strip()
        first_text = (
            text_elements_dataframe["text"]
            .dropna()
            .astype(str)
            .map(str.strip)
        )
        if not first_text.empty:
            return first_text.iloc[0][:200]
    except Exception as e:
        print(f"Unable to extract document title: {e}")
    return "unknown title"


def parse_node_and_relationship_from_composite_element(
    composite_element: CompositeElement, parent_document_id: str
) -> dict[str, dict[str, Any]]:
    chunk = Chunk(
        id=composite_element.id,
        text=composite_element.text,
        type=composite_element.category,
    )
    chunk_part_of_document = ChunkPartOfDocument(
        chunk_id=chunk.id, document_id=parent_document_id
    )

    text_elements: list[TextElement] = []
    image_elements: list[ImageElement] = []
    table_elements: list[TableElement] = []
    unstructured_element_part_of_chunk: list[UnstructuredElementPartOfChunk] = []

    raw_orig_elements = getattr(composite_element.metadata, "orig_elements", None)
    # Some parser strategies / library versions do not populate ``orig_elements``.
    # Fall back to treating the composite element itself as one lexical text unit so
    # the notebook and ingestion pipeline still produce a valid lexical graph.
    orig_elements = list(raw_orig_elements or [composite_element])

    for element in orig_elements:
        element_metadata = getattr(element, "metadata", None)
        page_number = getattr(element_metadata, "page_number", None)
        image_base64 = getattr(element_metadata, "image_base64", None)
        image_mime_type = getattr(element_metadata, "image_mime_type", None)
        text_as_html = getattr(element_metadata, "text_as_html", None)
        match element.category:
            case "NarrativeText":
                text_elements.append(
                    TextElement(
                        id=element.id,
                        text=element.text,
                        type=element.category,
                        page_number=page_number,
                    )
                )
            case "Image":
                image_elements.append(
                    ImageElement(
                        id=element.id,
                        text=element.text,
                        type=element.category,
                        page_number=page_number,
                        image_base64=image_base64,
                        image_mime_type=image_mime_type,
                    )
                )
            case "Table":
                table_elements.append(
                    TableElement(
                        id=element.id,
                        text=element.text,
                        type=element.category,
                        page_number=page_number,
                        image_base64=image_base64,
                        image_mime_type=image_mime_type,
                        text_as_html=text_as_html,
                    )
                )
            case _:
                try:
                    text_elements.append(
                        TextElement(
                            id=element.id,
                            text=element.text,
                            type=element.category,
                            page_number=page_number,
                        )
                    )
                except Exception as e:
                    print(f"Error parsing text element: {e}")

        unstructured_element_part_of_chunk.append(
            UnstructuredElementPartOfChunk(
                unstructured_element_id=element.id, chunk_id=chunk.id
            )
        )

    return {
        "nodes": {
            "chunk": [chunk.model_dump()],
            "text_element": [el.model_dump() for el in text_elements],
            "image_element": [el.model_dump() for el in image_elements],
            "table_element": [el.model_dump() for el in table_elements],
        },
        "relationships": {
            "chunk_part_of_document": [chunk_part_of_document.model_dump()],
            "unstructured_element_part_of_chunk": [
                rel.model_dump() for rel in unstructured_element_part_of_chunk
            ],
        },
    }


def parse_nodes_and_relationships_from_composite_elements(
    composite_elements: list[CompositeElement], parent_doc_id: str
) -> dict[str, dict[str, pd.DataFrame]]:
    data: dict[str, Any] = {
        "nodes": {
            "document": [],
            "chunk": [],
            "text_element": [],
            "image_element": [],
            "table_element": [],
        },
        "relationships": {
            "chunk_part_of_document": [],
            "unstructured_element_part_of_chunk": [],
            "chunk_has_next_chunk": [],
        },
    }

    for composite_element in composite_elements:
        new_data = parse_node_and_relationship_from_composite_element(
            composite_element, parent_doc_id
        )

        data["nodes"]["chunk"].extend(new_data["nodes"]["chunk"])
        data["relationships"]["chunk_part_of_document"].extend(
            new_data["relationships"]["chunk_part_of_document"]
        )
        data["nodes"]["text_element"].extend(new_data["nodes"]["text_element"])
        data["nodes"]["image_element"].extend(new_data["nodes"]["image_element"])
        data["nodes"]["table_element"].extend(new_data["nodes"]["table_element"])
        data["relationships"]["unstructured_element_part_of_chunk"].extend(
            new_data["relationships"]["unstructured_element_part_of_chunk"]
        )

    data["nodes"]["chunk"] = pd.DataFrame(data["nodes"]["chunk"])
    data["nodes"]["text_element"] = pd.DataFrame(data["nodes"]["text_element"])
    data["nodes"]["image_element"] = pd.DataFrame(data["nodes"]["image_element"])
    data["nodes"]["table_element"] = pd.DataFrame(data["nodes"]["table_element"])

    document_title = extract_document_title(data["nodes"]["text_element"])
    data["nodes"]["document"] = pd.DataFrame(
        [Document(id=parent_doc_id, name=document_title, source="techcorp_handbook_pdf").model_dump()]
    )

    data["relationships"]["chunk_part_of_document"] = pd.DataFrame(
        data["relationships"]["chunk_part_of_document"]
    )
    data["relationships"]["unstructured_element_part_of_chunk"] = pd.DataFrame(
        data["relationships"]["unstructured_element_part_of_chunk"]
    )
    data["relationships"]["chunk_has_next_chunk"] = (
        create_chunk_has_next_chunk_relationship_dataframe(data["nodes"]["chunk"])
    )

    return data


def process_pdf_article(file_name: str) -> dict[str, dict[str, pd.DataFrame]]:
    pdf_path = pdf_article_path(file_name)
    doc_id = _document_id_from_pdf(pdf_path)
    strategy = (os.getenv("GRAPHRAG_PDF_STRATEGY") or "auto").strip().lower()
    base_kwargs = {
        "chunking_strategy": "by_title",
        "combine_text_under_n_chars": 200,
        "max_characters": 1000,
        "multipage_sections": True,
    }
    if strategy not in {"auto", "hi_res", "fast"}:
        raise ValueError(
            "GRAPHRAG_PDF_STRATEGY must be one of 'auto', 'hi_res', or 'fast'."
        )
    if strategy in {"auto", "hi_res"}:
        try:
            partitioned_doc = partition_pdf(
                pdf_path,
                strategy="hi_res",
                infer_table_structure=True,
                extract_images_in_pdf=True,
                extract_image_block_types=["Image", "Table"],
                extract_image_block_to_payload=True,
                **base_kwargs,
            )
        except TypeError as exc:
            msg = str(exc)
            if "ocr_languages" not in msg and "unexpected keyword argument" not in msg:
                raise
            print(
                "partition_pdf hi_res is incompatible with the local unstructured inference stack; "
                "retrying with strategy='fast'."
            )
            partitioned_doc = partition_pdf(pdf_path, strategy="fast", **base_kwargs)
    else:
        partitioned_doc = partition_pdf(pdf_path, strategy="fast", **base_kwargs)
    return parse_nodes_and_relationships_from_composite_elements(partitioned_doc, doc_id)


def get_partition(data: pd.DataFrame, batch_size: int = 500) -> int:
    partition = int(len(data) / batch_size)
    print("partition: " + str(partition if partition > 1 else 1))
    return partition if partition > 1 else 1


_LEXICAL_NODE_QUERY_KEYS = {
    "document": "load_document",
    "chunk": "load_chunk",
    "text_element": "load_text_element",
    "image_element": "load_image_element",
    "table_element": "load_table_element",
}


def _supports_parallel_ingest() -> bool:
    """
    Multiprocessing-backed ingest is unreliable in notebooks / stdin-driven runs
    because worker processes cannot re-import ``__main__`` from a real file.
    """
    if (os.getenv("GRAPHRAG_PARALLEL_INGEST") or "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    main_mod = sys.modules.get("__main__")
    return bool(getattr(main_mod, "__file__", None))


def load_lexical_nodes(
    document_dataframe: pd.DataFrame,
    chunk_dataframe: pd.DataFrame,
    text_element_dataframe: pd.DataFrame,
    image_element_dataframe: pd.DataFrame,
    table_element_dataframe: pd.DataFrame,
) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before load_lexical_nodes().")

    lexical_nodes_ingest_iterator = list(
        zip(
            [
                document_dataframe,
                chunk_dataframe,
                text_element_dataframe,
                image_element_dataframe,
                table_element_dataframe,
            ],
            [
                "document",
                "chunk",
                "text_element",
                "image_element",
                "table_element",
            ],
        )
    )

    for data, logical in lexical_nodes_ingest_iterator:
        if data is None or getattr(data, "empty", False) or len(data) == 0:
            print(f"Skipping {logical}: no rows to load")
            continue
        key = _LEXICAL_NODE_QUERY_KEYS.get(logical)
        if key is None or key not in _gs.node_load_queries:
            print(
                f"Skipping {logical}: no YAML query (expected key {key!r} in loading_queries.nodes)"
            )
            continue
        use_parallel = _supports_parallel_ingest()
        res = _gs.graph.execute_write_query_with_data(
            database=_gs.db_info["database"],
            data=data,
            query=_gs.node_load_queries[key],
            partitions=get_partition(data, batch_size=500),
            parallel=use_parallel,
            workers=2 if use_parallel else 1,
        )
        print(res)


_LEXICAL_REL_QUERY_KEYS = {
    "chunk_part_of_document": "load_part_of_document",
    "unstructured_element_part_of_chunk": "load_unstructured_element_part_of_chunk",
    "chunk_has_next_chunk": "load_next_chunk",
}


def load_lexical_relationships(
    chunk_part_of_document_dataframe: pd.DataFrame,
    unstructured_element_part_of_chunk_dataframe: pd.DataFrame,
    chunk_has_next_chunk_dataframe: pd.DataFrame,
) -> None:
    if _gs.graph is None:
        raise RuntimeError("Call init_graphrag() before load_lexical_relationships().")

    lexical_relationships_ingest_iterator = list(
        zip(
            [
                chunk_part_of_document_dataframe,
                unstructured_element_part_of_chunk_dataframe,
                chunk_has_next_chunk_dataframe,
            ],
            [
                "chunk_part_of_document",
                "unstructured_element_part_of_chunk",
                "chunk_has_next_chunk",
            ],
        )
    )

    for data, logical in lexical_relationships_ingest_iterator:
        if data is None or getattr(data, "empty", False) or len(data) == 0:
            print(f"Skipping relationship {logical}: no rows")
            continue
        key = _LEXICAL_REL_QUERY_KEYS.get(logical)
        if key is None or key not in _gs.relationship_load_queries:
            print(
                f"Skipping {logical}: no YAML query (expected key {key!r} in loading_queries.relationships)"
            )
            continue
        res = _gs.graph.execute_write_query_with_data(
            database=_gs.db_info["database"],
            data=data,
            query=_gs.relationship_load_queries[key],
            partitions=get_partition(data, batch_size=500),
        )
        print(res)
