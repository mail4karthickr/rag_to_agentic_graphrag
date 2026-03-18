"""
PDF parser using Unstructured. Returns LangChain Documents (chunks) only.
Vector DB ingestion is handled by the RAG notebook.
"""
import os
import logging
from typing import List

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def parse_pdf(pdf_path: str) -> List[Document]:
    """
    Parse PDF into chunks using Unstructured hi-res strategy.
    Returns list of LangChain Documents with page_content and metadata.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"The file {pdf_path} does not exist.")

    logger.info(f"🚀 STARTING PARSING: {pdf_path}")
    logger.info("Running Unstructured Hi-Res Vision Model (Scanning for tables and headers)...")

    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
    )

    raw_chunks = chunk_by_title(
        elements,
        multipage_sections=True,
        combine_text_under_n_chars=500,
        max_characters=2000,
    )

    logger.info(f"✅ PARSING COMPLETE. Found {len(raw_chunks)} total chunks.")
    documents: List[Document] = []

    for i, chunk in enumerate(raw_chunks):
        text_content = chunk.text
        metadata = chunk.metadata.to_dict()

        header_text = (
            text_content.split("\n")[0][:50] + "..."
            if len(text_content.split("\n")[0]) > 50
            else text_content.split("\n")[0]
        )

        element_types = [type(el).__name__ for el in getattr(chunk.metadata, "orig_elements", [])]
        contains_table = False

        if "Table" in element_types:
            table_html = next(
                (
                    el.metadata.text_as_html
                    for el in chunk.metadata.orig_elements
                    if type(el).__name__ == "Table" and hasattr(el.metadata, "text_as_html")
                ),
                None,
            )
            if table_html:
                text_content = f"Section: {header_text}\nTable Data:\n{table_html}"
                contains_table = True
                logger.info(f"📊 Chunk {i+1} [TABLE] {header_text} ({len(table_html)} chars)")
        else:
            logger.info(f"📝 Chunk {i+1} [TEXT]  {header_text} ({len(text_content)} chars)")

        clean_metadata = {
            "source": pdf_path,
            "page_number": metadata.get("page_number", 0)
            if isinstance(metadata.get("page_number"), int)
            else 0,
            "contains_table": contains_table,
        }

        doc = Document(page_content=text_content, metadata=clean_metadata)
        documents.append(doc)

    return documents
