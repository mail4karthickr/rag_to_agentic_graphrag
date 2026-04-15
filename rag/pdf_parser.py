"""
PDF parser using Unstructured. Returns LangChain Documents (chunks) only.
Vector DB ingestion is handled by ``rag_pipeline.py`` (RAG tutorial).

Parsed chunks are cached to disk (pickle) so kernel restarts don't require
re-running the expensive hi-res ML parsing pipeline.

Hi-res PDF parsing writes extracted figure images under ``rag/figures/`` (not cwd),
via Unstructured env vars for this module's directory.
"""
import os
import pickle
import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import List

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document

_RAG_DIR = Path(__file__).resolve().parent


@contextmanager
def _unstructured_figures_under_rag():
    """
    Unstructured saves hi-res crops to ``{GLOBAL_WORKING_PROCESS_DIR}/figures``.
    Default process dir is cwd, which puts ``figures/`` at the repo root; pin it to ``rag/``.
    """
    keys = ("GLOBAL_WORKING_DIR_ENABLED", "GLOBAL_WORKING_PROCESS_DIR")
    previous = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["GLOBAL_WORKING_DIR_ENABLED"] = "true"
        os.environ["GLOBAL_WORKING_PROCESS_DIR"] = str(_RAG_DIR)
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _cache_path(pdf_path: str) -> str:
    """Return the cache file path for a given PDF."""
    abs_path = Path(pdf_path).resolve()
    pdf_hash = hashlib.sha256(abs_path.read_bytes()).hexdigest()[:12]
    pdf_name = abs_path.stem
    cache_dir = abs_path.parent / ".cache"
    cache_dir.mkdir(exist_ok=True)
    return str(cache_dir / f"{pdf_name}_{pdf_hash}.pkl")


def parse_pdf(pdf_path: str, use_cache: bool = True) -> List[Document]:
    """
    Parse PDF into chunks using Unstructured hi-res strategy.
    Tables are detected and preserved as HTML alongside prose text.
    Returns list of LangChain Documents with page_content and metadata.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"The file {pdf_path} does not exist.")

    # Return cached chunks if available — avoids re-running the slow ML pipeline
    cache_file = _cache_path(pdf_path)
    if use_cache and os.path.exists(cache_file):
        print(f"⚡ Loading cached chunks from {cache_file}")
        with open(cache_file, "rb") as f:
            documents = pickle.load(f)
        print(f"✅ Loaded {len(documents)} chunks from cache (skipped parsing)")
        return documents

    print(f"🚀 STARTING PARSING: {pdf_path}")

    strategy = (os.getenv("RAG_PDF_STRATEGY") or "auto").strip().lower()
    if strategy not in {"auto", "hi_res", "fast"}:
        raise ValueError("RAG_PDF_STRATEGY must be one of 'auto', 'hi_res', or 'fast'.")

    with _unstructured_figures_under_rag():
        if strategy in {"auto", "hi_res"}:
            try:
                elements = partition_pdf(
                    filename=pdf_path,
                    strategy="hi_res",
                    infer_table_structure=True,
                    extract_image_block_types=["Image", "Table"],
                )
            except Exception as exc:
                if strategy == "hi_res":
                    raise
                print(
                    "⚠️ hi_res PDF parsing failed; retrying with strategy='fast'. "
                    f"Original error: {exc}"
                )
                elements = partition_pdf(
                    filename=pdf_path,
                    strategy="fast",
                )
        else:
            elements = partition_pdf(
                filename=pdf_path,
                strategy="fast",
            )

    raw_chunks = chunk_by_title(
        elements,
        multipage_sections=True,
        combine_text_under_n_chars=500,
        max_characters=2000,
    )

    print(f"✅ PARSING COMPLETE. Found {len(raw_chunks)} total chunks.")
    documents: List[Document] = []

    for i, chunk in enumerate(raw_chunks):
        text_content = chunk.text
        first_line = text_content.split("\n", 1)[0]
        header_text = first_line[:50] + "..." if len(first_line) > 50 else first_line

        # Check for tables in this chunk
        orig_elements = getattr(chunk.metadata, "orig_elements", []) or []
        table_htmls = [
            el.metadata.text_as_html
            for el in orig_elements
            if type(el).__name__ == "Table" and hasattr(el.metadata, "text_as_html")
        ]

        contains_table = bool(table_htmls)

        if contains_table:
            # Keep prose text AND append table HTML
            all_tables = "\n\n".join(table_htmls)
            text_content = f"{chunk.text}\n\nTable Data:\n{all_tables}"
            print(
                f"📊 Chunk {i+1:>2} [TABLE] {header_text} "
                f"({len(text_content)} chars, {len(table_htmls)} table(s))"
            )
        else:
            print(
                f"📝 Chunk {i+1:>2} [TEXT]  {header_text} ({len(text_content)} chars)"
            )

        metadata = chunk.metadata.to_dict()
        clean_metadata = {
            "source": pdf_path,
            "page_number": metadata.get("page_number", 0)
            if isinstance(metadata.get("page_number"), int)
            else 0,
            "contains_table": contains_table,
            "section_header": header_text,
            "chunk_index": i,
        }

        documents.append(Document(page_content=text_content, metadata=clean_metadata))

    print(
        f"📦 Final: {len(documents)} chunks "
        f"({sum(1 for d in documents if d.metadata['contains_table'])} tables, "
        f"{sum(1 for d in documents if not d.metadata['contains_table'])} text)"
    )

    # Save to cache so future restarts are instant
    with open(cache_file, "wb") as f:
        pickle.dump(documents, f)
    print(f"💾 Chunks cached to {cache_file}")

    return documents
