"""
RAG tutorial: paths, OpenAI embeddings/LLM, Chroma ingest, and query_rag.

Used by rag.ipynb; see pdf_parser.py for PDF chunking details.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from langchain_chroma import Chroma

    _VECTORSTORE_BACKEND = "chroma"
    _VECTORSTORE_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - depends on local environment
    Chroma = None  # type: ignore[assignment]
    _VECTORSTORE_BACKEND = "faiss"
    _VECTORSTORE_IMPORT_ERROR = exc
    from langchain_community.vectorstores import FAISS

from pdf_parser import parse_pdf

COLLECTION_NAME = "techcorp_handbook_collection"
DEFAULT_PDF_NAME = "techcorp_engineering_handbook.pdf"

RAG_PROMPT = """Answer the question based ONLY on the following context.

Rules:
- Address every part of the question (including parts joined with "and").
- Include concrete facts from the context when relevant: names, dates, locations, roles, versions, teams.
- Be concise: do not add long background, unrelated sections, or extra detail the question does not ask for.
- Do not cite sources or name the handbook document; answer in plain prose only.
If the context does not contain enough information, say what is missing.

Context:
{context}

Question: {question}

Answer:"""


def rag_project_dir() -> Path:
    """Resolve the `rag/` folder whether the process cwd is repo root or `rag/`."""
    cwd = Path.cwd().resolve()
    if cwd.name == "rag":
        return cwd
    rag = cwd / "rag"
    if rag.is_dir():
        return rag
    return cwd


def pdf_path_in_repo_root(filename: str) -> str:
    """Absolute path to ``filename`` in the repo root (parent of the ``rag/`` folder)."""
    return str((rag_project_dir().parent / filename).resolve())


def default_pdf_path() -> str:
    return pdf_path_in_repo_root(DEFAULT_PDF_NAME)


def default_persist_dir() -> str:
    return str(rag_project_dir() / "my_chroma_db")


def build_embeddings_and_llm() -> Tuple[OpenAIEmbeddings, ChatOpenAI]:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        openai_api_key=api_key,
    )
    llm = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=1000)
    return embeddings, llm


def ingest_pdf_to_retriever(
    embeddings: OpenAIEmbeddings,
    *,
    pdf_path: Optional[str] = None,
    pdf_filename: Optional[str] = None,
    persist_dir: Optional[str] = None,
    collection_name: str = COLLECTION_NAME,
    k: int = 5,
    force_recreate: bool = False,
 ) -> Tuple[BaseRetriever, Any]:
    """
    Parse the PDF, add chunks to the configured vector store, return
    ``(retriever, vector_store)``.

    Pass either ``pdf_path`` (any absolute or cwd-relative path) or ``pdf_filename``
    (a name under the repo root, next to ``rag/``). If neither is set, ``DEFAULT_PDF_NAME`` is used.

    Set force_recreate=True to delete the persisted DB before re-ingesting
    (e.g. after changing the PDF or embedding model).
    """
    load_dotenv()
    if pdf_path is not None:
        resolved_pdf = pdf_path
    elif pdf_filename is not None:
        resolved_pdf = pdf_path_in_repo_root(pdf_filename)
    else:
        resolved_pdf = default_pdf_path()
    persist_dir = persist_dir or default_persist_dir()

    if force_recreate and os.path.isdir(persist_dir):
        shutil.rmtree(persist_dir)

    if _VECTORSTORE_BACKEND == "chroma":
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        existing_count = vector_store._collection.count()
        if existing_count > 0 and not force_recreate:
            print(
                "♻️ Reusing existing Chroma collection "
                f"'{collection_name}' with {existing_count} chunks."
            )
            retriever = vector_store.as_retriever(search_kwargs={"k": k})
            return retriever, vector_store

        documents = parse_pdf(resolved_pdf)
        print(f"💾 Ingesting {len(documents)} chunks to ChromaDB...")
        vector_store.add_documents(documents)
        retriever = vector_store.as_retriever(search_kwargs={"k": k})
        n = vector_store._collection.count()
        print(f"✅ Ingestion complete. {n} documents in collection.")
        return retriever, vector_store

    # Generic local fallback for environments where Chroma cannot import cleanly
    # (for example an OpenTelemetry dependency mismatch). The tutorial behavior
    # remains the same: chunk the PDF, build a retriever, and answer questions.
    documents = parse_pdf(resolved_pdf)
    print(
        "⚠️ Chroma import failed; falling back to FAISS for this run. "
        f"Original import error: {_VECTORSTORE_IMPORT_ERROR}"
    )
    print(
        "💾 Ingesting "
        f"{len(documents)} chunks to FAISS (in-memory for this run only)..."
    )
    vector_store = FAISS.from_documents(documents, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    n = int(getattr(vector_store.index, "ntotal", 0))
    print(f"✅ Ingestion complete. {n} documents in collection.")
    return retriever, vector_store


def query_rag(
    question: str,
    retriever: BaseRetriever,
    llm: ChatOpenAI,
) -> Dict[str, Any]:
    """Retrieve top-k chunks, build context, return answer and metadata."""
    start = time.perf_counter()
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    if not context.strip():
        context = "No relevant context was retrieved."
    prompt = RAG_PROMPT.format(context=context, question=question)
    response = llm.invoke([HumanMessage(content=prompt)])
    answer = (response.content or "").strip() or "No answer returned by model."
    return {
        "answer": answer,
        "contexts": [doc.page_content for doc in docs],
        "num_chunks": len(docs),
        "time_ms": int((time.perf_counter() - start) * 1000),
    }
