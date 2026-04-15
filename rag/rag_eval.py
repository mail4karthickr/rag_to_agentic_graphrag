"""
Eval loop for the RAG tutorial (``rag.ipynb``): load questions, run ``query_rag``, print results.

Shared eval loading and LLM-as-judge live in ``evaluation/llm_judge.py`` (also used by GraphRAG).
Judge model: env ``EVAL_JUDGE_MODEL`` (default ``gpt-5.4``); token budget ``EVAL_JUDGE_MAX_TOKENS``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.llm_judge import (  # noqa: E402
    LLMJudgeEvaluator,
    default_eval_questions_path,
    load_eval_questions,
    print_llm_judge_per_question,
    print_llm_judge_summary,
)

from rag_pipeline import query_rag


def run_eval(
    questions: List[Dict[str, Any]],
    retriever: BaseRetriever,
    llm: ChatOpenAI,
) -> List[Dict[str, Any]]:
    """Run query_rag on each question; return rows for the LLM judge (no printing)."""
    results: List[Dict[str, Any]] = []
    for q in questions:
        out = query_rag(q["question"], retriever, llm)
        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "answer": out["answer"],
                "contexts": out["contexts"],
                "time_ms": out["time_ms"],
                "num_chunks": out["num_chunks"],
                "category": q["category"],
                "hops": q["hops"],
            }
        )
    return results


def print_eval_results(
    results: List[Dict[str, Any]],
    *,
    print_chunks: bool = True,
) -> None:
    """Pretty-print each question, answer, and ground truth; optionally chunk previews."""
    total = len(results)
    for i, row in enumerate(results, 1):
        body = (
            f"{'─'*60}\n"
            f"\033[1m[{i}/{total}] {row['id']}\033[0m\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}\n"
            f"Ground truth: {row['ground_truth']}"
        )
        if print_chunks:
            chunks = "\n".join(
                f"Chunk {j}: {ctx.replace(chr(10), ' ').strip()[:200]}..."
                if len(ctx) > 200
                else f"Chunk {j}: {ctx.replace(chr(10), ' ').strip()}"
                for j, ctx in enumerate(row["contexts"], 1)
            )
            body = f"{body}\n{chunks}"
        print(body)
    print(f"{'─'*60}\n✅ Completed {len(results)} queries")


__all__ = [
    "LLMJudgeEvaluator",
    "default_eval_questions_path",
    "load_eval_questions",
    "print_eval_results",
    "print_llm_judge_per_question",
    "print_llm_judge_summary",
    "run_eval",
]
