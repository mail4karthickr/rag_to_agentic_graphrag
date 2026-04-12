"""
Eval loop and RAGAS scoring for the RAG tutorial (rag.ipynb).

RAGAS judge LLM: default ``gpt-5.4`` (answer correctness and other LLM metrics).
Override with env ``RAGAS_JUDGE_MODEL``; token budget with ``RAGAS_JUDGE_MAX_TOKENS`` (default 8192).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import Dataset
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from ragas import RunConfig, evaluate
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag_pipeline import query_rag, rag_project_dir

# Ragas maps max_tokens → max_completion_tokens only when is_reasoning_model() is true.
# That check does int("5") for gpt-5 but int("5.4") raises for gpt-5.4, so max_tokens is
# left in place and OpenAI returns 400. Patch OpenAI/Azure param mapping once per process.
_ragas_instructor_openai_map_patched = False


def _patch_ragas_instructor_dotted_gpt5plus() -> None:
    global _ragas_instructor_openai_map_patched
    if _ragas_instructor_openai_map_patched:
        return
    from ragas.llms.base import InstructorLLM

    _orig = InstructorLLM._map_openai_params

    def _map_openai_params_patched(self):
        mapped = _orig(self)
        if self.provider.lower() not in ("openai", "azure"):
            return mapped
        m = self.model.lower()
        if not m.startswith("gpt-") or "max_tokens" not in mapped:
            return mapped
        ver = m[4:].split("-")[0].split("_")[0]
        head = ver.split(".")[0]
        try:
            if int(head) >= 5:
                mapped["max_completion_tokens"] = mapped.pop("max_tokens")
                mapped["temperature"] = 1.0
                mapped.pop("top_p", None)
        except ValueError:
            pass
        return mapped

    InstructorLLM._map_openai_params = _map_openai_params_patched
    _ragas_instructor_openai_map_patched = True


def default_eval_questions_path() -> Path:
    return rag_project_dir().parent / "eval_questions.json"


def load_eval_questions(json_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    path = Path(json_path) if json_path is not None else default_eval_questions_path()
    if not path.is_file():
        raise FileNotFoundError(f"Eval questions file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("eval_questions.json must be a JSON array")
    for q in data:
        for key in ("id", "question", "ground_truth", "category", "hops"):
            if key not in q:
                raise KeyError(f"eval question missing {key!r}: {q!r}")
    return data


def run_eval(
    questions: List[Dict[str, Any]],
    retriever: BaseRetriever,
    llm: ChatOpenAI,
) -> List[Dict[str, Any]]:
    """Run query_rag on each question; return rows for RAGAS (no printing)."""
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


def print_eval_results(results: List[Dict[str, Any]]) -> None:
    """Pretty-print each question, answer, ground truth, and chunk previews."""
    total = len(results)
    for i, row in enumerate(results, 1):
        chunks = "\n".join(
            f"Chunk {j}: {ctx.replace(chr(10), ' ').strip()[:200]}..."
            if len(ctx) > 200
            else f"Chunk {j}: {ctx.replace(chr(10), ' ').strip()}"
            for j, ctx in enumerate(row["contexts"], 1)
        )
        print(
            f"{'─'*60}\n"
            f"\033[1m[{i}/{total}] {row['id']}\033[0m\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}\n"
            f"Ground truth: {row['ground_truth']}\n"
            f"{chunks}"
        )
    print(f"{'─'*60}\n✅ Completed {len(results)} queries")


def run_ragas(results: List[Dict[str, Any]]):
    """
    Run RAGAS metrics on eval results; returns the object from ``ragas.evaluate``.

    Uses ``RAGAS_JUDGE_MODEL`` (default ``gpt-5.4``) for LLM-based metrics such as
    ``answer_correctness``; embeddings stay ``text-embedding-3-small``.
    """
    ragas_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    # RAGAS uses Instructor + structured outputs; 2048 is often too small → truncated JSON,
    # InstructorRetryException, NaN metrics, and "1 generations instead of requested 3".
    _patch_ragas_instructor_dotted_gpt5plus()
    judge_model = os.getenv("RAGAS_JUDGE_MODEL", "gpt-5.4")
    judge_max_tokens = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS", "8192"))
    ragas_llm = llm_factory(
        judge_model, client=ragas_client, max_tokens=judge_max_tokens
    )
    ragas_embeddings = embedding_factory("openai", model="text-embedding-3-small")
    run_config = RunConfig(
        max_workers=1,
        max_wait=300,
        max_retries=15,
        timeout=600,
    )
    ragas_data = {
        "question": [r["question"] for r in results],
        "answer": [r["answer"] for r in results],
        "contexts": [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    }
    ragas_dataset = Dataset.from_dict(ragas_data)
    print("📊 Running RAGAS evaluation (all 5 metrics)...")
    print(
        f"   LLM: {judge_model} | completion token budget: {judge_max_tokens} | Workers: 1"
    )
    print(
        "   Metrics: context_recall, context_precision, faithfulness, "
        "answer_relevancy, answer_correctness\n"
    )
    return evaluate(
        ragas_dataset,
        metrics=[
            context_recall,
            context_precision,
            faithfulness,
            answer_relevancy,
            answer_correctness,
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=run_config,
    )


def print_ragas_summary(ragas_scores) -> None:
    print("\n✅ RAGAS Evaluation Complete!")
    print("\n" + "=" * 60)
    print("  📊 RAGAS EVALUATION RESULTS")
    print("=" * 60)
    print("\n  🔍 RETRIEVAL METRICS")
    print(f"     Context Recall:     {np.nanmean(ragas_scores['context_recall']):.3f}")
    print(f"     Context Precision:  {np.nanmean(ragas_scores['context_precision']):.3f}")
    print("\n  🤖 GENERATION METRICS")
    print(f"     Faithfulness:       {np.nanmean(ragas_scores['faithfulness']):.3f}")
    print(f"     Answer Relevancy:   {np.nanmean(ragas_scores['answer_relevancy']):.3f}")
    print(f"     Answer Correctness: {np.nanmean(ragas_scores['answer_correctness']):.3f}")


def print_ragas_per_question(ragas_scores, questions: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 85)
    print("  📊 PER-QUESTION RAGAS SCORES")
    print("=" * 85)
    print(
        f"\n{'ID':<6} {'Category':<14} {'Recall':>8} {'Precision':>10} "
        f"{'Faithful':>10} {'Relevancy':>10} {'Correct':>9}"
    )
    print(
        f"{'─'*6} {'─'*14} {'─'*8} {'─'*10} {'─'*10} {'─'*10} {'─'*9}"
    )
    for i, q in enumerate(questions):
        recall = ragas_scores["context_recall"][i]
        precision = ragas_scores["context_precision"][i]
        faith = ragas_scores["faithfulness"][i]
        relevancy = ragas_scores["answer_relevancy"][i]
        correct = ragas_scores["answer_correctness"][i]

        def _fmt(v: Any) -> str:
            try:
                fv = float(v)
                if np.isnan(fv):
                    return f"{'nan':>9}"
                return f"{fv:>9.2f}"
            except (TypeError, ValueError):
                return f"{'nan':>9}"

        cnum = float("nan")
        try:
            cnum = float(correct)
        except (TypeError, ValueError):
            pass
        flag = ""
        if not np.isnan(cnum):
            if cnum < 0.5:
                flag = "  ❌"
            elif cnum < 0.7:
                flag = "  ⚠️"

        print(
            f"{q['id']:<6} {q['category']:<14} {_fmt(recall)} {_fmt(precision)} "
            f"{_fmt(faith)} {_fmt(relevancy)} {_fmt(correct)}{flag}"
        )
    print(f"\n{'─'*79}")
    print(
        f"{'AVG':<6} {'':<14} {np.nanmean(ragas_scores['context_recall']):>7.3f} "
        f"{np.nanmean(ragas_scores['context_precision']):>9.3f} "
        f"{np.nanmean(ragas_scores['faithfulness']):>9.3f} "
        f"{np.nanmean(ragas_scores['answer_relevancy']):>9.3f} "
        f"{np.nanmean(ragas_scores['answer_correctness']):>8.3f}"
    )
