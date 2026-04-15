"""
LLM-as-judge evaluation for RAG and Agentic GraphRAG (shared ``LLMJudgeEvaluator``).

Loads ``eval_questions.json`` from the repo root (default **10** rows: Q1–Q10). Pass
``expected_count=10`` or set env ``EVAL_EXPECTED_COUNT=10`` to enforce length.

The judge scores **only** how well the system answer matches the **ground truth** (0–1).
Judge model defaults to ``gpt-5.4``; override with ``EVAL_JUDGE_MODEL`` and ``EVAL_JUDGE_MAX_TOKENS``
(default ``8192``). For OpenAI ``gpt-5+`` ids, ``max_completion_tokens`` and temperature ``1.0``
are applied when the model family is recognized.

Each scored row needs ``question``, ``answer``, and ``ground_truth`` (same shape as
``rag_eval.run_eval`` / ``graphrag_eval`` outputs; ``contexts`` is ignored by the judge).
"""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_eval_questions_path() -> Path:
    return repo_root() / "eval_questions.json"


def load_eval_questions(
    json_path: Optional[str | Path] = None,
    *,
    expected_count: Optional[int] = None,
) -> List[Dict[str, Any]]:
    load_dotenv()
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
    exp = expected_count
    if exp is None:
        raw = os.getenv("EVAL_EXPECTED_COUNT")
        if raw is not None and raw.strip():
            exp = int(raw)
    if exp is not None and len(data) != exp:
        raise ValueError(
            f"eval_questions.json has {len(data)} rows, expected {exp} "
            f"(set EVAL_EXPECTED_COUNT or pass expected_count= to relax)"
        )
    return data


class LLMJudgeVerdict(BaseModel):
    """Single score: alignment of the answer with ground truth, in [0, 1]."""

    match_score: float = Field(
        ge=0,
        le=1,
        description=(
            "How well the system answer matches the ground truth: same facts, no contradictions; "
            "paraphrases OK; penalize major omissions or wrong claims."
        ),
    )
    rationale: str = Field(
        description="One short sentence on why this score fits (no long chain-of-thought)."
    )


JUDGE_SYSTEM = """You compare a system answer to a reference ground-truth answer.

Score only whether the system answer matches the ground truth in meaning and facts.
Wording may differ; paraphrases are fine. Penalize contradictions, wrong facts, or clearly missing key facts from the ground truth.

Return match_score between 0 and 1 inclusive."""


def _gpt_major_version(model: str) -> Optional[int]:
    m = model.lower()
    if not m.startswith("gpt-"):
        return None
    ver = m[4:].split("-")[0].split("_")[0]
    head = ver.split(".")[0]
    try:
        return int(head)
    except ValueError:
        return None


def _build_judge_llm(
    model: str,
    *,
    max_tokens: int,
    temperature: float,
) -> ChatOpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    major = _gpt_major_version(model)
    if major is not None and major >= 5:
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            temperature=1.0,
            max_completion_tokens=max_tokens,
        )
    return ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


class LLMJudgeEvaluator:
    """
    Score eval rows: **ground-truth match only** (0–1).

    Each row should include ``question``, ``answer``, and ``ground_truth``.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> None:
        load_dotenv()
        self.model = model or os.getenv("EVAL_JUDGE_MODEL", "gpt-5.4")
        self.max_tokens = max_tokens or int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "8192"))
        self.temperature = temperature
        self._llm = _build_judge_llm(
            self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        self._structured = self._llm.with_structured_output(LLMJudgeVerdict)

    def score_one(self, row: Dict[str, Any]) -> LLMJudgeVerdict:
        user = (
            f"Question:\n{row['question']}\n\n"
            f"System answer:\n{row['answer']}\n\n"
            f"Ground truth (reference):\n{row['ground_truth']}"
        )
        out = self._structured.invoke(
            [
                SystemMessage(content=JUDGE_SYSTEM),
                HumanMessage(content=user),
            ]
        )
        if not isinstance(out, LLMJudgeVerdict):
            raise TypeError(f"Expected LLMJudgeVerdict, got {type(out)}")
        return out

    def evaluate(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return one dict per row: ``id``, ``match_score``, ``rationale``."""
        scored: List[Dict[str, Any]] = []
        for row in results:
            v = self.score_one(row)
            scored.append(
                {
                    "id": row.get("id"),
                    "match_score": v.match_score,
                    "rationale": v.rationale.strip(),
                }
            )
        return scored

    def evaluate_and_print(
        self,
        results: List[Dict[str, Any]],
        questions: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Run ``evaluate`` and print summary tables (convenience for notebooks)."""
        print(
            f"📊 LLM judge: model={self.model!r} | max_tokens={self.max_tokens} "
            f"| rows={len(results)}"
        )
        scored = self.evaluate(results)
        print_llm_judge_summary(scored)
        print_llm_judge_per_question(scored, questions)
        return scored


def print_llm_judge_summary(scored: List[Dict[str, Any]]) -> None:
    if not scored:
        print("No judge scores to summarize.")
        return
    print("\n✅ LLM judge evaluation complete")
    print("\n" + "=" * 60)
    print("  📊 LLM JUDGE (mean vs ground truth)")
    print("=" * 60)
    vals = [float(s["match_score"]) for s in scored]
    print(f"     Match score: {statistics.mean(vals):.3f}")


def print_llm_judge_per_question(
    scored: List[Dict[str, Any]],
    questions: List[Dict[str, Any]],
) -> None:
    qmap = {q["id"]: q for q in questions}
    print("\n" + "=" * 72)
    print("  📊 PER-QUESTION LLM JUDGE (ground truth match)")
    print("=" * 72)
    print(f"\n{'ID':<6} {'Category':<18} {'Match':>8}")
    print(f"{'─'*6} {'─'*18} {'─'*8}")
    for s in scored:
        q = qmap.get(s["id"], {})
        cat = (q.get("category") or "")[:18]
        m = float(s["match_score"])
        flag = ""
        if m < 0.5:
            flag = "  ❌"
        elif m < 0.7:
            flag = "  ⚠️"
        print(f"{str(s['id']):<6} {cat:<18} {m:>8.2f}{flag}")
    print(f"\n{'─'*72}")
    avg = statistics.mean(float(s["match_score"]) for s in scored)
    print(f"{'AVG':<6} {'':<18} {avg:>8.3f}")
