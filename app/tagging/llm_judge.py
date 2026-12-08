"""Voter 4: rubric-guided LLM-as-a-Judge (also the LLM baseline in RC3).

Works with any OpenAI-compatible endpoint. Set LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL
for Gemini, Groq, a local Ollama server, etc.). Without a key this voter is skipped.

Bias controls (Zheng et al., 2023): temperature 0, a fixed rubric, CO list in a fixed order,
and a strict JSON schema validated with Pydantic (one retry, then the question is flagged).
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from app.config import settings
from app.schemas import BLOOM_LEVELS, BloomLevel, CourseOutcome, VoterResult

RUBRIC = """You are an exam-quality auditor using the revised Bloom's taxonomy.
Levels:
1 Remember - recall facts, definitions, lists.
2 Understand - explain, describe, summarise in own words.
3 Apply - use a method/algorithm/formula on a given problem; write code for a stated task.
4 Analyze - compare, differentiate, break down, find causes or errors.
5 Evaluate - judge, justify, critique, choose the best option with reasons.
6 Create - design or develop something new: a system, algorithm, schema, plan.
Judge the cognitive work the student must do, not just the first verb.
Choose the single Course Outcome the question most directly assesses."""

SCHEMA_HINT = (
    '{"btl": "<Remember|Understand|Apply|Analyze|Evaluate|Create>", "co": "<CO id or null>", '
    '"confidence": <0..1>, "verb": "<key verb>", "reason": "<one sentence>"}'
)


class JudgeOutput(BaseModel):
    btl: BloomLevel
    co: str | None = None
    confidence: float = 0.7
    verb: str = ""
    reason: str = ""


class LLMJudge:
    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)
        self.model = settings.LLM_MODEL

    def _ask(self, question: str, outcomes: list[CourseOutcome]) -> str:
        cos = "\n".join(f"{c.id}: {c.text}" for c in outcomes) or "(no COs provided)"
        msg = (
            f"Course Outcomes:\n{cos}\n\nQuestion:\n{question}\n\n"
            f"Reply with JSON only, exactly in this shape:\n{SCHEMA_HINT}"
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": msg}],
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""

    def judge(self, question: str, outcomes: list[CourseOutcome]) -> VoterResult | None:
        for _ in range(2):  # one retry on malformed output
            try:
                out = JudgeOutput.model_validate(json.loads(self._ask(question, outcomes)))
            except (ValidationError, json.JSONDecodeError, ValueError):
                continue
            conf = min(max(out.confidence, 0.0), 1.0)
            # Turn the single answer into a soft distribution so it can be fused with the others.
            rest = (1 - conf) / 5
            probs = {lvl: (conf if lvl == out.btl else rest) for lvl in BLOOM_LEVELS}
            return VoterResult(name="llm_judge", level=out.btl, probs=probs, confidence=conf,
                               co=out.co, rationale=f"{out.verb}: {out.reason}".strip(": "))
        return None


def load_judge() -> LLMJudge | None:
    if not settings.LLM_API_KEY:
        return None
    try:
        return LLMJudge()
    except ImportError:
        return None
