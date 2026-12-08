"""Combine the voters into one tag per question and decide whether faculty must review it (RC2)."""

from __future__ import annotations

from app.config import settings
from app.schemas import BLOOM_LEVELS, BloomLevel, Evidence, Question, QuestionTag, VoterResult
from app.tagging.co_mapper import COMatch
from app.tagging.rule_based import find_verbs

WEIGHTS = {"rules": "W_RULES", "classifier": "W_CLASSIFIER", "llm_judge": "W_LLM"}
# With rules alone the system is never very sure: cap its confidence so weak cases get reviewed.
RULES_ONLY_CAP = 0.75


def fuse(question: Question, voters: list[VoterResult], co_match: COMatch) -> QuestionTag:
    fused = {lvl: 0.0 for lvl in BLOOM_LEVELS}
    wsum = 0.0
    for v in voters:
        w = getattr(settings, WEIGHTS.get(v.name, "W_RULES"))
        for lvl, p in v.probs.items():
            fused[lvl] += w * p
        wsum += w
    fused = {lvl: p / wsum for lvl, p in fused.items()}
    level: BloomLevel = max(fused, key=fused.get)
    confidence = fused[level]
    names = {v.name for v in voters}
    if names == {"rules"}:
        confidence = min(confidence, RULES_ONLY_CAP)

    reasons: list[str] = []
    if confidence < settings.CONFIDENCE_TAU:
        reasons.append(f"low confidence ({confidence:.2f} < {settings.CONFIDENCE_TAU})")
    model_votes = {v.name: v.level for v in voters if v.name in ("classifier", "llm_judge")}
    if len(model_votes) == 2 and len(set(model_votes.values())) > 1:
        reasons.append("classifier and LLM judge disagree")
    if not find_verbs(question.text):
        reasons.append("no Bloom action verb found")

    co = co_match.co
    llm = next((v for v in voters if v.name == "llm_judge" and v.co), None)
    if co_match.co is None:
        if not question.stated_co:
            reasons.append("no Course Outcomes provided")
        co = question.stated_co
    else:
        if co_match.similarity < settings.CO_MIN_SIMILARITY:
            reasons.append("weak match to every CO")
        if len(co_match.ranked) > 1 and co_match.margin < settings.CO_MARGIN_DELTA:
            reasons.append(f"two COs match almost equally ({co_match.ranked[0][0]}, {co_match.ranked[1][0]})")
        if llm and llm.co and llm.co != co_match.co:
            reasons.append(f"LLM judge prefers {llm.co}")

    # The examiner's own tags on the paper: a mismatch is exactly what an audit should surface.
    if question.stated_btl and question.stated_btl != level:
        reasons.append(f"paper says {question.stated_btl.value}, model says {level.value}")
    if question.stated_co and co and question.stated_co != co:
        reasons.append(f"paper says {question.stated_co}, model says {co}")

    verbs = [verb for _, _, verb in find_verbs(question.text)]
    evidence = Evidence(
        verbs=list(dict.fromkeys(verbs))[:5],
        matched_co_text=co_match.co_text,
        co_similarity=round(co_match.similarity, 3) if co_match.co else None,
        reason="; ".join(v.rationale for v in voters if v.rationale),
    )
    return QuestionTag(
        q_id=question.q_id,
        text=question.text,
        marks=question.marks,
        btl=level,
        co=co,
        confidence=confidence,
        co_margin=round(co_match.margin, 3) if co_match.co else None,
        evidence=evidence,
        needs_review=bool(reasons),
        review_reasons=reasons,
        voters=voters,
        stated_co=question.stated_co,
        stated_btl=question.stated_btl,
        choice_group=question.choice_group,
    )
