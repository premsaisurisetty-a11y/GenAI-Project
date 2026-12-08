"""Paper-level audit: CO coverage, Bloom's balance and blueprint checks."""

from __future__ import annotations

import re
from collections import defaultdict

from app.config import settings
from app.schemas import (
    BLOOM_LEVELS,
    AuditFlag,
    Blueprint,
    BloomLevel,
    CourseOutcome,
    PaperAuditResult,
    QuestionTag,
)

_NUM_RE = re.compile(r"Q(\d+)")


def _top_number(q_id: str) -> int:
    m = _NUM_RE.match(q_id)
    return int(m.group(1)) if m else 0


def assign_weights(tags: list[QuestionTag]) -> bool:
    """Set each tag's weight = its marks, split across internal-choice ("OR") options.
    Returns True if some marks were missing (then every question counts 1)."""
    missing = any(t.marks is None for t in tags)
    options: dict[int, set[int]] = defaultdict(set)
    for t in tags:
        if t.choice_group is not None:
            options[t.choice_group].add(_top_number(t.q_id))
    for t in tags:
        base = 1.0 if missing else float(t.marks or 0)
        n_opts = len(options[t.choice_group]) if t.choice_group is not None else 1
        t.weight = base / max(n_opts, 1)
    return missing


def audit_paper(
    paper_name: str,
    tags: list[QuestionTag],
    outcomes: list[CourseOutcome],
    blueprint: Blueprint | None,
    components: list[str],
) -> PaperAuditResult:
    flags: list[AuditFlag] = []
    if not tags:
        flags.append(AuditFlag(severity="critical", code="NO_QUESTIONS",
                               message="No questions could be read from this paper."))
        return PaperAuditResult(paper_name=paper_name, total_marks=0, questions=[], co_coverage={},
                                btl_distribution={}, hot_share=0, flags=flags, review_count=0,
                                components_used=components)

    missing_marks = assign_weights(tags)
    if missing_marks:
        flags.append(AuditFlag(severity="info", code="MARKS_MISSING",
                               message="Marks were missing for some questions, so every question counts equally."))
    total = sum(t.weight for t in tags)

    # --- Bloom's distribution -------------------------------------------------
    btl = {lvl: 0.0 for lvl in BLOOM_LEVELS}
    for t in tags:
        btl[t.btl] += t.weight
    btl = {lvl: round(v / total, 4) for lvl, v in btl.items()}
    hot = round(sum(v for lvl, v in btl.items() if lvl.is_higher_order), 4)

    if hot < settings.MIN_HOT_SHARE:
        flags.append(AuditFlag(
            severity="warning", code="LOW_HOT",
            message=f"Only {hot:.0%} of marks test higher-order thinking (Analyze and above); "
                    f"target is at least {settings.MIN_HOT_SHARE:.0%}.",
        ))
    for lvl, share in btl.items():
        if share > settings.MAX_LEVEL_SHARE:
            flags.append(AuditFlag(severity="warning", code="LEVEL_SKEW",
                                   message=f"{share:.0%} of marks are at {lvl.value} level."))
    if blueprint:
        for lvl, target in blueprint.level_share.items():
            got = btl.get(lvl, 0.0)
            if abs(got - target) > settings.BLUEPRINT_TOLERANCE:
                flags.append(AuditFlag(
                    severity="warning", code="BLUEPRINT_GAP",
                    message=f"{lvl.value}: {got:.0%} of marks vs. blueprint {target:.0%}.",
                ))

    # --- CO coverage ------------------------------------------------------------
    co_marks: dict[str, float] = {c.id: 0.0 for c in outcomes}
    unmapped = 0.0
    for t in tags:
        if t.co:
            co_marks[t.co] = co_marks.get(t.co, 0.0) + t.weight
        else:
            unmapped += t.weight
    co_cov = {k: round(v / total, 4) for k, v in sorted(co_marks.items(), key=lambda kv: int(kv[0][2:] or 0))}
    for co, share in co_cov.items():
        if share == 0:
            flags.append(AuditFlag(severity="critical", code="CO_UNCOVERED", message=f"{co} is not assessed by any question."))
        elif len(co_cov) >= 3 and share > 0.4:
            flags.append(AuditFlag(severity="warning", code="CO_DOMINANT", message=f"{co} carries {share:.0%} of the marks."))
    if unmapped and outcomes:
        flags.append(AuditFlag(severity="info", code="CO_UNMAPPED",
                               message=f"{unmapped / total:.0%} of marks could not be mapped to a CO."))

    # A CO that states a target level should get at least one question at that level or above.
    for c in outcomes:
        if not c.expected_level:
            continue
        levels = [t.btl.order for t in tags if t.co == c.id]
        if levels and max(levels) < c.expected_level.order:
            top = BloomLevel.from_any(max(levels)).value
            flags.append(AuditFlag(
                severity="warning", code="CO_LEVEL_LOW",
                message=f"{c.id} targets {c.expected_level.value}, but its questions reach only {top}.",
            ))

    review = sum(t.needs_review for t in tags)
    if review:
        flags.append(AuditFlag(severity="info", code="NEEDS_REVIEW",
                               message=f"{review} of {len(tags)} questions are flagged for faculty review."))
    mismatch = sum(1 for t in tags if t.stated_btl and t.stated_btl != t.btl)
    if mismatch:
        flags.append(AuditFlag(severity="warning", code="TAG_MISMATCH",
                               message=f"{mismatch} question{'s' if mismatch != 1 else ''} {'have' if mismatch != 1 else 'has'} a BTL on the paper that differs from PaperAudit’s."))

    order = {"critical": 0, "warning": 1, "info": 2}
    flags.sort(key=lambda f: order[f.severity])
    return PaperAuditResult(
        paper_name=paper_name,
        total_marks=round(total, 2),  # OR-choices counted once; question count if marks are missing
        questions=tags,
        co_coverage=co_cov,
        btl_distribution=btl,
        hot_share=hot,
        flags=flags,
        review_count=review,
        components_used=components,
    )
