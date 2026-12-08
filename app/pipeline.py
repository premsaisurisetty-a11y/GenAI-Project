"""End-to-end: file in -> validated PaperAuditResult out."""

from __future__ import annotations

from app.audit.engine import audit_paper
from app.ingest.co_parser import parse_course_outcomes
from app.ingest.extract import extract_text
from app.ingest.segment import segment_questions
from app.schemas import Blueprint, CourseOutcome, PaperAuditResult, Question
from app.tagging.classifier import load_classifier
from app.tagging.co_mapper import COMapper
from app.tagging.fusion import fuse
from app.tagging.llm_judge import load_judge
from app.tagging.rule_based import rule_vote


def tag_questions(
    questions: list[Question], outcomes: list[CourseOutcome], use_llm: bool = True
) -> tuple[list, list[str]]:
    mapper = COMapper(outcomes)
    classifier = load_classifier()
    judge = load_judge() if use_llm else None
    components = ["rules", f"co_mapper:{mapper.backend}"]
    if classifier:
        components.append("classifier")
    if judge:
        components.append("llm_judge")

    texts = [q.text for q in questions]
    co_matches = mapper.match_many(texts)
    clf_votes = classifier.predict(texts) if classifier and texts else [None] * len(texts)

    tags = []
    for q, co_match, clf in zip(questions, co_matches, clf_votes):
        voters = [rule_vote(q.text)]
        if clf:
            voters.append(clf)
        if judge:
            if (j := judge.judge(q.text, outcomes)) is not None:
                voters.append(j)
        tags.append(fuse(q, voters, co_match))
    return tags, components


def run_audit(
    paper_bytes: bytes,
    paper_name: str,
    handout_bytes: bytes | None = None,
    handout_name: str | None = None,
    co_text: str | None = None,
    blueprint: Blueprint | None = None,
    use_llm: bool = True,
) -> PaperAuditResult:
    paper_text = extract_text(paper_bytes, paper_name)
    questions = segment_questions(paper_text)

    outcomes: list[CourseOutcome] = []
    if co_text:
        outcomes = parse_course_outcomes(co_text)
    if not outcomes and handout_bytes and handout_name:
        outcomes = parse_course_outcomes(extract_text(handout_bytes, handout_name))
    if not outcomes:  # some papers list their COs on the first page
        outcomes = parse_course_outcomes(paper_text)

    tags, components = tag_questions(questions, outcomes, use_llm=use_llm)
    return audit_paper(paper_name, tags, outcomes, blueprint, components)
