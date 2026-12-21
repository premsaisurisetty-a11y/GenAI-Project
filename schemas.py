"""Validated requests and stored audit records."""
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from engine import LEVELS

BTL = Literal["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create", "Unclassified"]
CO = Annotated[str, StringConstraints(pattern=r"^(CO[0-9]+|Unclassified)$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Question(Record):
    id: Annotated[Text, StringConstraints(max_length=80)]
    text: Annotated[Text, StringConstraints(max_length=12000)]
    marks: float | None = Field(default=None, ge=0, le=10000)


class Blueprint(Record):
    co: dict[CO, Probability] = Field(default_factory=dict)
    btl: dict[BTL, Probability] = Field(default_factory=dict)
    tolerance: Probability = 0.10
    max_remember: Probability | None = None
    min_higher_order: Probability | None = None

    @model_validator(mode="after")
    def validate_shares(self):
        for shares in (self.co, self.btl):
            if "Unclassified" in shares:
                raise ValueError("Blueprint targets require classified labels.")
            if shares and abs(sum(shares.values()) - 1) > 0.001:
                raise ValueError("Each supplied set of blueprint shares must total 1.")
        return self


class AuditRequest(Record):
    title: Annotated[Text, StringConstraints(max_length=240)]
    course_code: Annotated[Text, StringConstraints(max_length=80)]
    outcomes: dict[CO, Text] = Field(min_length=1, max_length=80)
    questions: list[Question] = Field(min_length=1, max_length=300)
    blueprint: Blueprint = Field(default_factory=Blueprint)
    use_llm: bool = False

    @model_validator(mode="after")
    def validate_context(self):
        if "Unclassified" in self.outcomes:
            raise ValueError("Unclassified is reserved for suggestions and annotations.")
        if len({question.id for question in self.questions}) != len(self.questions):
            raise ValueError("Question IDs must be unique within a paper.")
        if self.blueprint.co.keys() - self.outcomes.keys():
            raise ValueError("Blueprint contains a CO missing from the course outcomes.")
        return self


class Tag(Record):
    co: CO
    btl: BTL


class Prediction(Tag):
    question: Question
    co_confidence: Probability | None = None
    btl_confidence: Probability | None = None
    signals: dict[str, Tag]
    evidence: str
    flags: list[str]


class AuditRecord(Record):
    id: str
    benchmark_id: str | None = None
    created_at: str
    model_source: str
    judge_model: str = ""
    paper: AuditRequest
    predictions: list[Prediction]


class Annotation(Tag):
    event_id: UUID = Field(strict=False)
    question_id: Text
    annotator_id: Annotated[Text, StringConstraints(max_length=80)]
    notes: str = Field(default="", max_length=5000)
    review_seconds: float | None = Field(default=None, ge=0, le=86400)
    assisted: bool = False


class Distribution(Record):
    basis: Literal["marks", "questions"]
    total: float
    co: dict[str, float]
    btl: dict[str, float]
    warnings: list[str]


def summarize(paper: AuditRequest, tags: list[Tag]) -> Distribution:
    questions = paper.questions
    if len(questions) != len(tags):
        raise ValueError("Every question needs one tag for coverage.")
    weight_by_marks = all(q.marks is not None for q in questions) and sum(q.marks or 0 for q in questions) > 0
    weights = [q.marks for q in questions] if weight_by_marks else [1.0] * len(questions)
    co = dict.fromkeys([*paper.outcomes, "Unclassified"], 0.0)
    btl = dict.fromkeys([*LEVELS, "Unclassified"], 0.0)
    for tag, weight in zip(tags, weights, strict=True):
        co[tag.co] += weight
        btl[tag.btl] += weight
    total = sum(weights)
    warnings = [f"No coverage for {label}." for label in paper.outcomes if not co[label]]
    higher_share = sum(btl[level] for level in LEVELS[3:]) / total
    if not higher_share:
        warnings.append("No Analyze, Evaluate, or Create questions.")
    blueprint = paper.blueprint
    if blueprint.max_remember is not None and btl["Remember"] / total > blueprint.max_remember:
        warnings.append("Remember exceeds the blueprint maximum.")
    if blueprint.min_higher_order is not None and higher_share < blueprint.min_higher_order:
        warnings.append("Higher-order coverage is below the blueprint minimum.")
    for name, targets, actual in (("CO", blueprint.co, co), ("BTL", blueprint.btl, btl)):
        for label in actual:
            if targets and label != "Unclassified":
                delta = actual[label] / total - targets.get(label, 0)
                if abs(delta) > blueprint.tolerance + 1e-12:
                    warnings.append(f"{name} {label} differs from its target by {delta:+.0%}.")
    if not weight_by_marks:
        warnings.append("Coverage uses question counts. Enter marks for every question to compare mark shares.")
    return Distribution(basis="marks" if weight_by_marks else "questions", total=total, co=co, btl=btl, warnings=warnings)
