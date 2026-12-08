"""Pydantic models: every output PaperAudit produces is validated against these."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class BloomLevel(str, Enum):
    REMEMBER = "Remember"
    UNDERSTAND = "Understand"
    APPLY = "Apply"
    ANALYZE = "Analyze"
    EVALUATE = "Evaluate"
    CREATE = "Create"

    @property
    def order(self) -> int:  # 1..6
        return list(BloomLevel).index(self) + 1

    @property
    def is_higher_order(self) -> bool:  # HOT = Analyze, Evaluate, Create
        return self.order >= 4

    @classmethod
    def from_any(cls, value: str | int) -> "BloomLevel":
        """Accepts 'Apply', 'apply', 'L3', 'BTL3', 'K3', 3."""
        if isinstance(value, int):
            return list(cls)[value - 1]
        v = str(value).strip().lower()
        for lvl in cls:
            if v == lvl.value.lower() or v == lvl.name.lower():
                return lvl
        digits = "".join(ch for ch in v if ch.isdigit())
        if digits and 1 <= int(digits) <= 6:
            return list(cls)[int(digits) - 1]
        raise ValueError(f"Unknown Bloom level: {value!r}")


BLOOM_LEVELS = list(BloomLevel)


class CourseOutcome(BaseModel):
    id: str = Field(..., examples=["CO1"])
    text: str
    expected_level: BloomLevel | None = None  # if the handout states one


class Question(BaseModel):
    q_id: str = Field(..., examples=["Q3b"])
    text: str
    marks: float | None = None
    section: str | None = None
    stated_co: str | None = None          # CO written on the paper, if any
    stated_btl: BloomLevel | None = None  # BTL written on the paper, if any
    choice_group: int | None = None       # questions joined by "OR" share a group


class Evidence(BaseModel):
    verbs: list[str] = Field(default_factory=list)
    matched_co_text: str | None = None
    co_similarity: float | None = None
    reason: str = ""


class VoterResult(BaseModel):
    """One component's vote (rules, classifier or LLM judge)."""
    name: str
    level: BloomLevel | None = None
    probs: dict[BloomLevel, float] = Field(default_factory=dict)
    confidence: float = 0.0
    co: str | None = None
    rationale: str = ""


class QuestionTag(BaseModel):
    q_id: str
    text: str
    marks: float | None = None
    btl: BloomLevel
    co: str | None
    confidence: float = Field(..., ge=0.0, le=1.0)
    co_margin: float | None = None
    evidence: Evidence
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    voters: list[VoterResult] = Field(default_factory=list)
    stated_co: str | None = None
    stated_btl: BloomLevel | None = None
    choice_group: int | None = None
    weight: float = 1.0  # marks share used in the audit (OR-choices are split)

    @field_validator("confidence")
    @classmethod
    def _round(cls, v: float) -> float:
        return round(v, 4)


class Blueprint(BaseModel):
    """Intended share of marks per Bloom level (0..1). Missing levels = no constraint."""
    level_share: dict[BloomLevel, float] = Field(default_factory=dict)


class AuditFlag(BaseModel):
    severity: str = Field(..., pattern="^(info|warning|critical)$")
    code: str
    message: str


class PaperAuditResult(BaseModel):
    paper_name: str
    total_marks: float
    questions: list[QuestionTag]
    co_coverage: dict[str, float]          # CO -> share of marks
    btl_distribution: dict[BloomLevel, float]  # level -> share of marks
    hot_share: float                       # share of marks at Analyze or above
    flags: list[AuditFlag]
    review_count: int
    components_used: list[str]
