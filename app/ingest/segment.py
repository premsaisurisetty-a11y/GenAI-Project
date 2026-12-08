"""Split question-paper text into individual questions.

Handles the formats seen in typical university papers:
  1. a) Define normalization. [CO1] [BTL1] (5M)
  Q2 (b) Compare BFS and DFS.   10 Marks   CO2   L4
  PART-A / SECTION B / UNIT-III headings
  "OR" between internal-choice questions
  table rows exported as "1 | a | Define ... | 5 | CO1 | L1"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas import BloomLevel, Question

SECTION_RE = re.compile(r"^\s*(PART|SECTION|UNIT|MODULE)\s*[-:–]?\s*([A-Z0-9IVX]+)\b", re.I)
OR_RE = re.compile(r"^\s*[-–(]*\s*OR\s*[-–)]*\s*$", re.I)
# "1.", "Q1", "Q.1", "1)", "1 a)", "Q1(a)", "1.a"
QSTART_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\.?\s*)?(\d{1,2})\s*(?:[.):\]-]\s*)?"
    r"(?:\(?([a-h])\)|([a-h])[.)])?\s+(?=\S)(.*)$",
    re.I,
)
SUBPART_RE = re.compile(r"^\s*(?:\(([a-h])\)|([a-h])[.)])\s+(.*)$", re.I)
MARKS_RE = re.compile(r"[\[(]?\s*(\d{1,2}(?:\.\d)?)\s*(?:M|Marks?|Mks)\s*[\])]?", re.I)
CO_RE = re.compile(r"[\[(]?\bCO\s*[-.]?\s*(\d{1,2})\b[\])]?", re.I)
BTL_RE = re.compile(r"[\[(]?\b(?:BTL|BT|BL|K|L)\s*[-.]?\s*([1-6])\b[\])]?", re.I)
LONE_INT_RE = re.compile(r"^\s*(\d{1,2})\s*$")
HEADER_HINTS = re.compile(
    r"(max(?:imum)?\.?\s*marks|time\s*:|duration|answer\s+(?:all|any)|instructions|"
    r"course\s*code|reg(?:istration)?\.?\s*no|semester|academic\s+year|q\.?\s*no)",
    re.I,
)


@dataclass
class _Draft:
    number: int
    sub: str | None
    section: str | None
    parts: list[str] = field(default_factory=list)
    marks: float | None = None
    co: str | None = None
    btl: BloomLevel | None = None
    choice_group: int | None = None

    @property
    def q_id(self) -> str:
        return f"Q{self.number}{self.sub or ''}"


def _pull_tags(text: str, draft: _Draft) -> str:
    """Remove marks / CO / BTL tags from text and store them on the draft."""
    if (m := MARKS_RE.search(text)) and draft.marks is None:
        draft.marks = float(m.group(1))
    text = MARKS_RE.sub(" ", text)
    if (m := CO_RE.search(text)) and draft.co is None:
        draft.co = f"CO{int(m.group(1))}"
    text = CO_RE.sub(" ", text)
    if (m := BTL_RE.search(text)) and draft.btl is None:
        draft.btl = BloomLevel.from_any(int(m.group(1)))
    text = BTL_RE.sub(" ", text)
    return text


def _split_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.split("|")]


def _table_row_to_line(cells: list[str]) -> str:
    """'1 | a | Define X | 5 | CO1 | L1' -> '1 a) Define X 5M CO1 L1'."""
    out: list[str] = []
    for i, c in enumerate(cells):
        if not c:
            continue
        if i == 0 and re.fullmatch(r"(?:Q\.?\s*)?\d{1,2}[.)]?", c, re.I):
            out.append(c.rstrip(".)") + ".")
        elif re.fullmatch(r"\(?[a-h]\)?[.)]?", c, re.I) and i <= 2:
            out.append(c.strip("().") + ")")
        elif re.fullmatch(r"\d{1,2}(?:\.\d)?", c) and i > 1:
            out.append(f"{c}M")
        else:
            out.append(c)
    return " ".join(out)


def segment_questions(text: str) -> list[Question]:
    drafts: list[_Draft] = []
    section: str | None = None
    current: _Draft | None = None
    last_number = 0
    choice_counter = 0
    pending_or = False

    def start(number: int, sub: str | None, rest: str) -> None:
        nonlocal current, last_number, pending_or, choice_counter
        group = None
        if pending_or:
            group = drafts[-1].choice_group if drafts else None
            pending_or = False
        elif sub and drafts and drafts[-1].number == number:
            group = drafts[-1].choice_group
        current = _Draft(number=number, sub=sub.lower() if sub else None, section=section, choice_group=group)
        rest = _pull_tags(rest, current)
        if rest.strip():
            current.parts.append(rest.strip())
        drafts.append(current)
        last_number = number

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "|" in line:
            cells = _split_table_row(line)
            if any(re.search(r"q\.?\s*no|question", c, re.I) for c in cells[:2]) and len(cells) > 2:
                continue  # header row
            line = _table_row_to_line(cells)

        if m := SECTION_RE.match(line):
            section = f"{m.group(1).title()} {m.group(2).upper()}"
            continue
        if OR_RE.match(line):
            if drafts:
                choice_counter += 1
                num = drafts[-1].number
                for d in drafts:
                    if d.number == num:
                        d.choice_group = choice_counter
                pending_or = True
            continue
        if current is None and HEADER_HINTS.search(line):
            continue

        m = QSTART_RE.match(line)
        if m:
            number = int(m.group(1))
            plausible = number == last_number + 1 or (current is None and number <= 2) or (
                number == last_number and (m.group(2) or m.group(3))
            )
            if plausible and number <= 40:
                start(number, m.group(2) or m.group(3), m.group(4))
                continue

        if current is not None and (sm := SUBPART_RE.match(line)):
            start(current.number, sm.group(1) or sm.group(2), sm.group(3))
            continue

        if current is None:
            continue  # still in the paper header

        # lone integer: next question number, or marks of the current one
        if li := LONE_INT_RE.match(line):
            n = int(li.group(1))
            if n == last_number + 1 and current.parts:
                start(n, None, "")
            elif current.marks is None and n <= 25:
                current.marks = float(n)
            continue

        rest = _pull_tags(line, current)
        if rest.strip():
            current.parts.append(rest.strip())

    # A parent like "Q1" with no text but sub-parts (a, b...) is just a container: drop it.
    numbers_with_subs = {d.number for d in drafts if d.sub}
    questions: list[Question] = []
    for d in drafts:
        body = " ".join(" ".join(d.parts).split())
        if not body and d.sub is None and d.number in numbers_with_subs:
            continue
        if not body:
            continue
        questions.append(
            Question(
                q_id=d.q_id,
                text=body,
                marks=d.marks,
                section=d.section,
                stated_co=d.co,
                stated_btl=d.btl,
                choice_group=d.choice_group,
            )
        )
    return questions
