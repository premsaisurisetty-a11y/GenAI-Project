"""Read Course Outcome statements from a course handout (or pasted text)."""

from __future__ import annotations

import re

from app.schemas import BloomLevel, CourseOutcome

CO_LINE_RE = re.compile(r"^\s*\|?\s*CO\s*[-.]?\s*(\d{1,2})\s*[:.)\-–|]?\s*(.+)$", re.I)
LEVEL_RE = re.compile(
    r"[\[(|]?\s*(?:BTL|BT|BL|K|L)\s*[-.]?\s*([1-6])\s*[\])|]?\s*$|"
    r"\b(remember|understand|apply|analy[sz]e|evaluate|create)\s*[\])]?\s*$",
    re.I,
)


def parse_course_outcomes(text: str) -> list[CourseOutcome]:
    found: dict[str, CourseOutcome] = {}
    for raw in text.splitlines():
        line = raw.strip()
        m = CO_LINE_RE.match(line)
        if not m:
            continue
        co_id = f"CO{int(m.group(1))}"
        body = m.group(2).replace("|", " ").strip()
        level = None
        if lm := LEVEL_RE.search(body):
            if lm.group(1):
                level = BloomLevel.from_any(int(lm.group(1)))
            else:
                level = BloomLevel.from_any(lm.group(2).replace("analys", "analyz"))
            body = body[: lm.start()].strip()
        body = " ".join(body.split()).rstrip(" .;:-")
        if len(body) < 8:  # e.g. a table cell that only says "CO1"
            continue
        if co_id not in found:
            found[co_id] = CourseOutcome(id=co_id, text=body, expected_level=level)
    return sorted(found.values(), key=lambda c: int(c.id[2:]))
