"""Load the faculty-annotated benchmark (RC1) and split it by paper.

CSV columns (see data/annotation_template.csv):
  paper_id, course_code, q_id, question, marks, co_list,
  btl_a1, btl_a2, btl_a3, co_a1, co_a2, co_a3, notes
Every annotator's label is kept; the gold label is the majority vote and
`ambiguous` is True whenever annotators disagreed (Plank, 2022).
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.schemas import BloomLevel


@dataclass
class Item:
    paper_id: str
    course_code: str
    q_id: str
    question: str
    marks: float | None
    btl_labels: list[BloomLevel]
    co_labels: list[str]

    @property
    def btl(self) -> BloomLevel:
        return _majority(self.btl_labels)

    @property
    def co(self) -> str | None:
        return _majority(self.co_labels) if self.co_labels else None

    @property
    def ambiguous(self) -> bool:
        return len(set(self.btl_labels)) > 1


def _majority(labels):
    counts = Counter(labels).most_common()
    best = counts[0][1]
    tied = [lab for lab, c in counts if c == best]
    # Tie: prefer the lower Bloom's level (conservative) or the first CO listed.
    if isinstance(tied[0], BloomLevel):
        return min(tied, key=lambda lvl: lvl.order)
    return tied[0]


def load_items(path: str | Path) -> list[Item]:
    items: list[Item] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            btl = [BloomLevel.from_any(row[k]) for k in ("btl_a1", "btl_a2", "btl_a3") if row.get(k, "").strip()]
            cos = [row[k].strip().upper().replace(" ", "") for k in ("co_a1", "co_a2", "co_a3") if row.get(k, "").strip()]
            if not btl or not row.get("question", "").strip():
                continue
            marks = row.get("marks", "").strip()
            items.append(Item(row["paper_id"], row.get("course_code", ""), row["q_id"], row["question"].strip(),
                              float(marks) if marks else None, btl, cos))
    return items


def split_by_paper(items: list[Item], val: float = 0.15, test: float = 0.20, seed: int = 13):
    """Whole papers go to one split only, so test papers are truly unseen."""
    papers = sorted({i.paper_id for i in items})
    random.Random(seed).shuffle(papers)
    n_test = max(1, round(len(papers) * test))
    n_val = max(1, round(len(papers) * val))
    test_p, val_p = set(papers[:n_test]), set(papers[n_test:n_test + n_val])
    tr = [i for i in items if i.paper_id not in test_p | val_p]
    va = [i for i in items if i.paper_id in val_p]
    te = [i for i in items if i.paper_id in test_p]
    return tr, va, te


def agreement_report(items: list[Item]) -> dict:
    """Inter-annotator agreement on Bloom's level (Cohen's kappa for the first two annotators)."""
    from sklearn.metrics import cohen_kappa_score

    pairs = [(i.btl_labels[0].value, i.btl_labels[1].value) for i in items if len(i.btl_labels) >= 2]
    kappa = cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 1 else float("nan")
    return {
        "questions": len(items),
        "papers": len({i.paper_id for i in items}),
        "double_annotated": len(pairs),
        "cohen_kappa_a1_a2": round(float(kappa), 3),
        "ambiguous_share": round(sum(i.ambiguous for i in items) / max(len(items), 1), 3),
    }


if __name__ == "__main__":
    import json
    import sys

    data = load_items(sys.argv[1] if len(sys.argv) > 1 else "data/annotation_template.csv")
    print(json.dumps(agreement_report(data), indent=2))
