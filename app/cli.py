"""Command line: python -m app.cli PAPER [--handout FILE | --cos FILE] [--out report.pdf] [--json out.json]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.pipeline import run_audit
from app.report.pdf import build_pdf
from app.schemas import Blueprint, BloomLevel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="paperaudit", description="Audit a question paper for CO coverage and Bloom's balance.")
    ap.add_argument("paper", type=Path)
    ap.add_argument("--handout", type=Path, help="course handout with CO statements")
    ap.add_argument("--cos", type=Path, help="text file with 'CO1: ...' lines")
    ap.add_argument("--blueprint", help='JSON, e.g. \'{"Remember":0.2,"Apply":0.3}\'')
    ap.add_argument("--out", type=Path, help="write the PDF report here")
    ap.add_argument("--json", type=Path, help="write the full JSON result here")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM judge even if a key is set")
    a = ap.parse_args(argv)

    bp = None
    if a.blueprint:
        bp = Blueprint(level_share={BloomLevel.from_any(k): float(v) for k, v in json.loads(a.blueprint).items()})
    result = run_audit(
        a.paper.read_bytes(), a.paper.name,
        a.handout.read_bytes() if a.handout else None, a.handout.name if a.handout else None,
        co_text=a.cos.read_text(encoding="utf-8") if a.cos else None,
        blueprint=bp, use_llm=not a.no_llm,
    )

    print(f"\n{result.paper_name}: {len(result.questions)} questions, {result.total_marks:g} marks, "
          f"higher-order {result.hot_share:.0%}, {result.review_count} flagged for review")
    print(f"components: {', '.join(result.components_used)}\n")
    print(f"{'Q':<6}{'Marks':>6}  {'CO':<5}{'Bloom':<11}{'Conf':>5}  Review")
    for q in result.questions:
        m = f"{q.marks:g}" if q.marks is not None else "-"
        print(f"{q.q_id:<6}{m:>6}  {q.co or '-':<5}{q.btl.value:<11}{q.confidence:>5.2f}  "
              f"{'; '.join(q.review_reasons) if q.needs_review else ''}")
    print("\nFindings:")
    for f in result.flags:
        print(f"  [{f.severity.upper():8}] {f.message}")

    if a.json:
        a.json.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nJSON written to {a.json}")
    if a.out:
        a.out.write_bytes(build_pdf(result))
        print(f"PDF report written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
