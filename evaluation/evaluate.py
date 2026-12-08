"""Compare systems on the held-out test papers (RC3).

  python -m evaluation.evaluate --data data/benchmark.csv [--split test|all] [--out results.json]

Systems: rule-based baseline, LLM-as-a-Judge (if LLM_API_KEY is set), fine-tuned classifier
(if models/bloom-classifier exists) and the PaperAudit hybrid. Results are also broken down
into ambiguous vs. clear questions.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

from app.schemas import CourseOutcome, Question
from app.tagging.classifier import load_classifier
from app.tagging.co_mapper import COMapper
from app.tagging.fusion import fuse
from app.tagging.llm_judge import load_judge
from app.tagging.rule_based import rule_vote
from evaluation.metrics import score
from training.dataset import Item, load_items, split_by_paper


def _outcomes_for(items: list[Item], co_texts: dict[str, dict[str, str]]) -> dict[str, list[CourseOutcome]]:
    by_course: dict[str, list[CourseOutcome]] = {}
    for course, cos in co_texts.items():
        by_course[course] = [CourseOutcome(id=k, text=v) for k, v in sorted(cos.items())]
    return by_course


def run(items: list[Item], co_texts: dict[str, dict[str, str]]) -> dict:
    clf = load_classifier()
    judge = load_judge()
    outcomes = _outcomes_for(items, co_texts)
    preds: dict[str, list[tuple[str, float, bool]]] = defaultdict(list)
    co_preds: list[tuple[str | None, str | None]] = []

    mappers = {c: COMapper(o) for c, o in outcomes.items()}
    for it in items:
        cos = outcomes.get(it.course_code, [])
        q = Question(q_id=it.q_id, text=it.question, marks=it.marks)
        rules = rule_vote(it.question)
        preds["rule_based"].append((rules.level.value, rules.confidence, False))
        voters = [rules]
        if clf:
            v = clf.predict([it.question])[0]
            preds["fine_tuned"].append((v.level.value, v.confidence, False))
            voters.append(v)
        if judge and (j := judge.judge(it.question, cos)):
            preds["llm_judge"].append((j.level.value, j.confidence, False))
            voters.append(j)
        match = mappers[it.course_code].match_many([it.question])[0] if it.course_code in mappers else \
            COMapper([]).match_many([it.question])[0]
        tag = fuse(q, voters, match)
        preds["paperaudit_hybrid"].append((tag.btl.value, tag.confidence, tag.needs_review))
        co_preds.append((it.co, tag.co))

    gold = [i.btl.value for i in items]
    amb = [i.ambiguous for i in items]
    results = {}
    for system, rows in preds.items():
        if len(rows) != len(items):
            continue  # a voter failed on some items; skip rather than misreport
        p = [r[0] for r in rows]
        c = [r[1] for r in rows]
        f = [r[2] for r in rows] if system == "paperaudit_hybrid" else None
        res = {"all": score(gold, p, c, f)}
        for name, keep in (("ambiguous", True), ("clear", False)):
            idx = [k for k, a in enumerate(amb) if a == keep]
            if idx:
                res[name] = score([gold[k] for k in idx], [p[k] for k in idx], [c[k] for k in idx])
        results[system] = res
    co_pairs = [(g, p or "-") for g, p in co_preds if g]
    if co_pairs:
        results["co_mapping"] = score([g for g, _ in co_pairs], [p for _, p in co_pairs])
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="benchmark CSV")
    ap.add_argument("--cos", help='JSON {"25CS2201": {"CO1": "text", ...}} with CO statements per course')
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--out", help="write results JSON here")
    a = ap.parse_args()

    items = load_items(a.data)
    if a.split == "test":
        items = split_by_paper(items)[2]
    co_texts = json.load(open(a.cos, encoding="utf-8")) if a.cos else {}
    results = run(items, co_texts)
    print(json.dumps(results, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
