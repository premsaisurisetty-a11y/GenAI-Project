"""Train, calibrate and evaluate PaperAudit using disjoint groups of exam papers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations
import csv
import json
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score

from engine import LEVELS, baseline, llm_judge, parse_outcomes
from modeling import Classical, Transformer, classify, training_examples
from pipeline import LABELS, calibration_key, fuse, probability, rule_signal
from schemas import Annotation, AuditRequest, Question

VARIANTS = {
    "rule": ("rule",), "llm": ("llm",), "trained": ("trained",),
    "hybrid": ("rule", "trained", "llm"), "without_llm": ("rule", "trained"),
    "without_rule": ("trained", "llm"), "without_trained": ("rule", "llm"),
}


@dataclass
class Example:
    paper_id: str
    course_code: str
    id: str
    text: str
    marks: float | None
    outcomes: dict[str, str]
    annotations: list[Annotation] = field(default_factory=list)
    assisted: list[tuple[Annotation, str, bool | None]] = field(default_factory=list)
    has_ambiguity_note: bool = False

    @property
    def ambiguous(self):
        return len({(a.co, a.btl) for a in self.annotations}) > 1 or self.has_ambiguity_note

def load_dataset(path):
    from uuid import uuid4

    examples = {}
    seen = set()
    contexts = {}
    required = {"paper_id", "course_code", "question_id", "question_text", "marks", "co_definitions",
                "annotator_id", "faculty_co", "faculty_btl"}
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Dataset is missing columns from dataset_template.csv.")
        for number, row in enumerate(reader, 2):
            try:
                paper_id = row["paper_id"].strip()
                if not paper_id:
                    raise ValueError("Paper ID is empty.")
                definitions = row["co_definitions"].strip()
                outcomes = json.loads(definitions) if definitions.startswith("{") else parse_outcomes(definitions)
                q = Question(id=row["question_id"], text=row["question_text"],
                             marks=float(row["marks"]) if row["marks"].strip() else None)
                paper = AuditRequest(title=paper_id, course_code=row["course_code"], questions=[q], outcomes=outcomes)
                signature = (paper.course_code, paper.outcomes)
                if contexts.setdefault(paper_id, signature) != signature:
                    raise ValueError("Course code and definitions must agree within a paper.")
                assisted = (row.get("assisted") or "").strip().lower()
                if assisted not in ("", "false", "0", "true", "1"):
                    raise ValueError("assisted must be true or false.")
                seconds = (row.get("review_seconds") or "").strip()
                label = Annotation(event_id=uuid4(), question_id=q.id, annotator_id=row["annotator_id"],
                                   co=row["faculty_co"].strip(), btl=row["faculty_btl"].strip(),
                                   review_seconds=float(seconds) if seconds else None,
                                   assisted=assisted in ("true", "1"))
                if label.co not in (*outcomes, "Unclassified"):
                    raise ValueError("Faculty CO must match a defined outcome.")
                key = (paper_id, q.id)
                assisted_model = (row.get("assisted_model") or "").strip() if label.assisted else ""
                identity = (*key, label.annotator_id, label.assisted, assisted_model)
                if identity in seen:
                    raise ValueError("Duplicate question, annotator and review mode.")
                seen.add(identity)
                item = examples.setdefault(key, Example(paper_id, paper.course_code, q.id, q.text, q.marks, outcomes))
                if (item.text, item.marks) != (q.text, q.marks):
                    raise ValueError("Repeated question IDs must agree on text and marks.")
                if label.assisted:
                    proposed = ((row.get("suggested_co") or "").strip(), (row.get("suggested_btl") or "").strip())
                    if any(proposed) and (proposed[0] not in (*outcomes, "Unclassified")
                                          or proposed[1] not in (*LEVELS, "Unclassified")):
                        raise ValueError("Assisted suggestions must use valid CO and Bloom labels.")
                    changed = proposed != (label.co, label.btl) if all(proposed) else None
                    item.assisted.append((label, assisted_model or "Unspecified", changed))
                else:
                    item.annotations.append(label)
                    item.has_ambiguity_note |= bool((row.get("ambiguity_notes") or "").strip())
            except (ValueError, AttributeError, TypeError) as exc:
                raise ValueError(f"Dataset row {number}: {exc}") from exc
    benchmark = [item for item in examples.values() if item.annotations]
    if not benchmark:
        raise ValueError("The benchmark needs independent faculty annotations.")
    return benchmark


def paper_split(questions, seed):
    """Keep papers connected by repeated question text in the same split."""
    parents = {q.paper_id: q.paper_id for q in questions}

    def root(paper):
        while parents[paper] != paper:
            parents[paper] = parents[parents[paper]]
            paper = parents[paper]
        return paper

    by_text = {}
    for q in questions:
        normalized = " ".join(re.findall(r"\w+", q.text.casefold()))
        if normalized:
            other = by_text.setdefault(normalized, q.paper_id)
            parents[root(other)] = root(q.paper_id)
    groups = defaultdict(list)
    for paper in sorted(parents):
        groups[root(paper)].append(paper)
    clusters = sorted(groups.values())
    random.Random(seed).shuffle(clusters)
    if len(clusters) < 3:
        raise ValueError("Need at least three independent paper groups for training, calibration and test.")
    size = max(1, round(len(clusters) * 0.2))
    membership = {}
    for name, subset in (("test", clusters[:size]), ("validation", clusters[size:2 * size]),
                         ("train", clusters[2 * size:])):
        membership[name] = sorted(paper for group in subset for paper in group)
    return membership


def judge_configuration(enabled, shots, training):
    endpoint, model, key = (os.getenv(name, "") for name in ("LLM_ENDPOINT", "LLM_MODEL", "LLM_API_KEY"))
    if not enabled:
        return None, ""
    if not endpoint or not model:
        raise ValueError("Set LLM_ENDPOINT and LLM_MODEL to run the LLM evaluation.")
    examples = []
    if shots:
        seen = set()
        for q in training:
            label = q.annotations[0]
            if label.btl in seen:
                continue
            seen.add(label.btl)
            examples.append({"question": q.text, "course_outcomes": q.outcomes, "co": label.co, "btl": label.btl})
            if len(examples) >= shots:
                break
    return partial(llm_judge, endpoint=endpoint, model=model, api_key=key, examples=examples), model


def get_signals(questions, model, judge, runs):
    for q in questions:
        base = baseline(q.text, q.outcomes)
        signals = {"rule": rule_signal(base), "trained": classify(model, q.text, q.outcomes)}
        judgments = []
        if judge:
            for _ in range(runs):
                try:
                    judgments.append(judge(q.text, q.outcomes))
                except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError):
                    judgments.append(None)
            if judgments[0]:
                signals["llm"] = judgments[0]
        yield q, base, signals, judgments


def variants(signals):
    for name, sources in VARIANTS.items():
        wanted = set(sources)
        if wanted.issubset(signals):
            yield name, {key: signals[key] for key in sources}


def calibrate(validation):
    features, outcomes = defaultdict(list), defaultdict(list)
    for q, base, signals, _ in validation:
        for _, selected in variants(signals):
            for label in LABELS:
                winner, values = fuse(selected, label, base)
                key = calibration_key(selected, label)
                for annotation in q.annotations:
                    features[key].append(values)
                    outcomes[key].append(int(winner == getattr(annotation, label)))
    weights = {}
    for key, truth in outcomes.items():
        if len(set(truth)) == 2:
            fitted = LogisticRegression(max_iter=500).fit(features[key], truth)
            weights[key] = {"coefficients": fitted.coef_[0].tolist(), "intercept": float(fitted.intercept_[0]),
                            "validation_comparisons": len(truth)}
    return weights


def kappa(truth, predicted):
    if len(set(truth + predicted)) < 2:
        return None
    return float(cohen_kappa_score(truth, predicted))


def reliability(predicted, truth, bins=10):
    total = len(truth)
    groups = [[] for _ in range(bins)]
    for confidence, correct in zip(predicted, truth, strict=True):
        groups[min(int(confidence * bins), bins - 1)].append((confidence, correct))
    points = []
    for index, group in enumerate(groups):
        if group:
            confidence, accuracy = map(float, np.mean(group, axis=0))
            points.append({"bin_lower": index / bins, "bin_upper": (index + 1) / bins, "n": len(group),
                           "mean_confidence": confidence, "accuracy": accuracy})
    ece = sum(point["n"] * abs(point["mean_confidence"] - point["accuracy"]) for point in points) / total if total else None
    return {"ece": ece, "calibrated_comparisons": total, "bins": points}


def mean(values):
    return float(np.mean(values)) if values else None


def metrics(rows):
    values = {}
    for label in LABELS:
        truth = [row[f"faculty_{label}"] for row in rows]
        predicted = [row[label] for row in rows]
        calibrated = [(row[f"{label}_confidence"], gold == guess)
                      for row, gold, guess in zip(rows, truth, predicted, strict=True)
                      if row[f"{label}_confidence"] is not None]
        confidence, correct = map(list, zip(*calibrated, strict=True)) if calibrated else ([], [])
        support = Counter(truth)
        values[label] = {"agreement": mean([a == b for a, b in zip(truth, predicted, strict=True)]),
                         "kappa": kappa(truth, predicted) if rows else None,
                         "support": dict(support), "calibration": reliability(confidence, correct)}
        if label == "btl":
            values[label]["macro_f1"] = float(f1_score(
                truth, predicted, labels=LEVELS, average="macro", zero_division=0
            )) if rows else None
    values["label_change_rate"] = mean([row["co"] != row["faculty_co"] or row["btl"] != row["faculty_btl"]
                                        for row in rows])
    values["comparisons"] = len(rows)
    values["questions"] = len({(row["paper_id"], row["question_id"]) for row in rows})
    values["review_flag_rate"] = mean([row["flagged"] for row in rows])
    return values


def evaluate(records, calibration, threshold):
    output = defaultdict(list)
    repeated = defaultdict(list)
    per_reviewer_pair = defaultdict(lambda: defaultdict(lambda: ([], [])))
    observed = defaultdict(list)
    observed_changes = defaultdict(list)
    blind_times = defaultdict(list)
    for q, base, signals, judgments in records:
        for annotation, system, changed in q.assisted:
            observed[q.paper_id, annotation.annotator_id, system].append(annotation.review_seconds)
            if changed is not None:
                observed_changes[system].append(changed)
        for annotation in q.annotations:
            blind_times[q.paper_id, annotation.annotator_id, "Independent"].append(annotation.review_seconds)
        for first, second in combinations(sorted(q.annotations, key=lambda a: a.annotator_id), 2):
            for label in LABELS:
                one, two = per_reviewer_pair[first.annotator_id, second.annotator_id][label]
                one.append(getattr(first, label))
                two.append(getattr(second, label))
        for run_index, judgment in enumerate(judgments[1:], 2):
            first = judgments[0]
            repeated[run_index].append((first, judgment))
        for name, selected in variants(signals):
            prediction = {}
            for label in LABELS:
                value, features = fuse(selected, label, base)
                prediction[label] = value
                prediction[f"{label}_confidence"] = probability(calibration, selected, label, features)
            if name == "hybrid" or name.startswith("without_"):
                prediction["flagged"] = (("rule" in selected and bool(base["reasons"])) or any(
                    prediction[label] == "Unclassified" or len({t[label] for t in selected.values()}) > 1
                    or (prediction[f"{label}_confidence"] is not None
                        and prediction[f"{label}_confidence"] < threshold) for label in LABELS))
            else:
                prediction["flagged"] = any(prediction[label] == "Unclassified" for label in LABELS)
            for annotation in q.annotations:
                output[name].append({"system": name, "paper_id": q.paper_id, "course_code": q.course_code,
                                     "question_id": q.id, "annotator_id": annotation.annotator_id,
                                     "ambiguous": q.ambiguous, **prediction,
                                     "faculty_co": annotation.co, "faculty_btl": annotation.btl})
    summary = {}
    for name in VARIANTS:
        rows = output.get(name, [])
        summary[name] = {"all": metrics(rows),
                         "ambiguous": metrics([r for r in rows if r["ambiguous"]]),
                         "clear": metrics([r for r in rows if not r["ambiguous"]]),
                         "missing_test_questions": len(records) - len({(r["paper_id"], r["question_id"]) for r in rows})}
    agreement = []
    for pair, tasks in sorted(per_reviewer_pair.items()):
        agreement.append({"annotators": pair, **{label: {"n": len(a), "kappa": kappa(a, b),
                           "agreement": mean([x == y for x, y in zip(a, b, strict=True)])}
                          for label, (a, b) in tasks.items()}})
    repeat_summary = []
    for index, pairs in sorted(repeated.items()):
        completed = [(a, b) for a, b in pairs if a is not None and b is not None]
        repeat_summary.append({"run": index, "compared_questions": len(completed),
                               "missing_questions": len(pairs) - len(completed),
                               **{label: mean([a[label] == b[label] for a, b in completed]) for label in LABELS}})

    def time_summary(timing):
        counts = Counter(q.paper_id for q, *_ in records)
        return [{"paper_id": paper, "annotator_id": reviewer, "model": model,
                 "timed_questions": sum(t is not None for t in times),
                 "paper_questions": counts[paper], "complete_paper_seconds": sum(times)
                 if len(times) == counts[paper] and all(t is not None for t in times) else None}
                for (paper, reviewer, model), times in sorted(timing.items())]

    return {"systems": summary, "faculty_agreement": agreement, "llm_repeat_agreement": repeat_summary,
            "observed_review_time": {"blind": time_summary(blind_times), "assisted": time_summary(observed)},
            "observed_correction": {system: {"label_change_rate": mean(values), "comparisons": len(values)}
                                    for system, values in sorted(observed_changes.items())}}, [
                row for rows in output.values() for row in rows
            ]


def experiment(args):
    if args.epochs < 1 or args.batch_size < 1 or args.llm_runs < 1 or not 0 <= args.threshold <= 1 or args.shots < 0:
        raise ValueError("Epochs, batch size and repeats must be positive. Shots and threshold must be in range.")
    questions = load_dataset(args.dataset)
    split = paper_split(questions, args.seed)
    training, validation, test = ([q for q in questions if q.paper_id in split[key]]
                                  for key in ("train", "validation", "test"))
    judge, llm_model = judge_configuration(args.llm, args.shots, training)
    destination = Path(args.output).resolve()
    if destination.exists():
        raise ValueError("Use a new output directory for each experiment.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        data = training_examples(training)
        if args.backend == "classical":
            model = Classical.train(data, staging)
            source = "TF-IDF logistic classifiers"
        else:
            model = Transformer.train(data, staging, args.checkpoint, args.epochs, args.batch_size, args.seed)
            source = f"Fine-tuned {args.checkpoint}"
        source = f"{source} [{destination.name}]"
        calibration = calibrate(list(get_signals(validation, model, judge, 1)))
        results = list(get_signals(test, model, judge, args.llm_runs))
        report, rows = evaluate(results, calibration, args.threshold)
        # Few-shot training examples may not be suitable to include in an exported serving artifact.
        metadata = {"backend": args.backend, "model_source": source, "calibration": calibration,
                    "threshold": args.threshold, "llm_model": llm_model if args.shots == 0 else ""}
        report.update({"splits": split, "seed": args.seed, "model_source": source,
                       "llm_model": llm_model or None, "llm_shots_requested": args.shots,
                       "validation_questions": len(validation), "test_questions": len(test),
                       "training_btl_support": dict(Counter(a.btl for q in training for a in q.annotations)),
                       "test_questions_with_multiple_raters": sum(len(q.annotations) > 1 for q in test)})
        for file, contents in (("metrics.json", report), ("model.json", metadata)):
            (staging / file).write_text(json.dumps(contents, indent=2, allow_nan=False), encoding="utf-8")
        with (staging / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_reliability_chart(report, staging)
        staging.rename(destination)
    return report


def write_reliability_chart(report, directory):
    from reportlab.graphics import renderSVG
    from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
    from reportlab.lib.colors import HexColor

    series = {
        label: [(system, result["all"][label]["calibration"]["bins"])
                for system, result in report["systems"].items()
                if result["all"][label]["calibration"]["bins"]]
        for label in LABELS
    }
    if not any(series.values()):
        return
    palette = ["#004C90", "#9F371D", "#16735A", "#5D3F9B", "#995900", "#B02F65", "#333333"]
    drawing = Drawing(860, 385)
    drawing.add(String(34, 353, "PaperAudit held-out reliability", fontName="Helvetica-Bold", fontSize=16))
    drawing.add(String(34, 332, "Observed agreement (vertical) vs. calibrated confidence (horizontal)", fontSize=10))
    grid = HexColor("#CED8DD")
    for index, (label, groups) in enumerate(series.items()):
        left, bottom, size = 55 + 425 * index, 55, 244
        drawing.add(String(left, bottom + size + 12, label.upper(), fontName="Helvetica-Bold"))
        for step in range(6):
            offset = size * step / 5
            drawing.add(Line(left, bottom + offset, left + size, bottom + offset, strokeColor=grid))
            drawing.add(Line(left + offset, bottom, left + offset, bottom + size, strokeColor=grid))
            drawing.add(String(left + offset, bottom - 16, f"{step / 5:.1f}", textAnchor="middle", fontSize=9))
            drawing.add(String(left - 7, bottom + offset - 3, f"{step / 5:.1f}", textAnchor="end", fontSize=9))
        drawing.add(Line(left, bottom, left + size, bottom + size, strokeColor=HexColor("#777777"),
                         strokeDashArray=[4, 4]))
        if not groups:
            drawing.add(String(left + 20, bottom + 100, "No calibrated estimates", fontSize=11))
        for system, bins in groups:
            color = HexColor(palette[list(VARIANTS).index(system)])
            points = [(left + size * point["mean_confidence"], bottom + size * point["accuracy"]) for point in bins]
            if len(points) > 1:
                drawing.add(PolyLine(points, strokeColor=color, strokeWidth=1.5))
            for x, y in points:
                drawing.add(Circle(x, y, 3, fillColor=color, strokeColor=color))
        for order, (system, _) in enumerate(groups):
            color = HexColor(palette[list(VARIANTS).index(system)])
            top = bottom + size - 15 * order
            drawing.add(Circle(left + size + 12, top + 3, 3, fillColor=color, strokeColor=color))
            drawing.add(String(left + size + 20, top, system.replace("_", " "), fontSize=9))
    renderSVG.drawToFile(drawing, str(directory / "reliability.svg"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("output")
    parser.add_argument("--backend", choices=["classical", "transformer"], default="transformer")
    parser.add_argument("--checkpoint", default="FacebookAI/roberta-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--llm", action="store_true", help="Send questions and course outcomes to the configured endpoint.")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--llm-runs", type=int, default=3)
    args = parser.parse_args()
    try:
        report = experiment(args)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(f"Evaluated {report['test_questions']} held-out questions. Results saved to {args.output}.")
