"""Fuse independently produced signals and apply validation-fitted confidence."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from engine import RUBRIC, baseline
from modeling import Classical, Transformer, classify
from schemas import AuditRecord

PRIORITY = ("trained", "llm", "rule")
LABELS = ("co", "btl")


def rule_signal(base):
    return {label: base[f"baseline_{label}"] for label in LABELS}


def fuse(signals, label, base):
    votes = [signals[source][label] for source in PRIORITY
             if source in signals and signals[source][label] != "Unclassified"]
    counts = Counter(votes)
    winner, count = counts.most_common(1)[0] if counts else ("Unclassified", 0)
    trained = signals.get("trained", {})
    rule = signals.get("rule", {})
    features = [
        count / len(signals),
        float(rule.get(label) == winner),
        float(signals.get("llm", {}).get(label) == winner),
        float(trained.get(label) == winner),
        trained.get(f"{label}_score", 0.0) if trained.get(label) == winner else 0.0,
        base["co_similarity"] if rule.get(label) == winner and label == "co" else 0.0,
        base["co_margin"] if rule.get(label) == winner and label == "co" else 0.0,
        base["btl_levels_hit"] if rule.get(label) == winner and label == "btl" else 0.0,
    ]
    return winner, features


def calibration_key(signals, label):
    return "+".join(sorted(signals)) + "/" + label


def probability(calibration, signals, label, features):
    weights = calibration.get(calibration_key(signals, label))
    if weights is None:
        return None
    logit = weights["intercept"] + np.dot(weights["coefficients"], features)
    return float(1 / (1 + np.exp(-np.clip(logit, -700, 700))))


class Pipeline:
    def __init__(self, model=None, calibration=None, threshold=0.65, source="Rule baseline", llm_model=""):
        self.model = model
        self.calibration = calibration or {}
        self.threshold = threshold
        self.source = source
        self.llm_model = llm_model

    @classmethod
    def load(cls, directory):
        if not directory:
            return cls()
        path = Path(directory)
        info = json.loads((path / "model.json").read_text(encoding="utf-8"))
        if info["backend"] == "classical":
            import joblib
            model = Classical(joblib.load(path / "classical.joblib"))
        elif info["backend"] == "transformer":
            model = Transformer.load(path)
        else:
            raise ValueError("Unrecognized trained model backend.")
        return cls(model, info["calibration"], info["threshold"], info["model_source"], info.get("llm_model", ""))

    def predict(self, paper, judge=None, judge_model="", benchmark_id=None):
        if paper.use_llm and judge is None:
            raise ValueError("Configure an LLM endpoint and model before enabling the judge.")
        predictions = []
        for question in paper.questions:
            base = baseline(question.text, paper.outcomes)
            signals = {"rule": rule_signal(base)}
            flags = list(base["reasons"])
            if self.model is not None:
                signals["trained"] = classify(self.model, question.text, paper.outcomes)
            judgment = None
            if paper.use_llm:
                try:
                    judgment = judge(question.text, paper.outcomes)
                except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError):
                    flags.append("LLM unavailable or returned an invalid response")
                if judgment:
                    signals["llm"] = judgment
            if any(len({tag[label] for tag in signals.values()}) > 1 for label in LABELS):
                flags.append("Classifiers disagree")
            result = {}
            for label in LABELS:
                winner, features = fuse(signals, label, base)
                confidence = None
                if "llm" not in signals or (judge_model and judge_model == self.llm_model):
                    confidence = probability(self.calibration, signals, label, features)
                result.update({label: winner, f"{label}_confidence": confidence})
                if winner == "Unclassified":
                    flags.append(f"{label.upper()} unclassified")
                elif confidence is not None and confidence < self.threshold:
                    flags.append(f"Low calibrated {label.upper()} confidence")
            evidence = [
                "Rubric verbs: " + base["evidence"],
                f"Outcome: {paper.outcomes.get(result['co'], 'No supported course outcome')}",
                f"Cognitive demand: {RUBRIC.get(result['btl'], 'Unclassified')}",
            ]
            if judgment:
                evidence.append(f"LLM rationale: {judgment['evidence']}")
            predictions.append({
                "question": question.model_dump(),
                **result,
                "evidence": "\n".join(evidence),
                "flags": flags,
                "signals": {name: {label: tag[label] for label in LABELS} for name, tag in signals.items()},
            })
        # Streamlit may reload request classes while keeping this pipeline in its resource cache.
        # Validate the output from plain data so it does not depend on the input classes' identities.
        return AuditRecord(id=str(uuid4()), benchmark_id=benchmark_id, created_at=datetime.now(timezone.utc).isoformat(),
                           model_source=self.source, judge_model=judge_model if paper.use_llm else "",
                           paper=paper.model_dump(), predictions=predictions)
