"""RC3 metrics: mapping agreement, macro-F1, calibration (ECE) and faculty correction effort."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def expected_calibration_error(confidences: list[float], correct: list[bool], n_bins: int = 10) -> float:
    """Average gap between confidence and accuracy, weighted by bin size (lower is better)."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - corr[mask].mean())
    return float(ece)


def correction_effort(correct: list[bool], flagged: list[bool]) -> dict:
    """How much faculty work the tool leaves.

    reviewed_share: questions faculty must look at (flagged)
    missed_error_rate: wrong AND not flagged — silent mistakes (should be near 0)
    edit_share: questions faculty end up changing (= wrong)
    """
    c = np.asarray(correct, bool)
    f = np.asarray(flagged, bool)
    n = max(c.size, 1)
    return {
        "reviewed_share": round(float(f.sum() / n), 4),
        "edit_share": round(float((~c).sum() / n), 4),
        "missed_error_rate": round(float((~c & ~f).sum() / n), 4),
        "flag_precision": round(float((~c & f).sum() / max(f.sum(), 1)), 4),
    }


def score(gold: list[str], pred: list[str], conf: list[float] | None = None,
          flagged: list[bool] | None = None) -> dict:
    correct = [g == p for g, p in zip(gold, pred)]
    out = {
        "n": len(gold),
        "agreement": round(float(np.mean(correct)), 4) if gold else float("nan"),
        "cohen_kappa": round(float(cohen_kappa_score(gold, pred)), 4) if len(set(gold) | set(pred)) > 1 else float("nan"),
        "macro_f1": round(float(f1_score(gold, pred, average="macro", zero_division=0)), 4),
    }
    if conf is not None:
        out["ece"] = round(expected_calibration_error(conf, correct), 4)
    if flagged is not None:
        out.update(correction_effort(correct, flagged))
    return out
