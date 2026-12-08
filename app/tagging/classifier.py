"""Voter 2: fine-tuned transformer Bloom's classifier (DeBERTa-v3 / RoBERTa).

Train it with `python -m training.train_classifier`. Until a model exists in
settings.CLASSIFIER_DIR, this voter is simply skipped.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.schemas import BLOOM_LEVELS, VoterResult


class BloomClassifier:
    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        temp_file = Path(model_dir) / "temperature.json"
        self.temperature = json.loads(temp_file.read_text())["temperature"] if temp_file.exists() else 1.0

    def predict(self, texts: list[str]) -> list[VoterResult]:
        torch = self.torch
        with torch.no_grad():
            enc = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            logits = self.model(**enc).logits / self.temperature  # temperature scaling (Guo et al., 2017)
            probs = torch.softmax(logits, dim=-1).tolist()
        out = []
        for p in probs:
            pd = {lvl: float(p[i]) for i, lvl in enumerate(BLOOM_LEVELS)}
            best = max(pd, key=pd.get)
            out.append(VoterResult(name="classifier", level=best, probs=pd, confidence=pd[best],
                                   rationale=f"Fine-tuned model, T={self.temperature:.2f}"))
        return out


@lru_cache(maxsize=1)
def load_classifier() -> BloomClassifier | None:
    if not (Path(settings.CLASSIFIER_DIR) / "config.json").exists():
        return None
    try:
        return BloomClassifier(settings.CLASSIFIER_DIR)
    except ImportError:
        return None
