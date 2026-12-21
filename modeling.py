"""Supervised Bloom classification and course-specific outcome matching."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from engine import LEVELS

BLOOM_CLASSES = LEVELS + ["Unclassified"]


def training_examples(questions):
    bloom, matching = [], []
    for question in questions:
        for label in question.annotations:
            bloom.append((question.text, "", BLOOM_CLASSES.index(label.btl)))
            for code, definition in question.outcomes.items():
                matching.append((question.text, definition, int(code == label.co)))
    return bloom, matching


def pair_text(question, definition):
    return f"{question} [CO] {definition}" if definition else question


class Classical:
    def __init__(self, models):
        self.models = models

    @classmethod
    def train(cls, examples, output: Path):
        models = {}
        for task, rows in zip(("btl", "co"), examples, strict=True):
            labels = [label for _, _, label in rows]
            if len(set(labels)) < 2:
                raise ValueError(f"Training split needs at least two observed classes for {task}.")
            model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=500))
            model.fit([pair_text(q, d) for q, d, _ in rows], labels)
            models[task] = model
        joblib.dump(models, output / "classical.joblib")
        return cls(models)

    def probabilities(self, task, pairs, classes):
        model = self.models[task]
        result = np.zeros((len(pairs), classes))
        result[:, model.classes_] = model.predict_proba([pair_text(q, d) for q, d in pairs])
        return result


class Transformer:
    def __init__(self, torch, components, device):
        self.torch = torch
        self.components = components
        self.device = device

    @classmethod
    def train(cls, examples, output, checkpoint, epochs, batch_size, seed):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        for task, rows, classes in zip(("btl", "co"), examples, (len(BLOOM_CLASSES), 2), strict=True):
            if len({label for _, _, label in rows}) < 2:
                raise ValueError(f"Training split needs at least two observed classes for {task}.")
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=classes).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            model.train()
            for _ in range(epochs):
                order = torch.randperm(len(rows)).tolist()
                for start in range(0, len(order), batch_size):
                    batch = [rows[index] for index in order[start:start + batch_size]]
                    encoded = cls.encode(tokenizer, [(q, d) for q, d, _ in batch], device)
                    labels = torch.tensor([label for _, _, label in batch], device=device)
                    optimizer.zero_grad()
                    model(**encoded, labels=labels).loss.backward()
                    optimizer.step()
            model.save_pretrained(output / task)
            tokenizer.save_pretrained(output / task)
            del model, optimizer
        return cls.load(output)

    @staticmethod
    def encode(tokenizer, pairs, device):
        questions, definitions = map(list, zip(*pairs, strict=True))
        return tokenizer(questions, text_pair=definitions if any(definitions) else None,
                         padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)

    @classmethod
    def load(cls, directory):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        components = {}
        for task in ("btl", "co"):
            path = directory / task
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
            components[task] = tokenizer, model.to(device).eval()
        return cls(torch, components, device)

    def probabilities(self, task, pairs, classes):
        tokenizer, model = self.components[task]
        with self.torch.inference_mode():
            batches = [self.encode(tokenizer, pairs[i:i + 16], self.device) for i in range(0, len(pairs), 16)]
            return np.concatenate([model(**batch).logits.softmax(dim=-1).cpu().numpy() for batch in batches])


def classify(model, question, outcomes):
    bloom = model.probabilities("btl", [(question, "")], len(BLOOM_CLASSES))[0]
    best_btl = int(bloom.argmax())
    co_scores = model.probabilities("co", [(question, value) for value in outcomes.values()], 2)[:, 1]
    top = int(co_scores.argmax())
    return {
        "co": list(outcomes)[top] if co_scores[top] >= 0.5 else "Unclassified",
        "btl": BLOOM_CLASSES[best_btl],
        "co_score": float(co_scores[top]),
        "btl_score": float(bloom[best_btl]),
    }
