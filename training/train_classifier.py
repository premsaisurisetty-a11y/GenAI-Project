"""Fine-tune a Bloom's-level classifier and calibrate it with temperature scaling.

  pip install -r requirements-ml.txt
  python -m training.train_classifier --data data/benchmark.csv --model microsoft/deberta-v3-base

Writes the model to models/bloom-classifier/ (with temperature.json). PaperAudit picks it up
automatically as voter 2. A free Colab T4 GPU is enough for a few thousand questions.
Tip: pre-train on a public Bloom's dataset first, then fine-tune on the KLH training papers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.schemas import BLOOM_LEVELS
from training.dataset import load_items, split_by_paper

LABELS = [lvl.value for lvl in BLOOM_LEVELS]


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Pick T that minimises validation negative log-likelihood (Guo et al., 2017)."""
    import torch

    lg = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--out", default="models/bloom-classifier")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from datasets import Dataset
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    train, val, test = split_by_paper(load_items(args.data))
    print(f"train {len(train)} · val {len(val)} · test {len(test)} questions (split by paper)")

    tok = AutoTokenizer.from_pretrained(args.model)

    def to_ds(items):
        ds = Dataset.from_dict({"text": [i.question for i in items], "label": [i.btl.order - 1 for i in items]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)

    ds_train, ds_val = to_ds(train), to_ds(val)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=6, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}
    )

    def metrics(p):
        preds = p.predictions.argmax(-1)
        return {"macro_f1": f1_score(p.label_ids, preds, average="macro"), "acc": float((preds == p.label_ids).mean())}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="runs/bloom", learning_rate=args.lr, per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=32, num_train_epochs=args.epochs, weight_decay=0.01,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="macro_f1", report_to=[], seed=13,
        ),
        train_dataset=ds_train, eval_dataset=ds_val, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    trainer.train()

    pred = trainer.predict(ds_val)
    temperature = fit_temperature(pred.predictions, pred.label_ids)
    print(f"validation: {pred.metrics} · fitted temperature T={temperature:.3f}")

    out = Path(args.out)
    trainer.save_model(out)
    tok.save_pretrained(out)
    (out / "temperature.json").write_text(json.dumps({"temperature": temperature}))
    print(f"saved to {out}. Evaluate on the held-out test papers with: python -m evaluation.evaluate --data {args.data}")


if __name__ == "__main__":
    main()
