# PaperAudit — Question Paper CO and Bloom’s Level Checker

Tags every question in a question paper with a **Course Outcome (CO)** and a **Bloom’s Taxonomy Level (BTL)**
as Pydantic-validated JSON, flags uncertain questions for faculty review, audits the whole paper for
CO coverage and Bloom’s balance, and generates a downloadable PDF audit report.

Generative AI and AI Platform Engineering · KL University Hyderabad · A.Y. 2026–27
Team: Surisetti Prem Sai (2520030561), D. Mohit Venkat Sai (2520030106) · Guide: Jyothsna Datti

---

## Architecture → code

| Layer (review deck, slide 8) | Code |
|---|---|
| 1 · Input: paper + handout, upload UI → FastAPI | `app/api/main.py`, `app/cli.py` |
| 2 · Ingestion: text extraction, question segmenter, CO parser, Pydantic schema | `app/ingest/`, `app/schemas.py` |
| 3 · Hybrid tagging: ① verb rules ② fine-tuned classifier ③ CO mapper ④ LLM judge | `app/tagging/` |
| 4 · Fusion & uncertainty: calibrated confidence, model agreement, CO margin | `app/tagging/fusion.py` |
| 5 · Audit & output: CO coverage, BTL mix, blueprint, PDF report | `app/audit/engine.py`, `app/report/pdf.py` |
| Benchmark (RC1) | `data/annotation_template.csv`, `training/dataset.py` |
| Fine-tuning + temperature scaling | `training/train_classifier.py` |
| Evaluation (RC3): agreement, κ, macro-F1, ECE, correction effort | `evaluation/` |

Components switch on automatically when available:

| Component | Status out of the box | How to enable |
|---|---|---|
| ① Rule-based verb matcher | on | edit `app/tagging/bloom_lexicon.py` to match your rubric |
| ③ CO mapper | on (TF-IDF) | `pip install sentence-transformers` → Sentence-BERT is used automatically |
| ② Fine-tuned classifier | off | train it (below); it is loaded from `models/bloom-classifier/` |
| ④ LLM-as-a-Judge | off | set `LLM_API_KEY` (and `LLM_BASE_URL`, `LLM_MODEL`) in `.env` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# command line
python -m app.cli data/sample/sample_paper.txt --handout data/sample/sample_handout.txt --out report.pdf

# web API + demo upload page
uvicorn app.api.main:app --reload
# open http://127.0.0.1:8000  (upload page)   http://127.0.0.1:8000/docs  (API docs)

# tests
pytest
```

### API

| Method | Path | Body (multipart form) | Returns |
|---|---|---|---|
| GET | `/health` | — | status |
| POST | `/audit` | `paper` file, optional `handout` file or `co_text`, `blueprint` JSON, `use_llm` | full JSON result |
| POST | `/audit/report` | same | PDF report |

Blueprint example: `{"Remember": 0.2, "Understand": 0.2, "Apply": 0.3, "Analyze": 0.2, "Evaluate": 0.05, "Create": 0.05}`

## Phase 2 — models

```bash
pip install -r requirements-ml.txt

# 1. Build the benchmark: one row per question, 2–3 faculty labels each (data/annotation_template.csv)
python -m training.dataset data/benchmark.csv            # inter-annotator agreement report

# 2. Fine-tune + calibrate (Colab T4 is enough)
python -m training.train_classifier --data data/benchmark.csv --model microsoft/deberta-v3-base

# 3. Compare systems on held-out papers
python -m evaluation.evaluate --data data/benchmark.csv --cos data/course_outcomes.json --out results.json
```

`--cos` takes `{"25CS2201": {"CO1": "…", "CO2": "…"}}`. Splits are **by paper**, so test papers are never seen in training.

## Tuning the review flag

Set in `.env` (see `.env.example`): `CONFIDENCE_TAU` (default 0.55), `CO_MARGIN_DELTA` (0.05),
`CO_MIN_SIMILARITY` (0.10), voter weights `W_RULES`, `W_CLASSIFIER`, `W_LLM`, and audit rules
`MIN_HOT_SHARE`, `MAX_LEVEL_SHARE`, `BLUEPRINT_TOLERANCE`. Tune τ and δ on validation papers to trade
missed errors against faculty workload (`missed_error_rate` vs. `reviewed_share` in the evaluation).

## Roadmap

- [x] Phase 1 — ingestion, rule-based tagging, CO mapping, fusion + review flags, paper audit, PDF report, API, CLI, tests
- [ ] Collect KLH papers + handouts; faculty annotation (RC1)
- [ ] Sentence-BERT CO mapper; LLM judge prompts tuned on validation papers
- [ ] Fine-tune DeBERTa-v3 / RoBERTa; temperature scaling
- [ ] React upload + review dashboard; PostgreSQL store for papers, tags and faculty corrections
- [ ] Full evaluation + ablation (RC3); Docker deployment
