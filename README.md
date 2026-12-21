# PaperAudit

PaperAudit maps exam questions to course outcomes (COs) and the six levels of Bloom’s revised taxonomy. Faculty can review uncertain mappings, inspect coverage against a blueprint, and export the audit. Independent faculty labels and assisted corrections are stored as separate review modes.

## Run on Windows

From the project folder in PowerShell, install the dependencies in the project environment. Use Python 3.12 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [the faculty workspace](http://127.0.0.1:8501). On **New audit**, try the built-in sample or upload a PDF or UTF-8 text file for the question paper and course handout. You can paste the text instead. **Run automatic audit** extracts the inputs, maps the questions, and opens **Results** with PDF and CSV downloads. **Extract for review** lets you edit the extracted content before running the audit. Enter outcome definitions with one line per CO, such as `CO1: Explain relational database design`. Use bracketed marks such as `[5 marks]` for reliable parsing of pasted papers.

The importer handles common numbered questions, sections, and subparts. Use the review table to repair layout-heavy PDFs, combine shared stems with their subparts, or remove headings. Audit coverage treats each saved row as an item, including alternatives. Represent the blueprint for the set of items you want to assess.

For scanned pages, enable OCR. The PyMuPDF integration uses Tesseract language data available through `TESSDATA_PREFIX`, a local `data/tessdata` folder, or a system Tesseract installation. English data uses the filename `eng.traineddata`. See [PyMuPDF OCR setup](https://pymupdf.readthedocs.io/en/latest/installation.html#enabling-integrated-ocr-support).

## Review and report

- **Results** displays automated mappings, coverage, and flags. Open **Faculty review** from this page to record corrections when needed.
- Enter a pseudonymous faculty ID in **Review**. **Independent** mode hides suggested labels. **Assisted** mode displays suggestions, evidence, and uncertainty flags. Each submission saves both labels and records the initial time from question selection to submission. Later revisions preserve the initial time.
- Optional blueprint targets use lines such as `CO1=40` and `CO2=60` or `Remember=20` and `Apply=80`. Each supplied distribution totals 100%. Separate limits cover recall and higher-order work (Analyze, Evaluate, and Create).
- Coverage uses marks when all saved questions have marks and their total is positive. Otherwise it uses question counts. The report reflects the selected reviewer's assisted corrections for submitted items and model suggestions for the rest.
- **Benchmark** exports the latest label per faculty ID and question, with the independent disagreement tag and optional assisted-study records. The database retains revisions. The default database is the local `paperaudit.db` file.

## API and Docker

Run the API in another PowerShell terminal and open [the generated API docs](http://127.0.0.1:8000/docs).

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The API accepts uploaded files at `POST /extract/questions` and `POST /extract/outcomes`. Send the confirmed paper to `POST /audits` for validated JSON predictions. Use the audit's annotation, coverage, and report endpoints for review and export, and `GET /benchmark.csv` for the research dataset. Retries of annotation requests with the same event ID and same body return the same annotation.

With Docker installed, `docker compose up --build` starts Streamlit, FastAPI, and PostgreSQL. The two browser services bind to localhost by default. Set `PAPERAUDIT_DB` to a SQLAlchemy PostgreSQL URL for a separate database. The included local endpoints rely on workstation access and faculty IDs entered by reviewers.

For a trained container deployment, set `PAPERAUDIT_MODEL=/models/<run-name>` in the Compose environment and put the run folder under `runs/`. Set the Compose build variable `INSTALL_TRANSFORMER=true` for a transformer run and rebuild. Locally, set `PAPERAUDIT_MODEL` to the run directory before starting the app and API. Use model directories produced by your own training jobs.

## LLM judge

The tool runs offline with the rule baseline and any loaded classifier. The optional rubric-guided judge takes a chat-completions URL and model in the sidebar or `LLM_ENDPOINT` and `LLM_MODEL` in the environment. Set `LLM_API_KEY` if required. Enable the judge only when the paper and outcome definitions can be sent to the configured service. API submissions opt in via `use_llm`. The API, experiment, and linked audit action use the environment configuration.

When multiple signals are available, the application takes the plurality vote separately for CO and Bloom level. Ties favor the trained classifier, then the LLM, then the rule baseline. It flags disagreements, weak heuristic evidence, unclassified labels, low calibrated confidence, and judge failures. Confidence is available for signal sets calibrated on validation papers. Serving with a zero-shot LLM configuration also requires the model name captured by that calibration run.

## Run the faculty study

1. Collect representative papers and their course handouts. Use consistent IDs and have at least two faculty members label each question independently. Give everyone the same Bloom rubric and CO definitions. Ask them to record why a question is ambiguous when appropriate.
2. Export **Benchmark** or populate `dataset_template.csv`. Use one row per paper, question, reviewer and review mode. Format `co_definitions` as a JSON object or newline-separated definitions in a quoted CSV cell. The label values for Bloom are Remember, Understand, Apply, Analyze, Evaluate, Create, and Unclassified. Research training uses the independent labels, including disagreements.
3. Run an experiment before viewing the held-out results. The seed assigns groups of whole papers to train, validation, and test sets. Papers with identical normalized question text are kept together to reduce leakage. Collect enough separate paper groups and examples of each Bloom level for meaningful calibration and testing.
4. For a timed assisted study, serve the trained model and open the original held-out paper in **Assisted** mode. Use **Run a new model version** to save a linked audit with the same benchmark paper ID. Have faculty review that version and export the benchmark with assisted records. Use independent cohorts or a counterbalanced study design if comparing time, since repeat exposure can affect review speed.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv\Scripts\python.exe -m evaluate data\faculty.csv runs\roberta-study --llm --llm-runs 3
```

The default checkpoint is `FacebookAI/roberta-base`. The classifier learns Bloom labels per question and whether a supplied CO statement matches the question. Use `--checkpoint` with another compatible sequence model or a local checkpoint. Run with `--backend classical` for a faster TF-IDF logistic baseline. Omit `--llm` for offline experiments. Pass `--shots 3` with `--llm` to study few-shot behavior using training examples.

Each run writes:

- `model.json` and saved weights for serving. Confidence models fit validation-set correctness against individual faculty labels. A calibration model requires both agreements and disagreements in validation.
- `metrics.json` with split membership, sample sizes, CO and Bloom agreement and Cohen’s kappa, six-level Bloom macro-F1, expected calibration error (ECE), component ablations, faculty-pair agreement, repeated LLM agreement, and ambiguous versus clear results.
- `predictions.csv` with a row per available system, held-out question, and independent faculty label. Use these rows for paired comparisons when LLM responses fail on some questions. The report records each system's missing-question count.
- `reliability.svg` when validation produced usable calibration models. The report includes the bin counts and explicit null metrics for unavailable estimates.

`label_change_rate` in the system metrics compares each prediction with the corresponding independent faculty annotation. It estimates correction effort. `observed_correction` and `observed_review_time` use submitted assisted study records, grouped by model and paper where applicable. Paper timing is complete when all questions for that paper and reviewer have timing records.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -B -m unittest -v
```

The tests use temporary papers, a local database, controlled synthetic faculty labels, and a stubbed LLM response. They exercise the software workflow. The project’s research results require the real KLH papers and faculty annotations.

