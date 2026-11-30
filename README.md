# PaperAudit: Question Paper CO and Bloom’s Level Checker

## Overview

**PaperAudit** is an automated question paper auditing tool designed to support academic quality assurance and Outcome-Based Education (OBE).

Universities expect examination questions to be mapped to appropriate **Course Outcomes (COs)** and **Bloom’s Taxonomy Levels (BTLs)**. However, this mapping is often performed manually by faculty members, which can be time-consuming, subjective, and inconsistent.

PaperAudit uses a GenAI-assisted classification pipeline to analyse question papers, identify individual questions, map them to their most likely **CO and Bloom’s Level**, provide supporting evidence and confidence scores, and generate an overall audit report.

---

## Problem Statement

Manual CO and Bloom’s Level mapping presents several challenges:

- The same question may be classified differently by different examiners.
- Ambiguous action verbs such as *explain*, *discuss*, and *describe* may not correspond clearly to a single Bloom’s level.
- Course Outcomes are defined using institution-specific curriculum language.
- Question papers may unintentionally overemphasise lower-order cognitive skills.
- Some Course Outcomes may be under-assessed.
- Faculty and audit committees need a quick way to identify these imbalances before an examination.

PaperAudit aims to provide a reliable and explainable quality-assurance layer for this process.

---

## Objectives

The project aims to:

1. Extract individual questions from question papers.
2. Identify the appropriate Course Outcome for each question.
3. Classify each question according to Bloom’s Taxonomy Level.
4. Provide evidence supporting each classification.
5. Assign a confidence score to each prediction.
6. Flag ambiguous or uncertain questions for faculty review.
7. Analyse CO and Bloom’s Level distribution across the complete paper.
8. Detect potential imbalances such as missing higher-order questions or uneven CO coverage.
9. Generate a downloadable audit report.
10. Evaluate the proposed pipeline against established baseline approaches.

---

## System Workflow

```text
Question Paper + Course Handout
              |
              v
      Document Processing
              |
              v
       Question Extraction
              |
              v
     CO / BTL Classification
              |
      +-------+-------+
      |               |
      v               v
   CO Mapping     Bloom's Level
      |               |
      +-------+-------+
              |
              v
      Evidence + Confidence
              |
              v
      Uncertainty Detection
              |
              v
       Paper-Level Audit
              |
              v
       Downloadable Report
```

---

## Key Features

### Question Extraction

PaperAudit processes question papers and extracts individual assessment questions for analysis.

### Course Outcome Mapping

Each question is mapped to its most likely Course Outcome based on the provided course definitions and curriculum context.

### Bloom’s Taxonomy Classification

Questions are classified according to their cognitive demand using Bloom’s Taxonomy.

### Evidence-Based Explanation

Each prediction provides supporting evidence, including:

- Triggering/action verb
- Matched Course Outcome statement
- Cognitive demand

### Confidence Score

Each prediction includes a confidence score indicating the model's certainty.

### Uncertainty Flags

Ambiguous questions are explicitly flagged instead of being silently assigned an unreliable label. Such questions can be routed to faculty for review.

### Paper-Level Audit

PaperAudit aggregates individual predictions to identify:

- Uneven CO coverage
- Missing higher-order questions
- Bloom’s Level distribution
- Mark distribution that does not match the intended blueprint

### Audit Report

The system generates a downloadable report summarising the analysis of the complete question paper.

---

## Research Contribution

The core research contribution of PaperAudit is a **rubric-guided classification and evidence-explanation pipeline with explicit uncertainty flags**.

Instead of treating every AI prediction as equally reliable, the system provides:

```text
Prediction
    +
Supporting Evidence
    +
Confidence
    +
Uncertainty Flag
```

This allows ambiguous questions to be identified for human review.

The project also constructs a **faculty-annotated question-to-CO/BTL benchmark** that records inter-annotator disagreement.

---

## Experimental Evaluation

PaperAudit evaluates the proposed pipeline against multiple approaches:

### 1. Rule-Based Baseline

A baseline based on Bloom’s action-verb matching.

### 2. Fine-Tuned Transformer Classifier

A transformer-based classifier fine-tuned for Bloom’s-level classification.

### 3. LLM-as-a-Judge Baseline

An LLM-based approach used as a comparison baseline.

### Evaluation Metrics

The approaches are evaluated using:

- **Mapping Agreement** with faculty labels
- **Macro-F1**
- **Probability Calibration**
- **Faculty Correction Effort**

The evaluation also considers disagreement between faculty annotators to better understand ambiguous questions.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| FastAPI | Backend API |
| Pydantic | Structured and validated outputs |
| PyTorch | Model development |
| Hugging Face Transformers | Transformer-based classification |
| scikit-learn | Machine learning and evaluation |
| LLM API | LLM-as-a-Judge baseline |
| PyMuPDF | PDF processing |
| Tesseract OCR | OCR for scanned documents |
| PostgreSQL | Data storage |
| ReportLab | PDF report generation |
| Docker | Containerisation |
| GitHub | Version control and collaboration |

---

## Project Structure

```text
PaperAudit/
│
├── README.md
├── backend/
│   ├── api/
│   ├── models/
│   ├── services/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── evaluation/
│
├── reports/
│
├── tests/
│
├── requirements.txt
│
└── Dockerfile
```

> The project structure may evolve as development progresses.

---

## Example Output

For an individual question, PaperAudit aims to produce structured information similar to:

```json
{
  "question": "Analyse the difference between AVL trees and B-trees.",
  "course_outcome": "CO3",
  "bloom_level": "Analyze",
  "evidence": {
    "triggering_verb": "Analyse",
    "cognitive_demand": "Comparison and decomposition of concepts"
  },
  "confidence": 0.87,
  "uncertainty_flag": false
}
```

The system then aggregates these predictions to produce a paper-level audit.

---

## Expected Outcome

PaperAudit aims to provide faculty and academic audit committees with a **reliable, explainable, and reproducible quality gate** for question paper design.

The system is intended to help identify potential CO and Bloom’s Level imbalances before an examination is conducted while keeping faculty members in the loop for uncertain cases.

---

## Project Team

**Surisetti Prem Sai**  
Roll No: `2520030561`

**D. Mohit Venkat Sai**  
Roll No: `2520030106`

**Guide:**  
Jyothsna Datti  
Assistant Professor, CSE

**Department of Computer Science and Engineering**

**Course:** Generative AI and AI Platform Engineering  
**Academic Year:** 2026-27

---

## Project Status

🚧 **Currently under development**

The project is being developed as part of the Generative AI and AI Platform Engineering course. Research evaluation, benchmark construction, model experiments, and the final audit pipeline will be developed progressively.

---

## License

This project is developed for academic and research purposes.
