import io
import json
from pathlib import Path

import pytest

from app.audit.engine import audit_paper
from app.ingest.co_parser import parse_course_outcomes
from app.ingest.extract import extract_text
from app.ingest.segment import segment_questions
from app.pipeline import run_audit, tag_questions
from app.report.pdf import build_pdf
from app.schemas import BloomLevel, CourseOutcome, Question
from app.tagging.rule_based import rule_vote
from evaluation.metrics import correction_effort, expected_calibration_error, score

SAMPLE = Path(__file__).parent.parent / "data" / "sample"
PAPER = (SAMPLE / "sample_paper.txt").read_text()
HANDOUT = (SAMPLE / "sample_handout.txt").read_text()


# ---------- ingestion ----------
def test_segment_sample_paper():
    qs = segment_questions(PAPER)
    ids = [q.q_id for q in qs]
    assert ids == ["Q1a", "Q1b", "Q1c", "Q1d", "Q2a", "Q3a", "Q4", "Q5", "Q6", "Q7"]
    q2 = qs[4]
    assert q2.marks == 10 and q2.stated_co == "CO2" and q2.stated_btl == BloomLevel.APPLY
    assert "relational tables" in q2.text and "[10M]" not in q2.text
    assert qs[4].choice_group == qs[5].choice_group is not None   # Q2 OR Q3
    assert qs[9].choice_group is None                             # Q7 is compulsory
    assert qs[0].section == "Part A"


def test_segment_table_rows():
    text = "Q.No | Sub | Question | Marks | CO | BTL\n1 | a | Define entropy. | 2 | CO1 | L1\n1 | b | Compare ID3 and C4.5. | 8 | CO2 | L4"
    qs = segment_questions(text)
    assert [q.q_id for q in qs] == ["Q1a", "Q1b"]
    assert qs[1].marks == 8 and qs[1].stated_co == "CO2" and qs[1].stated_btl == BloomLevel.ANALYZE


def test_co_parser():
    cos = parse_course_outcomes(HANDOUT)
    assert [c.id for c in cos] == ["CO1", "CO2", "CO3", "CO4", "CO5"]
    assert cos[3].expected_level == BloomLevel.ANALYZE
    assert cos[0].text.startswith("Understand the basic concepts")


def test_extract_docx_and_pdf():
    import docx
    from reportlab.pdfgen import canvas

    d = docx.Document()
    d.add_paragraph("1. Explain normalization. [5M] CO1")
    buf = io.BytesIO(); d.save(buf)
    assert "Explain normalization" in extract_text(buf.getvalue(), "p.docx")

    pbuf = io.BytesIO(); c = canvas.Canvas(pbuf)
    c.drawString(72, 750, "1. Compare TCP and UDP with suitable examples. [10M] CO2"); c.save()
    assert "Compare TCP and UDP" in extract_text(pbuf.getvalue(), "p.pdf")


# ---------- tagging ----------
@pytest.mark.parametrize("text,level", [
    ("Define a primary key.", BloomLevel.REMEMBER),
    ("Explain the working of a B+ tree.", BloomLevel.UNDERSTAND),
    ("Write a program to reverse a linked list.", BloomLevel.APPLY),
    ("Differentiate between process and thread.", BloomLevel.ANALYZE),
    ("Justify your answer: is BCNF always better than 3NF?", BloomLevel.EVALUATE),
    ("Design an algorithm to detect cycles in a directed graph.", BloomLevel.CREATE),
])
def test_rule_vote(text, level):
    assert rule_vote(text).level == level


def test_fusion_flags_mismatch_and_validates():
    cos = parse_course_outcomes(HANDOUT)
    q = Question(q_id="Q7", text="Describe the ACID properties of a transaction.", marks=10,
                 stated_co="CO2", stated_btl=BloomLevel.UNDERSTAND)
    tags, comps = tag_questions([q], cos, use_llm=False)
    t = tags[0]
    assert t.co == "CO5" and t.btl == BloomLevel.UNDERSTAND
    assert t.needs_review and any("paper says CO2" in r for r in t.review_reasons)
    assert 0 <= t.confidence <= 1
    json.loads(t.model_dump_json())  # serialisable, schema-valid


# ---------- audit ----------
def test_audit_sample():
    res = run_audit(PAPER.encode(), "paper.txt", co_text=HANDOUT, use_llm=False)
    assert res.total_marks == 50                      # OR-choices counted once
    assert abs(sum(res.btl_distribution.values()) - 1) < 1e-6
    codes = {f.code for f in res.flags}
    assert "LOW_HOT" in codes and "CO_LEVEL_LOW" in codes


def test_audit_uncovered_co():
    cos = [CourseOutcome(id="CO1", text="Explain sorting algorithms and their complexity"),
           CourseOutcome(id="CO2", text="Design graph algorithms for shortest paths and spanning trees")]
    qs = [Question(q_id="Q1", text="Explain the complexity of merge sort.", marks=10)]
    tags, comps = tag_questions(qs, cos, use_llm=False)
    res = audit_paper("p", tags, cos, None, comps)
    assert any(f.code == "CO_UNCOVERED" and "CO2" in f.message for f in res.flags)


def test_pdf_report():
    res = run_audit(PAPER.encode(), "paper.txt", co_text=HANDOUT, use_llm=False)
    pdf = build_pdf(res)
    assert pdf[:4] == b"%PDF" and len(pdf) > 3000


# ---------- metrics ----------
def test_metrics():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0
    assert expected_calibration_error([0.9, 0.9], [False, False]) == pytest.approx(0.9)
    ce = correction_effort([True, False, False], [False, True, False])
    assert ce["missed_error_rate"] == pytest.approx(1 / 3, abs=1e-3)
    s = score(["Apply", "Remember"], ["Apply", "Apply"], [0.8, 0.6], [False, True])
    assert s["agreement"] == 0.5 and "ece" in s and "reviewed_share" in s


# ---------- API ----------
def test_api():
    from fastapi.testclient import TestClient

    from app.api.main import app

    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    files = {"paper": ("paper.txt", PAPER.encode(), "text/plain")}
    r = c.post("/audit", files=files, data={"co_text": HANDOUT, "use_llm": "false"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["questions"]) == 10 and body["total_marks"] == 50
    r = c.post("/audit/report", files=files, data={"co_text": HANDOUT, "use_llm": "false",
                                                   "blueprint": '{"Remember":0.2,"Apply":0.4}'})
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    r = c.post("/audit", files={"paper": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
