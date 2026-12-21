from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import csv
import json
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from api import create_app
from engine import LEVELS, llm_judge, parse_questions
from evaluate import experiment, load_dataset, paper_split
from ingest import read_document, read_handout
from pipeline import Pipeline
from reports import BENCHMARK_FIELDS
from schemas import AuditRequest


def dataset(path):
    stages = ["Define", "Explain", "Apply", "Compare", "Justify", "Design"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        for paper in range(8):
            for index, (verb, level) in enumerate(zip(stages, LEVELS, strict=True), 1):
                topic = "network" if index % 2 else "storage"
                for reviewer in ("r1", "r2"):
                    writer.writerow(dict(
                        paper_id=f"paper-{paper}", course_code="SYNTH", question_id=str(index),
                        question_text=f"{verb} {topic} principles in scenario {paper}, item {index}.", marks=4,
                        co_definitions=json.dumps({"CO1": "network principles", "CO2": "storage principles"}),
                        annotator_id=reviewer, faculty_co="CO1" if topic == "network" else "CO2",
                        faculty_btl=level if reviewer == "r1" or index != 1 else "Understand",
                        review_seconds=3, assisted="false",
                    ))


def run_options(source, output, **extra):
    return SimpleNamespace(**{
        "dataset": source, "output": output, "backend": "classical", "checkpoint": None,
        "seed": 42, "epochs": 1, "batch_size": 16, "threshold": 0.65,
        "shots": 0, "llm": False, "llm_runs": 3, **extra,
    })


class ProjectTests(unittest.TestCase):
    def test_pipeline_accepts_reloaded_question_models(self):
        schema_path = Path(__file__).with_name("schemas.py")
        spec = spec_from_file_location("reloaded_paperaudit_schemas", schema_path)
        reloaded = module_from_spec(spec)
        spec.loader.exec_module(reloaded)
        request = reloaded.AuditRequest(
            title="Cloud networking", course_code="CS1", outcomes={"CO1": "Cloud networking"},
            questions=[{"id": "1", "text": "Define cloud networking.", "marks": 4.0}],
        )
        self.assertIsNot(reloaded.AuditRequest, AuditRequest)
        record = Pipeline().predict(request)
        self.assertEqual(record.predictions[0].question.model_dump(), request.questions[0].model_dump())
        self.assertEqual(record.predictions[0].co, "CO1")

    @unittest.skipUnless(os.getenv("TESSDATA_PREFIX") or Path("data/tessdata/eng.traineddata").is_file(),
                         "requires Tesseract English language data")
    def test_scanned_paper_ocr(self):
        import pymupdf
        with pymupdf.open() as original, pymupdf.open() as scanned:
            page = original.new_page()
            page.insert_text((70, 80), "1. Define cloud computing. [4 marks]", fontsize=18)
            raster = page.get_pixmap(dpi=160)
            scanned_page = scanned.new_page()
            scanned_page.insert_image(scanned_page.rect, pixmap=raster)
            data = scanned.tobytes()
        with self.assertRaisesRegex(ValueError, "Enable OCR"):
            read_document("scan.pdf", data)
        questions = parse_questions(read_document("scan.pdf", data, ocr=True))
        self.assertEqual(questions[0]["text"], "Define cloud computing.")
        self.assertEqual(questions[0]["marks"], 4)

    def test_parse_questions_and_handout(self):
        questions = parse_questions("Section A\nQ1(a) Define storage [2 marks]\n(b) Explain replication\n"
                                    "using an example (3 marks)\nOR\n(b) Compare disks [5]\nSection B\n1. Design it")
        self.assertEqual([q["id"] for q in questions], ["A-1(a)", "A-1(b)", "A-1(b)#2", "B-1"])
        self.assertEqual([q["marks"] for q in questions], [2, 3, 5, None])
        self.assertIn("using an example", questions[1]["text"])
        self.assertEqual(read_handout("Course Outcomes\nCO1: Networks\nCO2 Compare databases"),
                         {"CO1": "Networks", "CO2": "Compare databases"})
        self.assertEqual(read_document("sample.txt", b"\xef\xbb\xbfDefine storage"), "Define storage")

    def test_llm_validates_json(self):
        import requests
        with patch.object(requests, "post") as post:
            response = post.return_value
            response.json.return_value = {"choices": [{"message": {"content": '{"co":"CO1","btl":"Apply","evidence":"Uses a subnet rule"}'}}]}
            result = llm_judge("Assign addresses", {"CO1": "Subnetting"}, "http://localhost:9000", "test")
            self.assertEqual(result["btl"], "Apply")
            response.json.return_value = {"choices": [{"message": {"content": '{"co":"CO9","btl":"Apply","evidence":"bad"}'}}]}
            with self.assertRaises(ValueError):
                llm_judge("Assign addresses", {"CO1": "Subnetting"}, "http://localhost:9000", "test")

    def test_revisions_exports_and_validation(self):
        with TemporaryDirectory() as temp, TestClient(create_app(f"sqlite:///{Path(temp) / 'test.db'}", "")) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            extracted = client.post("/extract/questions", files={"document": ("exam.txt", b"1. Define cloud networking [4]")})
            self.assertEqual(extracted.json()[0]["marks"], 4)
            extracted = client.post("/extract/outcomes", files={"document": ("course.txt", b"CO1: Cloud networking")})
            self.assertEqual(extracted.json(), {"CO1": "Cloud networking"})
            response = client.post("/audits", json={
                "title": "Networks", "course_code": "CS1",
                "outcomes": {"CO1": "Cloud networking", "CO2": "Database operations"},
                "questions": [{"id": "1", "text": "Define cloud networking.", "marks": 4}],
                "blueprint": {"co": {"CO1": 0.4, "CO2": 0.6}, "max_remember": 0.3},
            })
            self.assertEqual(response.status_code, 201, response.text)
            url = f"/audits/{response.json()['id']}"
            annotation = {"question_id": "1", "co": "CO1", "btl": "Understand", "annotator_id": "r1",
                          "event_id": str(uuid4()), "assisted": False}
            self.assertEqual(client.post(url + "/annotations", json=annotation).status_code, 200)
            self.assertEqual(client.post(url + "/annotations", json=annotation).status_code, 200)
            self.assertEqual(client.post(url + "/annotations", json={**annotation, "co": "CO2"}).status_code, 422)
            self.assertEqual(client.post(url + "/annotations", json={**annotation, "question_id": "missing"}).status_code, 422)
            for fields in ({"event_id": str(uuid4()), "btl": "Analyze"},
                           {"event_id": str(uuid4()), "btl": "Apply", "assisted": True}):
                self.assertEqual(client.post(url + "/annotations", json={**annotation, **fields}).status_code, 200)
            self.assertEqual(len(client.get(url + "/annotations").json()), 3)
            coverage = client.get(url + "/coverage", params={"reviewer": "r1"}).json()
            self.assertEqual(coverage["basis"], "marks")
            self.assertEqual(coverage["btl"]["Apply"], 4)
            self.assertTrue(any("CO2" in warning for warning in coverage["warnings"]))
            reference = client.get("/benchmark.csv")
            rows = list(csv.DictReader(reference.content.decode("utf-8-sig").splitlines()))
            self.assertEqual([row["faculty_btl"] for row in rows], ["Analyze"])
            rerun = client.post(url + "/rerun")
            self.assertEqual(rerun.status_code, 201, rerun.text)
            self.assertEqual(rerun.json()["benchmark_id"], response.json()["id"])
            newer_url = f"/audits/{rerun.json()['id']}/annotations"
            self.assertEqual(client.post(newer_url, json={**annotation, "event_id": str(uuid4()),
                                                         "annotator_id": "r2", "btl": "Remember"}).status_code, 200)
            reference = client.get("/benchmark.csv")
            rows = list(csv.DictReader(reference.content.decode("utf-8-sig").splitlines()))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["faculty_disagreement"] == "true" for row in rows))
            self.assertIn("Apply", client.get(url + "/report/csv", params={"reviewer": "r1"}).text)
            pdf = client.get(url + "/report/pdf", params={"reviewer": "r1"}).content
            self.assertIn("Networks", PdfReader(BytesIO(pdf)).pages[0].extract_text())
            self.assertIn("Define cloud networking", read_document("report.pdf", pdf))

    def test_research_with_and_without_llm(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "synthetic.csv"
            dataset(source)

            def mock_judge(question, outcomes):
                return {"co": "CO1" if "network" in question else "CO2", "btl": "Understand", "evidence": "Fixture"}

            with patch("evaluate.judge_configuration", return_value=(mock_judge, "example")):
                report = experiment(run_options(source, root / "run", llm=True))
            self.assertEqual(report["test_questions"], 12)
            self.assertEqual(report["test_questions_with_multiple_raters"], 12)
            self.assertEqual(report["systems"]["hybrid"]["all"]["comparisons"], 24)
            self.assertIsNotNone(report["systems"]["hybrid"]["all"]["btl"]["calibration"]["ece"])
            self.assertEqual(report["llm_repeat_agreement"][0]["compared_questions"], 12)
            for a, b in (("train", "test"), ("train", "validation"), ("test", "validation")):
                self.assertFalse(set(report["splits"][a]) & set(report["splits"][b]))
            questions = load_dataset(source)
            original = questions[0]
            questions[-1].text = original.text
            split = paper_split(questions, 42)
            self.assertTrue(any({original.paper_id, questions[-1].paper_id}.issubset(part) for part in map(set, split.values())))
            model = Pipeline.load(root / "run")
            value = model.predict(AuditRequest(outcomes={"CO1": "network principles"},
                                               questions=[{"id": "1", "text": "Define network principles"}],
                                               title="Example", course_code="TEST"))
            self.assertIn("trained", value.predictions[0].signals)
            self.assertIsNotNone(value.predictions[0].btl_confidence)
            self.assertTrue((root / "run" / "reliability.svg").exists())
            report = experiment(run_options(source, root / "offline"))
            self.assertEqual(report["systems"]["llm"]["missing_test_questions"], 12)
            self.assertEqual(report["systems"]["without_llm"]["all"]["comparisons"], 24)

    def test_streamlit_sample_can_be_saved_and_reviewed(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {
            "PAPERAUDIT_DB": f"sqlite:///{Path(temp) / 'test.db'}", "PAPERAUDIT_MODEL": "",
        }):
            app = AppTest.from_file("app.py", default_timeout=15).run()
            self.assertFalse(app.exception)
            next(button for button in app.button if button.label == "Run automatic audit").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), 4)
            self.assertIn("CO1", app.dataframe[0].value["Suggested CO"].tolist())
            self.assertFalse(any(widget.label == "Faculty reviewer ID" for widget in app.text_input))
            self.assertTrue(any(widget.label == "Download PDF report" for widget in app.get("download_button")))
            app.session_state["next_workspace"] = "New audit"
            app.run()
            next(button for button in app.button if button.label == "Extract for review").click().run()
            self.assertFalse(app.exception)
            next(button for button in app.button if button.label == "Run and save audit").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[0].label, "Saved paper")
            next(button for button in app.button if button.label == "Open faculty review").click().run()
            next(widget for widget in app.text_input if widget.label == "Faculty reviewer ID").set_value("r1").run()
            self.assertTrue(any(widget.label == "Faculty CO" for widget in app.selectbox))


if __name__ == "__main__":
    unittest.main()
