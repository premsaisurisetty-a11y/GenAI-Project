"""PaperAudit REST service. Run locally with uvicorn api:app."""
from contextlib import asynccontextmanager
import os
from typing import Literal

from fastapi import FastAPI, HTTPException, Response, UploadFile
from pypdf.errors import PdfReadError

from engine import parse_questions
from ingest import read_document, read_handout
from pipeline import Pipeline
from reports import audit_csv, audit_pdf, benchmark_csv
from schemas import Annotation, AuditRecord, AuditRequest, Distribution, Question, summarize
from service import configured_judge, rerun_audit
from storage import Store, reviewer_tags


def create_app(db_url=None, model_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Store(db_url)
        app.state.pipeline = Pipeline.load(model_dir if model_dir is not None else os.getenv("PAPERAUDIT_MODEL"))
        try:
            yield
        finally:
            app.state.store.db.dispose()

    app = FastAPI(title="PaperAudit", version="1.0.0", lifespan=lifespan)

    def record_for(audit_id):
        try:
            return app.state.store.get(audit_id)
        except KeyError:
            raise HTTPException(404, "Audit not found.") from None

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.pipeline.source}

    def extract(document, ocr):
        limit = 25 * 1024 * 1024
        data = document.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, "Document exceeds the 25 MiB extraction limit.")
        try:
            return read_document(document.filename or "", data, ocr=ocr)
        except (ValueError, OSError, PdfReadError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/extract/questions", response_model=list[Question])
    def extract_questions(document: UploadFile, ocr: bool = False):
        questions = parse_questions(extract(document, ocr))
        if not questions:
            raise HTTPException(422, "No questions found.")
        try:
            return [Question.model_validate(item) for item in questions]
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/extract/outcomes", response_model=dict[str, str])
    def extract_outcomes(document: UploadFile, ocr: bool = False):
        outcomes = read_handout(extract(document, ocr))
        if not outcomes:
            raise HTTPException(422, "No course outcomes found.")
        return outcomes

    @app.get("/audits")
    def list_audits():
        return app.state.store.list()

    @app.post("/audits", response_model=AuditRecord, status_code=201)
    def create_audit(paper: AuditRequest):
        judge, model = configured_judge()
        try:
            return app.state.store.save(app.state.pipeline.predict(paper, judge, model))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/audits/{audit_id}", response_model=AuditRecord)
    def read_audit(audit_id: str):
        return record_for(audit_id)

    @app.post("/audits/{audit_id}/rerun", response_model=AuditRecord, status_code=201)
    def rerun(audit_id: str, use_llm: bool = False):
        record = record_for(audit_id)
        try:
            return rerun_audit(app.state.store, app.state.pipeline, record, use_llm)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/audits/{audit_id}/coverage", response_model=Distribution)
    def coverage(audit_id: str, reviewer: str = ""):
        record = record_for(audit_id)
        tags = reviewer_tags(record, app.state.store.history(audit_id), reviewer)
        return summarize(record.paper, tags)

    @app.get("/audits/{audit_id}/annotations")
    def history(audit_id: str):
        record_for(audit_id)
        return app.state.store.history(audit_id)

    @app.post("/audits/{audit_id}/annotations", response_model=Annotation)
    def annotate(audit_id: str, annotation: Annotation):
        record_for(audit_id)
        try:
            return app.state.store.annotate(audit_id, annotation)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/audits/{audit_id}/report/{format}")
    def report(audit_id: str, format: Literal["csv", "pdf"], reviewer: str = ""):
        record = record_for(audit_id)
        history = app.state.store.history(audit_id)
        if format == "csv":
            data, content_type = audit_csv(record, history, reviewer), "text/csv"
        else:
            data, content_type = audit_pdf(record, history, reviewer), "application/pdf"
        return Response(data, media_type=content_type,
                        headers={"Content-Disposition": f'attachment; filename="paperaudit-{record.id}.{format}"'})

    @app.get("/benchmark.csv")
    def benchmark(include_assisted: bool = False):
        store = app.state.store
        records = ((store.get(item["id"]), store.history(item["id"])) for item in store.list())
        return Response(benchmark_csv(records, include_assisted), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="paperaudit-benchmark.csv"'})

    return app


app = create_app()
