"""FastAPI backend. Run: uvicorn app.api.main:app --reload  ->  http://127.0.0.1:8000"""

from __future__ import annotations

import json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response

from app import __version__
from app.ingest.extract import ExtractionError
from app.pipeline import run_audit
from app.report.pdf import build_pdf
from app.schemas import Blueprint, BloomLevel, PaperAuditResult

app = FastAPI(title="PaperAudit API", version=__version__,
              description="Question Paper CO and Bloom's Level Checker")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])  # React dev server


def _blueprint(raw: str | None) -> Blueprint | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return Blueprint(level_share={BloomLevel.from_any(k): float(v) for k, v in data.items()})
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, f"Blueprint must be JSON like {{\"Remember\": 0.2, \"Apply\": 0.3}}: {exc}")


async def _run(paper: UploadFile, handout: UploadFile | None, co_text: str | None,
               blueprint: str | None, use_llm: bool) -> PaperAuditResult:
    paper_bytes = await paper.read()
    handout_bytes = await handout.read() if handout and handout.filename else None
    try:
        return run_audit(
            paper_bytes, paper.filename or "paper.txt",
            handout_bytes, handout.filename if handout else None,
            co_text=co_text, blueprint=_blueprint(blueprint), use_llm=use_llm,
        )
    except ExtractionError as exc:
        raise HTTPException(415, str(exc))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/audit", response_model=PaperAuditResult)
async def audit(
    paper: UploadFile = File(..., description="Question paper: PDF, DOCX or TXT"),
    handout: UploadFile | None = File(None, description="Course handout with CO statements"),
    co_text: str | None = Form(None, description="COs pasted as text, one per line: 'CO1: ...'"),
    blueprint: str | None = Form(None, description='JSON, e.g. {"Remember":0.2,"Apply":0.3}'),
    use_llm: bool = Form(True),
) -> PaperAuditResult:
    return await _run(paper, handout, co_text, blueprint, use_llm)


@app.post("/audit/report", response_class=Response)
async def audit_report(
    paper: UploadFile = File(...),
    handout: UploadFile | None = File(None),
    co_text: str | None = Form(None),
    blueprint: str | None = Form(None),
    use_llm: bool = Form(True),
) -> Response:
    result = await _run(paper, handout, co_text, blueprint, use_llm)
    name = (paper.filename or "paper").rsplit(".", 1)[0]
    return Response(build_pdf(result), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}_audit.pdf"'})


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """A minimal upload page for demos until the React dashboard is built."""
    return """<!doctype html><html><head><meta charset="utf-8"><title>PaperAudit</title>
<style>body{font-family:system-ui,Arial;background:#ECEAE3;color:#14213D;max-width:760px;margin:40px auto;padding:0 20px}
h1{margin-bottom:4px}p{color:#3D4A5C}form{background:#F7F6F2;border:1px solid #D5D3CC;border-radius:12px;padding:24px}
label{display:block;font-weight:600;margin:14px 0 6px}textarea{width:100%;height:110px}
button{margin-top:18px;background:#B3400B;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:15px;cursor:pointer}</style>
</head><body><h1>PaperAudit</h1><p>Question Paper CO and Bloom’s Level Checker</p>
<form action="/audit/report" method="post" enctype="multipart/form-data">
<label>Question paper (PDF, DOCX or TXT)</label><input type="file" name="paper" required>
<label>Course handout (optional)</label><input type="file" name="handout">
<label>Or paste Course Outcomes (CO1: ... one per line)</label><textarea name="co_text"></textarea>
<button type="submit">Generate audit report (PDF)</button></form>
<p>JSON API: <a href="/docs">/docs</a></p></body></html>"""
