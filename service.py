"""Shared application services for the UI and API."""
from functools import partial
import os

from engine import llm_judge


def configured_judge():
    endpoint, model, key = (os.getenv(name, "") for name in ("LLM_ENDPOINT", "LLM_MODEL", "LLM_API_KEY"))
    if not endpoint or not model:
        return None, ""
    return partial(llm_judge, endpoint=endpoint, model=model, api_key=key), model


def rerun_audit(store, pipeline, record, use_llm):
    request = record.paper.model_copy(update={"use_llm": use_llm})
    judge, name = configured_judge()
    return store.save(pipeline.predict(request, judge, name, benchmark_id=record.benchmark_id or record.id))
