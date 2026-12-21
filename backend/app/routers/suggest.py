from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from mfcore.graph import validate_graph
from mfcore.schemas import FixOp, Graph
from ..config import DEBUG
from ..jobs.manager import load_dataset_meta
from ..suggest.llm import MissingApiKeyError, ask_gemini_suggestions
from ..suggest.next import next_layers
from ..suggest.patches import apply_fix, validate_fix_op
from ..suggest.rules import analyze_suggestions
from ..suggest.templates import TEMPLATE_LIST, build_template

router = APIRouter(prefix="/api", tags=["suggest"])


def _meta_for_graph(graph: Graph):
    ds_node = next((n for n in graph.nodes if n.type == "Dataset"), None)
    ds_id = str(ds_node.params.get("dataset_id", "")) if ds_node else ""
    meta, _ = load_dataset_meta(ds_id)
    return meta


class NextRequest(BaseModel):
    graph: Graph
    node_id: str


class TemplateRequest(BaseModel):
    dataset_id: str = ""
    framework: str = "tensorflow"


class ApplyFixRequest(BaseModel):
    graph: Graph
    fix: FixOp


@router.post("/suggest")
async def suggest(graph: Graph, request: Request) -> list[dict[str, Any]]:
    jm = request.app.state.job_manager
    caps = await jm.ensure_capabilities()
    meta = _meta_for_graph(graph)
    val = validate_graph(graph, meta, caps)
    items = analyze_suggestions(graph, meta, val, caps)
    return [s.model_dump() for s in items]


@router.post("/suggest/next")
async def suggest_next(req: NextRequest) -> list[dict[str, Any]]:
    meta = _meta_for_graph(req.graph)
    cands = next_layers(req.graph, meta, req.node_id)
    return [c.model_dump() for c in cands]


@router.get("/templates")
async def get_templates() -> list[dict[str, Any]]:
    return TEMPLATE_LIST


@router.post("/templates/{name}")
async def create_from_template(name: str, req: TemplateRequest) -> dict[str, Any]:
    meta, _ = load_dataset_meta(req.dataset_id)
    try:
        g = build_template(name, dataset_id=req.dataset_id, meta=meta, framework=req.framework)
        return g.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/suggest/apply")
async def apply_suggestion_fix(req: ApplyFixRequest) -> dict[str, Any]:
    meta = _meta_for_graph(req.graph)
    trainer = next((n for n in req.graph.nodes if n.type == "Trainer"), None)
    framework = str(trainer.params.get("framework", "tensorflow")) if trainer else "tensorflow"
    if not validate_fix_op(req.fix, req.graph, framework=framework):
        raise HTTPException(status_code=400, detail=f"Invalid or disallowed fix operation: {req.fix.op}")
    try:
        new_graph = apply_fix(req.graph, req.fix, meta=meta)
        return new_graph.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/suggest/llm")
async def suggest_llm(
    graph: Graph,
    request: Request,
    x_gemini_key: str | None = Header(default=None),
) -> dict[str, Any]:
    jm = request.app.state.job_manager
    caps = await jm.ensure_capabilities()
    meta = _meta_for_graph(graph)
    val = validate_graph(graph, meta, caps)
    rules = analyze_suggestions(graph, meta, val, caps)
    try:
        return await asyncio.to_thread(
            ask_gemini_suggestions, graph, meta, val, rules, x_gemini_key
        )
    except MissingApiKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        detail = f"Gemini suggestion failed: {exc}" if DEBUG else "Gemini suggestion failed"
        raise HTTPException(status_code=500, detail=detail)
