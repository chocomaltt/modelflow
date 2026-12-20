from __future__ import annotations

from fastapi import APIRouter, Request

from mfcore.graph import validate_graph
from mfcore.schemas import Graph, ValidationResult
from ..jobs.manager import load_dataset_meta

router = APIRouter(prefix="/api/graph", tags=["graph"])


@router.post("/validate", response_model=ValidationResult)
async def validate(graph: Graph, request: Request) -> ValidationResult:
    jm = request.app.state.job_manager
    caps = await jm.ensure_capabilities()
    ds_node = next((n for n in graph.nodes if n.type == "Dataset"), None)
    ds_id = str(ds_node.params.get("dataset_id", "")) if ds_node else ""
    meta, _ = load_dataset_meta(ds_id)
    return validate_graph(graph, meta, caps)
