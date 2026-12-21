from __future__ import annotations

import json
from typing import Any

from mfcore.catalog import LAYER_BY_TYPE
from mfcore.schemas import DatasetMeta, FixOp, Graph, Suggestion, ValidationResult
from ..config import GEMINI_API_KEY, GEMINI_MODEL
from .patches import validate_fix_op


class MissingApiKeyError(ValueError):
    pass


def ask_gemini_suggestions(
    graph: Graph,
    meta: DatasetMeta | None,
    val: ValidationResult,
    rules: list[Suggestion],
    api_key_override: str | None = None,
    client_override: Any = None,
) -> dict[str, Any]:
    api_key = (api_key_override or "").strip() or GEMINI_API_KEY.strip()
    if not api_key and client_override is None:
        raise MissingApiKeyError("Gemini API key is required (set X-Gemini-Key header or GEMINI_API_KEY).")

    trainer = next((n for n in graph.nodes if n.type == "Trainer"), None)
    framework = str(trainer.params.get("framework", "tensorflow")) if trainer else "tensorflow"

    summary = {
        "framework": framework,
        "dataset": meta.model_dump() if meta else None,
        "nodes": [
            {
                "id": n.id,
                "type": n.type,
                "params": n.params,
                "output_shape": val.nodes[n.id].output_shape if n.id in val.nodes else None,
                "params_count": val.nodes[n.id].params if n.id in val.nodes else 0,
            }
            for n in graph.nodes
        ],
        "edges": [{"source": e.source, "target": e.target} for e in graph.edges],
        "rule_issues": [{"id": s.id, "severity": s.severity, "node_id": s.node_id, "message": s.message} for s in rules],
        "supported_layers": [k for k, v in LAYER_BY_TYPE.items() if framework in v["frameworks"]],
    }

    prompt = (
        "You are an expert deep learning architect reviewing a ModelFlow DAG.\n"
        "Given the graph, dataset metadata, and static rule findings below, provide concise, actionable architecture advice "
        "and optional structured graph fixes.\n"
        "Return ONLY valid JSON with keys:\n"
        '  "advice_markdown": string (concise markdown explanation),\n'
        '  "fixes": array of FixOp objects, each having "op" in '
        '["set_param","insert_after","insert_between","replace_node","remove_node","apply_template"] and matching fields.\n\n'
        f"Context:\n{json.dumps(summary)}"
    )

    if client_override is not None:
        client = client_override
    else:
        from google import genai

        client = genai.Client(api_key=api_key)

    from google.genai import types

    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw_text = getattr(resp, "text", "") or "{}"
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        parsed = {}
    advice = str(parsed.get("advice_markdown", ""))
    raw_fixes = parsed.get("fixes") or []

    valid_fixes: list[dict[str, Any]] = []
    for item in raw_fixes:
        try:
            fix = FixOp.model_validate(item)
            if validate_fix_op(fix, graph, framework=framework):
                valid_fixes.append(fix.model_dump())
        except Exception:
            continue

    return {"advice_markdown": advice, "fixes": valid_fixes}
