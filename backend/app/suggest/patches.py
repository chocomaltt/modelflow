from __future__ import annotations

import uuid
from typing import Any

from mfcore.catalog import (
    LAYER_BY_TYPE,
    OPTIMIZER_BY_ID,
    default_params,
)
from mfcore.exports import DEFAULT_EXPORT_BY_FRAMEWORK, is_valid_export_spec
from mfcore.schemas import DatasetMeta, Edge, FixOp, Graph, Node
from .layout import layout_graph
from .templates import TEMPLATE_LIST, build_template


def _new_node_id(existing: set[str]) -> str:
    while True:
        cand = f"n_{uuid.uuid4().hex[:6]}"
        if cand not in existing:
            return cand


def _new_edge_id(existing: set[str]) -> str:
    while True:
        cand = f"e_{uuid.uuid4().hex[:6]}"
        if cand not in existing:
            return cand


_SINGLETON_NODE_TYPES = ("Dataset", "Output", "Trainer")


def validate_fix_op(fix: FixOp, graph: Graph, framework: str = "tensorflow") -> bool:
    node_ids = {n.id for n in graph.nodes}
    if fix.op == "set_param":
        if not fix.node_id or fix.node_id not in node_ids or not fix.param:
            return False
        node = next(n for n in graph.nodes if n.id == fix.node_id)
        spec = LAYER_BY_TYPE.get(node.type)
        if not spec:
            return False
        valid_params = {p["name"] for p in spec["params"]}
        return fix.param in valid_params
    if fix.op == "insert_after":
        if not fix.node_id or fix.node_id not in node_ids or not fix.layer_type:
            return False
        node = next(n for n in graph.nodes if n.id == fix.node_id)
        if node.type in ("Output", "Trainer"):
            return False
        spec = LAYER_BY_TYPE.get(fix.layer_type)
        return bool(spec and framework in spec["frameworks"] and fix.layer_type not in _SINGLETON_NODE_TYPES)
    if fix.op == "insert_between":
        if not fix.source_id or not fix.target_id or not fix.layer_type:
            return False
        if fix.source_id not in node_ids or fix.target_id not in node_ids:
            return False
        if not any(e.source == fix.source_id and e.target == fix.target_id for e in graph.edges):
            return False
        spec = LAYER_BY_TYPE.get(fix.layer_type)
        return bool(spec and framework in spec["frameworks"] and fix.layer_type not in _SINGLETON_NODE_TYPES)
    if fix.op == "replace_node":
        if not fix.node_id or fix.node_id not in node_ids or not fix.layer_type:
            return False
        node = next(n for n in graph.nodes if n.id == fix.node_id)
        if node.type in _SINGLETON_NODE_TYPES or fix.layer_type in _SINGLETON_NODE_TYPES:
            return False
        spec = LAYER_BY_TYPE.get(fix.layer_type)
        return bool(spec and framework in spec["frameworks"])
    if fix.op == "remove_node":
        if not fix.node_id or fix.node_id not in node_ids:
            return False
        node = next(n for n in graph.nodes if n.id == fix.node_id)
        return node.type not in _SINGLETON_NODE_TYPES
    if fix.op == "apply_template":
        return bool(fix.template and any(t["name"] == fix.template for t in TEMPLATE_LIST))
    return False


def apply_fix(
    graph: Graph,
    fix: FixOp,
    meta: DatasetMeta | None = None,
) -> Graph:
    nodes = [n.model_copy(deep=True) for n in graph.nodes]
    edges = [e.model_copy(deep=True) for e in graph.edges]
    node_ids = {n.id for n in nodes}
    edge_ids = {e.id for e in edges}

    if fix.op == "apply_template":
        if not fix.template:
            raise ValueError("apply_template requires template name")
        ds = next((n for n in nodes if n.type == "Dataset"), None)
        tr = next((n for n in nodes if n.type == "Trainer"), None)
        ds_id = str(ds.params.get("dataset_id", "")) if ds else ""
        fw = str(tr.params.get("framework", "tensorflow")) if tr else "tensorflow"
        return build_template(fix.template, dataset_id=ds_id, meta=meta, framework=fw)

    if fix.op == "set_param":
        for n in nodes:
            if n.id == fix.node_id and fix.param:
                n.params[fix.param] = fix.value
                # If changing framework, ensure exports stay valid
                if n.type == "Trainer" and fix.param == "framework":
                    fw = str(fix.value)
                    n.params["exports"] = DEFAULT_EXPORT_BY_FRAMEWORK.get(fw, [])
                    opt = str(n.params.get("optimizer", "adam"))
                    if opt in OPTIMIZER_BY_ID and fw not in OPTIMIZER_BY_ID[opt]["frameworks"]:
                        n.params["optimizer"] = "adam"
                return Graph(version=graph.version, nodes=nodes, edges=edges)
        raise ValueError(f"Node {fix.node_id!r} not found")

    if fix.op == "insert_after":
        if not fix.node_id or fix.node_id not in node_ids or not fix.layer_type:
            raise ValueError("insert_after requires valid node_id and layer_type")
        target_node = next(n for n in nodes if n.id == fix.node_id)
        if target_node.type in ("Output", "Trainer"):
            raise ValueError(f"Cannot insert a layer after {target_node.type} node")
        if fix.layer_type in _SINGLETON_NODE_TYPES:
            raise ValueError(f"Cannot insert singleton node type {fix.layer_type!r}")
        nid = _new_node_id(node_ids)
        params = {**default_params(fix.layer_type), **(fix.params or {})}
        new_node = Node(id=nid, type=fix.layer_type, params=params)
        nodes.append(new_node)

        rewired = False
        for e in edges:
            if e.source == fix.node_id and (fix.target_id is None or e.target == fix.target_id):
                e.source = nid
                rewired = True
        edges.append(Edge(id=_new_edge_id(edge_ids), source=fix.node_id, target=nid))
        if not rewired and fix.target_id and fix.target_id in node_ids:
            edges.append(Edge(id=_new_edge_id(edge_ids | {edges[-1].id}), source=nid, target=fix.target_id))
        return layout_graph(Graph(version=graph.version, nodes=nodes, edges=edges))

    if fix.op == "insert_between":
        if not fix.source_id or not fix.target_id or not fix.layer_type:
            raise ValueError("insert_between requires source_id, target_id, and layer_type")
        if fix.layer_type in _SINGLETON_NODE_TYPES:
            raise ValueError(f"Cannot insert singleton node type {fix.layer_type!r}")
        nid = _new_node_id(node_ids)
        params = {**default_params(fix.layer_type), **(fix.params or {})}
        nodes.append(Node(id=nid, type=fix.layer_type, params=params))
        found = False
        for e in edges:
            if e.source == fix.source_id and e.target == fix.target_id:
                e.target = nid
                found = True
                break
        if not found:
            raise ValueError(f"No edge from {fix.source_id!r} to {fix.target_id!r}")
        edges.append(Edge(id=_new_edge_id(edge_ids), source=nid, target=fix.target_id))
        return layout_graph(Graph(version=graph.version, nodes=nodes, edges=edges))

    if fix.op == "replace_node":
        if not fix.node_id or not fix.layer_type:
            raise ValueError("replace_node requires node_id and layer_type")
        if fix.layer_type in _SINGLETON_NODE_TYPES:
            raise ValueError(f"Cannot replace node with {fix.layer_type}")
        for n in nodes:
            if n.id == fix.node_id:
                if n.type in _SINGLETON_NODE_TYPES:
                    raise ValueError(f"Cannot replace {n.type} node")
                n.type = fix.layer_type
                n.params = {**default_params(fix.layer_type), **(fix.params or {})}
                return Graph(version=graph.version, nodes=nodes, edges=edges)
        raise ValueError(f"Node {fix.node_id!r} not found")

    if fix.op == "remove_node":
        if not fix.node_id or fix.node_id not in node_ids:
            raise ValueError(f"Node {fix.node_id!r} not found")
        target_node = next(n for n in nodes if n.id == fix.node_id)
        if target_node.type in _SINGLETON_NODE_TYPES:
            raise ValueError(f"Cannot remove {target_node.type} node")
        inc = [e for e in edges if e.target == fix.node_id]
        out = [e for e in edges if e.source == fix.node_id]
        kept_edges = [e for e in edges if e.target != fix.node_id and e.source != fix.node_id]
        if len(inc) == 1:
            src = inc[0].source
            for oe in out:
                kept_edges.append(Edge(id=_new_edge_id(edge_ids), source=src, target=oe.target))
                edge_ids.add(kept_edges[-1].id)
        nodes = [n for n in nodes if n.id != fix.node_id]
        return layout_graph(Graph(version=graph.version, nodes=nodes, edges=kept_edges))

    raise ValueError(f"Unknown fix op {fix.op!r}")
