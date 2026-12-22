from __future__ import annotations

from collections import deque
from typing import Any

from .catalog import LAYER_BY_TYPE
from .schemas import DatasetMeta, Graph, Node, NodeValidation, ValidationResult
from .shapes import get_max_total_params, infer_node, resolve_auto_config, validate_trainer_params


def analyze_topology(graph: Graph) -> tuple[list[str], list[str], dict[str, list[str]], dict[str, list[str]]]:
    """
    Validate graph structure and compute topological order.
    Returns (topo_order, global_errors, incoming_map, outgoing_map).
    """
    global_errors: list[str] = []
    if len(graph.nodes) > 200:
        global_errors.append(f"Graph exceeds maximum supported node count ({len(graph.nodes)} > 200).")
    node_map: dict[str, Node] = {}
    for n in graph.nodes:
        if n.id in node_map:
            global_errors.append(f"Duplicate node id {n.id!r}.")
        node_map[n.id] = n

    incoming: dict[str, list[str]] = {nid: [] for nid in node_map}
    outgoing: dict[str, list[str]] = {nid: [] for nid in node_map}

    for e in graph.edges:
        if e.source not in node_map:
            global_errors.append(f"Edge {e.id!r} references missing source {e.source!r}.")
            continue
        if e.target not in node_map:
            global_errors.append(f"Edge {e.id!r} references missing target {e.target!r}.")
            continue
        if e.source == e.target:
            global_errors.append(f"Self-loop on node {e.source!r}.")
            continue
        incoming[e.target].append(e.source)
        outgoing[e.source].append(e.target)

    # Check special singleton nodes
    datasets = [n for n in graph.nodes if n.type == "Dataset"]
    outputs = [n for n in graph.nodes if n.type == "Output"]
    trainers = [n for n in graph.nodes if n.type == "Trainer"]

    if len(datasets) == 0:
        global_errors.append("Graph must contain a Dataset node.")
    elif len(datasets) > 1:
        global_errors.append("Graph must contain exactly one Dataset node.")

    if len(outputs) == 0:
        global_errors.append("Graph must contain an Output node.")
    elif len(outputs) > 1:
        global_errors.append("Graph must contain exactly one Output node.")

    if len(trainers) == 0:
        global_errors.append("Graph must contain a Trainer node.")
    elif len(trainers) > 1:
        global_errors.append("Graph must contain exactly one Trainer node.")

    # Check port constraints
    for nid, n in node_map.items():
        spec = LAYER_BY_TYPE.get(n.type)
        if spec is None:
            continue
        max_in = spec["inputs"]
        inc = incoming[nid]
        if n.type == "Dataset":
            if inc:
                global_errors.append("Dataset node cannot have incoming edges.")
        else:
            if len(inc) == 0:
                global_errors.append(f"Node {n.type} ({nid}) has no incoming edge.")
            elif max_in == 1 and len(inc) > 1:
                global_errors.append(
                    f"Node {n.type} ({nid}) accepts only 1 input, got {len(inc)}. Use Add or Concatenate to merge branches."
                )
        if n.type == "Trainer":
            if outgoing[nid]:
                global_errors.append("Trainer node cannot have outgoing edges.")
            if inc and node_map[inc[0]].type != "Output":
                global_errors.append("Trainer node must connect directly from the Output node.")
        if n.type == "Output":
            if trainers and trainers[0].id not in outgoing[nid]:
                global_errors.append("Output node must connect to the Trainer node.")
            if any(node_map[t].type != "Trainer" for t in outgoing[nid]):
                global_errors.append("Output node may only connect to the Trainer node.")

    # Kahn's topological sort
    indeg = {nid: len(incoming[nid]) for nid in node_map}
    q = deque([nid for nid, deg in indeg.items() if deg == 0])
    topo: list[str] = []
    while q:
        curr = q.popleft()
        topo.append(nid := curr)
        for nxt in outgoing[nid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    if len(topo) != len(node_map):
        global_errors.append("Graph contains a cycle; model architecture must be a DAG.")

    # Check reachability from Dataset and to Trainer (disconnected path check)
    if len(datasets) == 1 and len(trainers) == 1:
        ds_id = datasets[0].id
        tr_id = trainers[0].id

        from_ds: set[str] = set()
        dq = deque([ds_id])
        while dq:
            c = dq.popleft()
            if c in from_ds:
                continue
            from_ds.add(c)
            for nxt in outgoing[c]:
                dq.append(nxt)

        to_tr: set[str] = set()
        tq = deque([tr_id])
        while tq:
            c = tq.popleft()
            if c in to_tr:
                continue
            to_tr.add(c)
            for prev in incoming[c]:
                tq.append(prev)

        if tr_id not in from_ds:
            global_errors.append("No connected path from Dataset to Trainer.")

        for nid, n in node_map.items():
            if nid not in from_ds:
                global_errors.append(f"Node {n.type} ({nid}) is not reachable from Dataset.")
            elif nid not in to_tr:
                global_errors.append(f"Node {n.type} ({nid}) does not lead to Trainer (dead end).")

    return topo, global_errors, incoming, outgoing


def validate_graph(
    graph: Graph,
    meta: DatasetMeta | None,
    capabilities: dict[str, Any] | None = None,
) -> ValidationResult:
    topo, global_errors, incoming, outgoing = analyze_topology(graph)
    node_map = {n.id: n for n in graph.nodes}

    trainer_node = next((n for n in graph.nodes if n.type == "Trainer"), None)
    output_node = next((n for n in graph.nodes if n.type == "Output"), None)

    trainer_params = trainer_node.params if trainer_node else {}
    output_params = output_node.params if output_node else {}
    framework = str(trainer_params.get("framework", "tensorflow"))

    resolved = resolve_auto_config(output_params, trainer_params, meta)
    resolved["framework"] = framework

    node_vals: dict[str, NodeValidation] = {n.id: NodeValidation() for n in graph.nodes}
    out_shapes: dict[str, tuple[int, ...] | None] = {}
    out_tokens: dict[str, bool] = {}

    total_params = 0
    trainable_params = 0
    has_batch_norm = any(n.type == "BatchNormalization" for n in graph.nodes)

    for nid in topo:
        node = node_map[nid]
        inc_ids = incoming[nid]
        in_shapes = [out_shapes.get(src) for src in inc_ids]
        in_toks = [out_tokens.get(src, False) for src in inc_ids]

        o_shape, o_tok, n_params, n_train, errs, warns = infer_node(
            node=node,
            in_shapes=in_shapes,
            in_is_tokens=in_toks,
            meta=meta,
            framework=framework,
            resolved_auto=resolved,
        )

        if node.type == "Trainer":
            t_errs, t_warns = validate_trainer_params(
                trainer_params, framework, resolved, capabilities, has_batch_norm=has_batch_norm
            )
            errs.extend(t_errs)
            warns.extend(t_warns)

        out_shapes[nid] = o_shape
        out_tokens[nid] = o_tok
        total_params += n_params
        trainable_params += n_train

        node_vals[nid] = NodeValidation(
            output_shape=list(o_shape) if o_shape is not None else None,
            params=n_params,
            trainable_params=n_train,
            errors=errs,
            warnings=warns,
        )

    # Also capture any nodes not in topo (due to cycle) with basic framework checks
    for nid, node in node_map.items():
        if nid not in out_shapes and node.type == "Trainer":
            t_errs, t_warns = validate_trainer_params(
                trainer_params, framework, resolved, capabilities, has_batch_norm=has_batch_norm
            )
            node_vals[nid].errors.extend(t_errs)
            node_vals[nid].warnings.extend(t_warns)

    max_total_params = get_max_total_params()
    if total_params > max_total_params:
        global_errors.append(
            f"Model exceeds maximum allowed total parameters ({total_params:,} > {max_total_params:,})."
        )

    has_node_errors = any(len(nv.errors) > 0 for nv in node_vals.values())
    valid = (len(global_errors) == 0) and (not has_node_errors) and (meta is not None)

    return ValidationResult(
        valid=valid,
        nodes=node_vals,
        global_errors=global_errors,
        total_params=total_params,
        trainable_params=trainable_params,
        topo_order=topo,
        resolved=resolved,
    )
