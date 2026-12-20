from __future__ import annotations

from collections import defaultdict
from mfcore.graph import analyze_topology
from mfcore.schemas import Graph, Position


def layout_graph(graph: Graph, x_step: int = 260, y_step: int = 160) -> Graph:
    """Arrange DAG nodes left-to-right by longest path depth from source."""
    topo, _, incoming, _ = analyze_topology(graph)
    node_map = {n.id: n for n in graph.nodes}

    depth: dict[str, int] = {}
    for nid in topo:
        inc = incoming.get(nid, [])
        if not inc:
            depth[nid] = 0
        else:
            depth[nid] = max(depth.get(src, 0) for src in inc) + 1

    # Any nodes outside topo (if cycle) keep max+1
    max_d = max(depth.values(), default=0)
    for n in graph.nodes:
        if n.id not in depth:
            max_d += 1
            depth[n.id] = max_d

    cols: dict[int, list[str]] = defaultdict(list)
    for n in graph.nodes:
        cols[depth[n.id]].append(n.id)

    new_nodes = []
    pos_by_id: dict[str, Position] = {}
    for d, nids in cols.items():
        count = len(nids)
        start_y = -((count - 1) * y_step) / 2.0
        for idx, nid in enumerate(nids):
            pos_by_id[nid] = Position(x=float(d * x_step), y=float(start_y + idx * y_step))

    for n in graph.nodes:
        new_nodes.append(n.model_copy(update={"position": pos_by_id[n.id]}))

    return graph.model_copy(update={"nodes": new_nodes})
