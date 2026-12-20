from __future__ import annotations

from mfcore.catalog import LAYER_BY_TYPE, default_params
from mfcore.graph import validate_graph
from mfcore.schemas import DatasetMeta, Graph, NextLayerCandidate


def next_layers(
    graph: Graph,
    meta: DatasetMeta | None,
    node_id: str,
) -> list[NextLayerCandidate]:
    val = validate_graph(graph, meta)
    node = next((n for n in graph.nodes if n.id == node_id), None)
    if node is None:
        return []

    trainer = next((n for n in graph.nodes if n.type == "Trainer"), None)
    framework = str(trainer.params.get("framework", "tensorflow")) if trainer else "tensorflow"

    nv = val.nodes.get(node_id)
    out_shape = nv.output_shape if nv else None

    cands: list[tuple[str, str]] = []
    if node.type == "Dataset" and meta and meta.kind == "text":
        cands.append(("Embedding", "Maps integer token IDs to dense embedding vectors."))
    elif out_shape is not None and len(out_shape) == 3:
        cands.extend([
            ("Conv2D", "Extract spatial features with a 2D convolution."),
            ("BatchNormalization", "Stabilize and speed up CNN training."),
            ("MaxPooling2D", "Downsample spatial height and width by 2x."),
            ("GlobalAveragePooling2D", "Reduce spatial feature maps to a 1D vector cleanly."),
            ("Flatten", "Flatten feature maps for Dense classification heads."),
            ("Dropout", "Regularize activations to reduce overfitting."),
        ])
    elif out_shape is not None and len(out_shape) == 2:
        cands.extend([
            ("LSTM", "Model sequential dependencies across steps."),
            ("GRU", "Lightweight gated recurrent layer for sequences."),
            ("Bidirectional", "Process sequence in both forward and backward directions."),
            ("Conv1D", "Extract local n-gram / temporal motifs."),
            ("MaxPooling1D", "Downsample sequence length by 2x."),
            ("GlobalAveragePooling1D", "Pool sequence steps into a fixed-size vector."),
            ("Flatten", "Flatten sequence tensor into a 1D vector."),
        ])
    else:
        cands.extend([
            ("Dense", "Add a fully connected hidden representation."),
            ("Dropout", "Prevent overfitting on dense features."),
            ("BatchNormalization", "Normalize dense layer activations."),
            ("Activation", "Apply an explicit non-linearity."),
            ("Output", "Connect to final prediction head."),
        ])

    out: list[NextLayerCandidate] = []
    for ltype, reason in cands:
        spec = LAYER_BY_TYPE.get(ltype)
        if not spec or framework not in spec["frameworks"]:
            continue
        out.append(
            NextLayerCandidate(
                type=ltype,
                label=spec["label"],
                category=spec["category"],
                reason=reason,
                params=default_params(ltype),
            )
        )
    return out
