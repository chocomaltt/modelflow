from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.suggest.llm as llm_mod
from app.jobs.manager import JobManager
from app.main import create_app
from app.suggest.next import next_layers
from app.suggest.patches import apply_fix
from app.suggest.rules import analyze_suggestions
from app.suggest.templates import TEMPLATE_LIST, build_template
from mfcore.catalog import default_params
from mfcore.graph import validate_graph
from mfcore.schemas import DatasetMeta, Edge, Graph, Node


def _tab_meta(task="multiclass", num_classes=3, n_train=200) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_t",
        kind="tabular",
        task=task,
        input_shape=[8],
        input_dtype="float32",
        num_classes=num_classes if task != "regression" else 0,
        n_targets=1,
        n_train=n_train,
        n_val=50,
    )


def _img_meta(h=32, w=32, c=3, n_train=2000) -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_i",
        kind="image",
        task="multiclass",
        input_shape=[h, w, c],
        input_dtype="uint8",
        num_classes=10,
        scale=1.0 / 255.0,
        n_train=n_train,
        n_val=200,
    )


def _txt_meta() -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_x",
        kind="text",
        task="binary",
        input_shape=[40],
        input_dtype="int32",
        num_classes=2,
        vocab_size=2000,
        n_train=1000,
        n_val=200,
    )


def _chain(specs: list[tuple[str, str, dict]], framework="tensorflow") -> Graph:
    nodes = []
    edges = []
    for i, (nid, nt, ov) in enumerate(specs):
        p = {**default_params(nt), **ov}
        if nt == "Trainer":
            p["framework"] = framework
            if framework == "pytorch" and "exports" not in ov:
                p["exports"] = [{"format": "pt_state_dict", "quantization": "none", "options": {}}]
        nodes.append(Node(id=nid, type=nt, params=p))
        if i > 0:
            edges.append(Edge(id=f"e{i}", source=specs[i - 1][0], target=nid))
    return Graph(nodes=nodes, edges=edges)


def test_every_template_valid_for_both_frameworks():
    metas = {
        "tabular_mlp_classifier": _tab_meta("multiclass", 3),
        "tabular_mlp_regressor": _tab_meta("regression"),
        "small_cnn": _img_meta(32, 32, 3),
        "text_lstm": _txt_meta(),
        "text_conv1d": _txt_meta(),
    }
    for tmpl in TEMPLATE_LIST:
        name = tmpl["name"]
        meta = metas[name]
        for fw in ("tensorflow", "pytorch"):
            g = build_template(name, dataset_id=meta.dataset_id or "", meta=meta, framework=fw)
            res = validate_graph(g, meta)
            assert res.valid, f"Template {name} invalid for {fw}: {res}"


def test_rules_fire_and_fixes_resolve():
    # 1. Output units & activation & loss mismatches
    g1 = _chain([
        ("d", "Dataset", {"dataset_id": "ds_t"}),
        ("h1", "Dense", {"units": 16}),
        ("out", "Output", {"units": 7, "activation": "sigmoid"}),
        ("tr", "Trainer", {"loss": "mse", "learning_rate": 0.5, "batch_size": 5000}),
    ])
    meta_mc = _tab_meta("multiclass", 3, n_train=100)
    sug1 = analyze_suggestions(g1, meta_mc)
    ids1 = {s.id for s in sug1}
    assert {"output_units_mismatch", "multiclass_sigmoid_mismatch", "multiclass_loss_mismatch", "lr_high_adaptive", "batch_size_exceeds_train"} <= ids1

    g1_fixed = g1
    for s in sug1:
        if s.fix:
            g1_fixed = apply_fix(g1_fixed, s.fix, meta_mc)
    ids1_after = {s.id for s in analyze_suggestions(g1_fixed, meta_mc)}
    assert not ({"output_units_mismatch", "multiclass_sigmoid_mismatch", "multiclass_loss_mismatch", "lr_high_adaptive", "batch_size_exceeds_train"} & ids1_after)

    # 2. Binary & Regression mismatches + SGD lr + mixed_precision tiny
    g_bin = _chain([
        ("d", "Dataset", {"dataset_id": "ds_t"}),
        ("h1", "Dense", {"units": 16, "activation": "linear"}),
        ("h2", "Dense", {"units": 8}),
        ("out", "Output", {"activation": "softmax"}),
        ("tr", "Trainer", {"optimizer": "sgd", "learning_rate": 1e-6, "loss": "mse", "mixed_precision": True}),
    ])
    meta_bin = _tab_meta("binary", 2)
    ids_bin = {s.id for s in analyze_suggestions(g_bin, meta_bin)}
    assert {"binary_softmax_mismatch", "binary_loss_mismatch", "lr_sgd_range", "mixed_precision_tiny", "linear_dense_h1"} <= ids_bin

    g_reg = _chain([
        ("d", "Dataset", {"dataset_id": "ds_t"}),
        ("drop0", "Dropout", {"rate": 0.8}),
        ("out", "Output", {"activation": "sigmoid"}),
        ("tr", "Trainer", {"loss": "binary_crossentropy"}),
    ])
    meta_reg = _tab_meta("regression")
    ids_reg = {s.id for s in analyze_suggestions(g_reg, meta_reg)}
    assert {"regression_activation_mismatch", "regression_loss_mismatch", "dropout_first_drop0", "dropout_high_drop0"} <= ids_reg
    # Fix dropout first + regression
    for s in analyze_suggestions(g_reg, meta_reg):
        if s.id == "dropout_first_drop0" and s.fix:
            g_reg = apply_fix(g_reg, s.fix, meta_reg)
    assert all(n.type != "Dropout" for n in g_reg.nodes)

    # 3. Dense on 4D image + fix inserts GAP
    g_4d = _chain([
        ("d", "Dataset", {"dataset_id": "ds_i"}),
        ("h1", "Dense", {"units": 32}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    meta_img = _img_meta(32, 32, 3)
    sug_4d = analyze_suggestions(g_4d, meta_img)
    s_4d = next(s for s in sug_4d if s.id == "dense_on_4d_h1")
    g_4d_fixed = apply_fix(g_4d, s_4d.fix, meta_img)
    assert validate_graph(g_4d_fixed, meta_img).valid

    # 4. Flatten -> Dense > 10M params -> replace with GAP
    g_blow = _chain([
        ("d", "Dataset", {"dataset_id": "ds_i"}),
        ("c1", "Conv2D", {"filters": 64, "padding": "same"}),
        ("fl", "Flatten", {}),
        ("fc", "Dense", {"units": 256}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    sug_blow = analyze_suggestions(g_blow, _img_meta(32, 32, 3, n_train=500))
    s_blow = next(s for s in sug_blow if s.id == "flatten_blowup_fl")
    g_blow_fixed = apply_fix(g_blow, s_blow.fix, meta_img)
    assert any(n.type == "GlobalAveragePooling2D" for n in g_blow_fixed.nodes)
    assert not any(s.id == "flatten_blowup_fl" for s in analyze_suggestions(g_blow_fixed, meta_img))

    # 5. Conv -> BN order tip, Dropout between Convs, Embedding on tabular, spatial after Flatten
    g_misc = _chain([
        ("d", "Dataset", {"dataset_id": "ds_i"}),
        ("c1", "Conv2D", {"filters": 8, "activation": "relu"}),
        ("bn", "BatchNormalization", {}),
        ("dr", "Dropout", {"rate": 0.2}),
        ("c2", "Conv2D", {"filters": 8}),
        ("fl", "Flatten", {}),
        ("c3", "Conv2D", {"filters": 8}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    ids_misc = {s.id for s in analyze_suggestions(g_misc, meta_img)}
    assert "conv_act_bn_c1" in ids_misc
    assert "spatial_rank_c3" in ids_misc

    # 6. Overparameterized & small image dataset
    g_over = _chain([
        ("d", "Dataset", {"dataset_id": "ds_i"}),
        ("c1", "Conv2D", {"filters": 128, "padding": "same"}),
        ("fl", "Flatten", {}),
        ("fc", "Dense", {"units": 128}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    ids_over = {s.id for s in analyze_suggestions(g_over, _img_meta(32, 32, 3, n_train=50))}
    assert "overparameterized" in ids_over
    assert "small_image_dataset" in ids_over


def test_next_layers():
    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_i"}),
        ("c1", "Conv2D", {"filters": 16}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    cands = next_layers(g, _img_meta(), "c1")
    types = [c.type for c in cands]
    assert "BatchNormalization" in types
    assert "MaxPooling2D" in types


def test_llm_missing_key_and_mock_fix_filtering(monkeypatch):
    monkeypatch.setattr(llm_mod, "GEMINI_API_KEY", "")
    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_t"}),
        ("h1", "Dense", {"units": 16}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])
    val = validate_graph(g, _tab_meta())

    # 1. Missing key returns 400 on HTTP endpoint
    jm = JobManager()
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        res = client.post("/api/suggest/llm", json=g.model_dump())
        assert res.status_code == 400

    # 2. Mocked Gemini client: valid fix kept, bogus layer/node_id dropped
    class _FakeModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(
                text=json.dumps({
                    "advice_markdown": "Add dropout after h1.",
                    "fixes": [
                        {"op": "insert_after", "node_id": "h1", "layer_type": "Dropout", "params": {"rate": 0.2}},
                        {"op": "insert_after", "node_id": "nonexistent", "layer_type": "Dropout"},
                        {"op": "insert_after", "node_id": "h1", "layer_type": "MagicLayer"},
                    ],
                })
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    out = llm_mod.ask_gemini_suggestions(g, _tab_meta(), val, [], api_key_override="fake-key", client_override=fake_client)
    assert out["advice_markdown"] == "Add dropout after h1."
    assert len(out["fixes"]) == 1
    assert out["fixes"][0]["layer_type"] == "Dropout"


def test_suggest_handles_non_list_trainer_exports():
    meta = _tab_meta("multiclass", 3)
    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        for bad_exports in (123, True, "keras", {"format": "keras"}, None):
            g = _chain([
                ("d", "Dataset", {"dataset_id": ""}),
                ("h1", "Dense", {"units": 16}),
                ("out", "Output", {}),
                ("tr", "Trainer", {"exports": bad_exports}),
            ])
            # Direct rule engine must not raise TypeError
            items = analyze_suggestions(g, meta)
            assert isinstance(items, list)
            # HTTP endpoint must return 200 rather than 500
            res = client.post("/api/suggest", json=g.model_dump())
            assert res.status_code == 200
            assert isinstance(res.json(), list)


def test_patches_block_singleton_replace_and_insert_after():
    from app.suggest.patches import validate_fix_op
    from mfcore.schemas import FixOp

    g = _chain([
        ("d", "Dataset", {"dataset_id": "ds_t"}),
        ("h1", "Dense", {"units": 16}),
        ("out", "Output", {}),
        ("tr", "Trainer", {}),
    ])

    # replace_node: Dataset, Output, Trainer blocked as target
    for singleton_id in ("d", "out", "tr"):
        fix = FixOp(op="replace_node", node_id=singleton_id, layer_type="Dense")
        assert validate_fix_op(fix, g, framework="tensorflow") is False
        with pytest.raises(ValueError):
            apply_fix(g, fix)

    # replace_node: Dataset, Output, Trainer blocked as replacement
    for singleton_type in ("Dataset", "Output", "Trainer"):
        fix = FixOp(op="replace_node", node_id="h1", layer_type=singleton_type)
        assert validate_fix_op(fix, g, framework="tensorflow") is False
        with pytest.raises(ValueError):
            apply_fix(g, fix)

    # insert_after: Output and Trainer blocked as target
    for blocked_id in ("out", "tr"):
        fix = FixOp(op="insert_after", node_id=blocked_id, layer_type="Dense")
        assert validate_fix_op(fix, g, framework="tensorflow") is False
        with pytest.raises(ValueError):
            apply_fix(g, fix)

    # Valid mutations remain allowed
    ok_after_ds = FixOp(op="insert_after", node_id="d", layer_type="Dense")
    assert validate_fix_op(ok_after_ds, g, framework="tensorflow") is True
    g_after = apply_fix(g, ok_after_ds)
    assert len(g_after.nodes) == len(g.nodes) + 1

    ok_replace = FixOp(op="replace_node", node_id="h1", layer_type="Dropout")
    assert validate_fix_op(ok_replace, g, framework="tensorflow") is True
    g_rep = apply_fix(g, ok_replace)
    assert next(n for n in g_rep.nodes if n.id == "h1").type == "Dropout"

    # Also verify HTTP /api/suggest/apply returns 400 on blocked ops
    jm = JobManager(tf_python="/nonexistent", torch_python="/nonexistent")
    with TestClient(create_app(jm), base_url="http://127.0.0.1:8000", headers={"X-ModelFlow-CSRF": "1"}) as client:
        for payload_fix in (
            {"op": "replace_node", "node_id": "d", "layer_type": "Dense"},
            {"op": "replace_node", "node_id": "out", "layer_type": "Dense"},
            {"op": "replace_node", "node_id": "tr", "layer_type": "Dense"},
            {"op": "replace_node", "node_id": "h1", "layer_type": "Dataset"},
            {"op": "replace_node", "node_id": "h1", "layer_type": "Output"},
            {"op": "replace_node", "node_id": "h1", "layer_type": "Trainer"},
            {"op": "insert_after", "node_id": "out", "layer_type": "Dense"},
            {"op": "insert_after", "node_id": "tr", "layer_type": "Dense"},
        ):
            r = client.post("/api/suggest/apply", json={"graph": g.model_dump(), "fix": payload_fix})
            assert r.status_code == 400, f"Expected 400 for {payload_fix}, got {r.status_code}"
