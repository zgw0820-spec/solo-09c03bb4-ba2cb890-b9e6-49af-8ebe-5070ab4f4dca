"""FastAPI 路由层自测：健康检查、样本列表、训练、重放、参数校验、静态页面。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["max_batch_size"] == 8
    assert data["accum_dtype"] == "float16"
    assert "fp16_overflow_repro" in data["datasets"]
    assert "vibration_normal" in data["datasets"]


def test_datasets_list_and_detail(client):
    r = client.get("/api/datasets")
    assert r.status_code == 200
    keys = [d["key"] for d in r.json()["datasets"]]
    assert keys == ["vibration_normal", "fp16_overflow_repro"]
    ds = client.get("/api/datasets/fp16_overflow_repro").json()
    assert ds["n_samples"] == 16
    assert ds["overflow_fixture"] is True
    assert len(ds["rows"]) == 16
    assert client.get("/api/datasets/nope").status_code == 404


def test_index_and_static_assets(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "float16" in r.text and "溢出复现台" in r.text
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "runReplay" in js.text
    css = client.get("/static/styles.css")
    assert css.status_code == 200 and "status-overflow" in css.text
    assert client.get("/docs").status_code == 200


def test_train_overflow_end_to_end(client):
    r = client.post("/api/train", json={
        "dataset_key": "fp16_overflow_repro",
        "batch_size": 8,
        "learning_rate": 0.00003,
        "momentum": 0.9,
    })
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["status"] == "overflow"
    f = rep["failure"]
    assert f["overflow_step"] == 5
    assert f["overflow_sample_id"] == 5
    assert f["minimal"]["primary"]["sample_ids"] == [1, 2, 3, 5]
    # 批前状态与最终状态
    assert f["state_before"]["weights"] == [0.0] * 4
    assert rep["final_state"]["last_successful_batch_number"] is None
    # 响应体必须是严格合法 JSON（Starlette allow_nan=False，非有限值已转 null）
    assert r.headers["content-type"].startswith("application/json")


def test_train_batch_size_over_max_rejected(client):
    r = client.post("/api/train", json={"dataset_key": "fp16_overflow_repro", "batch_size": 9})
    assert r.status_code == 422
    r2 = client.post("/api/train", json={"dataset_key": "fp16_overflow_repro", "batch_size": 0})
    assert r2.status_code == 422


def test_train_unknown_dataset_404(client):
    r = client.post("/api/train", json={"dataset_key": "missing", "batch_size": 8})
    assert r.status_code == 404


def test_train_normal_completed(client):
    r = client.post("/api/train", json={
        "dataset_key": "vibration_normal", "batch_size": 8,
        "learning_rate": 0.00003, "momentum": 0.9,
    })
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["status"] == "completed"
    assert rep["failure"] is None
    full = [c["loss_full_after"] for c in rep["loss_curve"]]
    assert full[-1] < rep["initial_loss_full"] * 0.3


def test_replay_endpoint_minimal_and_control(client):
    train = client.post("/api/train", json={
        "dataset_key": "fp16_overflow_repro", "batch_size": 8,
    }).json()
    sb = train["failure"]["state_before"]
    r = client.post("/api/replay", json={
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 2, 3, 5],
        "weights_before": sb["weights"],
        "momentum_before": sb["momentum"],
    })
    assert r.status_code == 200, r.text
    rr = r.json()
    assert rr["reproduced_overflow"] is True
    assert rr["first_overflow"]["step"] == 4

    rc = client.post("/api/replay", json={
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 2, 3, 4],
        "weights_before": sb["weights"],
    }).json()
    assert rc["reproduced_overflow"] is False

    # 非法重放请求
    bad = client.post("/api/replay", json={
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 1],
        "weights_before": sb["weights"],
    })
    assert bad.status_code == 400


def test_training_state_not_advanced_by_replay(client):
    """重放是只读的：连续两次训练请求结果应完全一致（无服务端会话状态）。"""
    payload = {"dataset_key": "fp16_overflow_repro", "batch_size": 8}
    a = client.post("/api/train", json=payload).json()
    sb = a["failure"]["state_before"]
    client.post("/api/replay", json={
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 2, 3, 5],
        "weights_before": sb["weights"],
    })
    b = client.post("/api/train", json=payload).json()
    assert b["failure"]["minimal"]["primary"]["sample_ids"] == \
        a["failure"]["minimal"]["primary"]["sample_ids"]
    assert b["failure"]["state_before"]["weights"] == a["failure"]["state_before"]["weights"]
