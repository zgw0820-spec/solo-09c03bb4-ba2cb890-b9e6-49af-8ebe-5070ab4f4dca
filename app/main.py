"""FastAPI 网页服务：设备振动模型 float16 梯度溢出复现台。

启动（本地）：
    python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
或使用 Docker Compose：
    docker compose up --build
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import MAX_BATCH_SIZE, dataset_overview, run_replay, run_training
from .samples import get_dataset, list_datasets

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="设备振动模型 · float16 梯度溢出复现台",
    version="1.1.0",
    description=(
        "选择内置设备振动样本、设置每批样本数（1..8），用 NumPy/CPU 运行带动量的"
        "线性回归；梯度按样本原顺序以 float16 累加。首次溢出时保留批前权重与动量，"
        "按“同一故障签名”（首个非有限步骤的分量、非有限值类型、发生阶段完全一致）"
        "穷举最少复现样本编号，网页重放区分 同一故障/别的故障/全程有限。"
    ),
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TrainRequest(BaseModel):
    dataset_key: str = Field(..., description="内置样本集 key")
    batch_size: int = Field(8, ge=1, le=MAX_BATCH_SIZE, description="每批样本数，最多 8")
    learning_rate: float = Field(3e-5, gt=0.0, le=10.0)
    momentum: float = Field(0.9, ge=0.0, lt=1.0)
    initial_weights: list[float] | None = Field(
        None, description="可选初始权重（长度=特征数）；默认零初始化"
    )


class SignatureComponent(BaseModel):
    """失败批次首次故障签名的一个分量（多余字段如 name/symbol 会被忽略）。"""

    index: int = Field(..., ge=0, description="特征分量下标（0 基）")
    kind: str = Field(
        ..., pattern="^(positive_inf|negative_inf|nan)$", description="非有限值类型"
    )
    stage: str = Field(
        ..., pattern="^(cast|accumulate)$", description="发生阶段：转换 / 累加"
    )


class ReplayRequest(BaseModel):
    dataset_key: str
    sample_ids: list[int] = Field(
        ..., min_length=1, description="要重放的样本编号（1 基），服务端按升序恢复原相对顺序"
    )
    weights_before: list[float] = Field(..., description="失败批次的批前权重")
    momentum_before: list[float] | None = Field(None, description="失败批次的批前动量")
    expected_signature: list[SignatureComponent] | None = Field(
        None,
        description=(
            "可选：训练报告 failure.signature.components。"
            "提供后重放结果判定为 同一故障/别的故障/全程有限"
        ),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "vibration-fp16-overflow-lab",
        "numpy": np.__version__,
        "max_batch_size": MAX_BATCH_SIZE,
        "accum_dtype": "float16",
        "fp16_max_finite": float(np.finfo(np.float16).max),
        "datasets": [ds.key for ds in list_datasets()],
    }


@app.get("/api/datasets")
def api_datasets() -> dict[str, Any]:
    return {"datasets": [dataset_overview(ds) for ds in list_datasets()]}


@app.get("/api/datasets/{dataset_key}")
def api_dataset(dataset_key: str) -> dict[str, Any]:
    ds = get_dataset(dataset_key)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"未知内置样本集: {dataset_key}")
    return dataset_overview(ds)


@app.post("/api/train")
def api_train(req: TrainRequest) -> dict[str, Any]:
    ds = get_dataset(req.dataset_key)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"未知内置样本集: {req.dataset_key}")
    try:
        return run_training(
            ds,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            momentum=req.momentum,
            initial_weights=req.initial_weights,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/replay")
def api_replay(req: ReplayRequest) -> dict[str, Any]:
    ds = get_dataset(req.dataset_key)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"未知内置样本集: {req.dataset_key}")
    try:
        return run_replay(
            ds,
            sample_ids=req.sample_ids,
            weights_before=req.weights_before,
            momentum_before=req.momentum_before,
            expected_signature=(
                [c.model_dump() for c in req.expected_signature]
                if req.expected_signature is not None
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
