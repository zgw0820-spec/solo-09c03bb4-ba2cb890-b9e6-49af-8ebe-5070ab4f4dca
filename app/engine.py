"""核心训练与溢出复现引擎（纯 NumPy / CPU）。

语义约定（与网页展示一致）：

* 模型为线性回归 ``y_hat = w · x``（特征中含常数 bias 列），损失取批次内
  平方误差之和，因此单样本梯度为 ``g_i = (w·x_i - y_i) · x_i``。
* 每个批次开始时累加器清零；严格按样本在数据集中的原顺序逐条把梯度
  转换为 float16 并累加到 **float16 累加器**（``np.add(..., out=acc)``，
  全程 float16 运算，溢出产生 ±Inf）。
* 一旦累加器任意分量非有限（溢出），立即中止该批次：不执行动量更新，
  ``w`` / ``m`` 保持为上一次成功批次后的状态（即失败批次的批前状态）。
* 最小组合搜索：对失败批次的样本位置枚举全部子集（批大小 ≤ 8，最多 255
  个非空子集），按相对原顺序模拟 float16 累加，取能复现溢出的最小基数，
  并返回该基数下的全部组合与字典序最小者。
* 重放是只读模拟：使用调用方提供的“批前权重”，按所选样本的全局原顺序
  重新累加，绝不修改训练状态。
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from .samples import SampleSet

MAX_BATCH_SIZE = 8
FP16_INFO = np.finfo(np.float16)
FP16_MAX = float(FP16_INFO.max)  # 65504.0


# --------------------------------------------------------------------------- #
# 序列化与数值工具
# --------------------------------------------------------------------------- #

def fp_vec_to_json(arr: np.ndarray) -> list[float | None]:
    """把浮点向量转为 JSON 安全列表；非有限值用 None 表示（前端渲染 ∞）。"""
    out: list[float | None] = []
    for v in np.asarray(arr).ravel():
        if bool(np.isfinite(v)):
            out.append(float(np.float64(v)))
        else:
            out.append(None)
    return out


def _nonfinite_components(acc: np.ndarray, feature_names: list[str]) -> list[dict[str, Any]]:
    comps: list[dict[str, Any]] = []
    for j, v in enumerate(acc):
        if bool(np.isfinite(v)):
            continue
        fv = float(np.float64(v))
        if np.isposinf(fv):
            kind = "positive_inf"
            symbol = "+∞"
        elif np.isneginf(fv):
            kind = "negative_inf"
            symbol = "-∞"
        else:
            kind = "nan"
            symbol = "NaN"
        comps.append(
            {"index": int(j), "name": feature_names[j], "kind": kind, "symbol": symbol}
        )
    return comps


def _gradient_at(w: np.ndarray, x: np.ndarray, y: float) -> np.ndarray:
    """平方误差（无 1/2 系数）对权重的单样本梯度，float64 计算。"""
    pred = float(x @ w)
    return (pred - y) * x


def _cast_fp16(g: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.asarray(g, dtype=np.float16)


def _sse(w: np.ndarray, X: np.ndarray, y: np.ndarray, indices: list[int]) -> float:
    if not indices:
        return 0.0
    preds = X[indices] @ w
    return float(np.sum((preds - y[indices]) ** 2))


# --------------------------------------------------------------------------- #
# float16 顺序累加模拟
# --------------------------------------------------------------------------- #

def _record_step(
    position: int,
    sample_index: int,
    raw_g: np.ndarray | None,
    g16: np.ndarray,
    acc: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    bad = _nonfinite_components(acc, feature_names)
    return {
        "position": int(position),          # 在本次序列中的 0 基位置
        "step": int(position + 1),          # 1 基步号
        "sample_index": int(sample_index),  # 数据集全局 0 基编号
        "sample_id": int(sample_index + 1),  # 页面展示的 1 基样本编号
        "grad_raw": [float(v) for v in raw_g] if raw_g is not None else None,
        "grad_fp16": fp_vec_to_json(g16),
        "acc_fp16": fp_vec_to_json(acc),
        "finite": not bad,
        "overflow_components": bad,
    }


def accumulate_sequence(
    G16: np.ndarray,
    indices: list[int],
    feature_names: list[str],
    raw_grads: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """按给定顺序对一组样本执行 float16 逐条累加。

    遇到首个非有限累加分量即停止（与训练器检测到溢出即中止一致）。
    返回逐步轨迹、最终累加器与首次溢出信息。
    """
    d = G16.shape[1]
    acc = np.zeros(d, dtype=np.float16)
    steps: list[dict[str, Any]] = []
    first_overflow: dict[str, Any] | None = None

    with np.errstate(over="ignore"):
        for pos, sidx in enumerate(indices):
            g16 = G16[pos]
            np.add(acc, g16, out=acc)  # float16 输入 + float16 输出 -> float16 运算
            raw = raw_grads[pos] if raw_grads is not None else None
            rec = _record_step(pos, int(sidx), raw, g16, acc, feature_names)
            steps.append(rec)
            if first_overflow is None and rec["overflow_components"]:
                first_overflow = {
                    "step": rec["step"],
                    "position": rec["position"],
                    "sample_index": rec["sample_index"],
                    "sample_id": rec["sample_id"],
                    "components": rec["overflow_components"],
                    "accumulator": rec["acc_fp16"],
                }
                break

    return {
        "steps": steps,
        "final_acc": fp_vec_to_json(acc),
        "first_overflow": first_overflow,
        "reproduced": first_overflow is not None,
    }


def _prepare_batch_grads(
    ds: SampleSet, w: np.ndarray, indices: list[int]
) -> tuple[list[np.ndarray], np.ndarray]:
    raw_grads = [_gradient_at(w, ds.X[i], ds.y[i]) for i in indices]
    G16 = np.stack([_cast_fp16(g) for g in raw_grads], axis=0)
    return raw_grads, G16


# --------------------------------------------------------------------------- #
# 最小复现子集穷举
# --------------------------------------------------------------------------- #

def find_minimal_subsets(
    batch_indices: list[int],
    G16: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """枚举失败批次的全部子集，找能从零累加器复现溢出的最小基数组合。

    子集内样本按其在批次（= 数据集原顺序）中的相对顺序累加。
    """
    n = len(batch_indices)
    total_nonempty = 2**n - 1
    evaluated = 0

    for k in range(1, n + 1):
        hits: list[list[int]] = []  # 每个命中组合：批次位置元组
        for combo in combinations(range(n), k):
            evaluated += 1
            sub_G = G16[list(combo)]
            sub_idx = [batch_indices[p] for p in combo]
            result = accumulate_sequence(sub_G, sub_idx, feature_names)
            if result["reproduced"]:
                hits.append(list(combo))
        if hits:
            subset_records = []
            for combo in hits:
                global_idx = [batch_indices[p] for p in combo]
                subset_records.append(
                    {
                        "batch_positions": list(combo),
                        "sample_indices": global_idx,
                        "sample_ids": [i + 1 for i in global_idx],
                    }
                )
            primary = subset_records[0]  # combinations 按字典序产出，首个即字典序最小
            # 用主组合实际跑一遍，记录在该组合内第几步溢出
            primary_G = G16[primary["batch_positions"]]
            primary_seq = accumulate_sequence(
                primary_G, primary["sample_indices"], feature_names
            )
            return {
                "minimal_size": k,
                "primary": primary,
                "primary_replay_overflow_step": (
                    primary_seq["first_overflow"]["step"]
                    if primary_seq["first_overflow"]
                    else None
                ),
                "all_minimal_subsets": subset_records,
                "all_minimal_count": len(subset_records),
                "search_space": {
                    "batch_size": n,
                    "all_nonempty_subsets": total_nonempty,
                    "combinations_evaluated": evaluated,
                    "ordering": "子集内严格保持样本在数据集中的原相对顺序",
                },
            }

    # 理论上不可达：完整批次本身必然已经溢出。
    return {
        "minimal_size": None,
        "primary": None,
        "all_minimal_subsets": [],
        "all_minimal_count": 0,
        "search_space": {
            "batch_size": n,
            "all_nonempty_subsets": total_nonempty,
            "combinations_evaluated": evaluated,
        },
        "error": "失败批次本身未能复现溢出，搜索异常",
    }


# --------------------------------------------------------------------------- #
# 训练主流程
# --------------------------------------------------------------------------- #

def run_training(
    ds: SampleSet,
    batch_size: int,
    learning_rate: float,
    momentum: float,
    initial_weights: list[float] | None = None,
) -> dict[str, Any]:
    if not (1 <= batch_size <= MAX_BATCH_SIZE):
        raise ValueError(f"batch_size 必须在 1..{MAX_BATCH_SIZE} 之间")
    if not (0.0 < learning_rate <= 10.0):
        raise ValueError("learning_rate 必须在 (0, 10] 之间")
    if not (0.0 <= momentum < 1.0):
        raise ValueError("momentum 必须在 [0, 1) 之间")

    X = ds.X.astype(np.float64, copy=False)
    y = ds.y.astype(np.float64, copy=False)
    n, d = X.shape

    if initial_weights is not None:
        w = np.asarray(initial_weights, dtype=np.float64)
        if w.shape != (d,):
            raise ValueError(f"initial_weights 长度应为 {d}")
        if not np.all(np.isfinite(w)):
            raise ValueError("initial_weights 必须全部有限")
    else:
        w = np.zeros(d, dtype=np.float64)
    w_init = w.copy()
    m = np.zeros(d, dtype=np.float64)

    planned_batches = (n + batch_size - 1) // batch_size
    batches: list[dict[str, Any]] = []
    loss_curve: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    last_success_batch = -1

    for b in range(planned_batches):
        start = b * batch_size
        indices = list(range(start, min(start + batch_size, n)))

        w_before = w.copy()
        m_before = m.copy()
        loss_before = _sse(w_before, X, y, indices)

        raw_grads, G16 = _prepare_batch_grads(ds, w_before, indices)
        seq = accumulate_sequence(G16, indices, ds.feature_names, raw_grads)

        batch_report: dict[str, Any] = {
            "batch_index": b,
            "batch_number": b + 1,
            "sample_indices": indices,
            "sample_ids": [i + 1 for i in indices],
            "size": len(indices),
            "loss_before": loss_before,
            "weights_before": fp_vec_to_json(w_before),
            "momentum_before": fp_vec_to_json(m_before),
            "steps": seq["steps"],
            "accumulator_final": seq["final_acc"],
            "update_applied": False,
            "loss_after": None,
            "weights_after": None,
            "momentum_after": None,
            "weights_norm_before": float(np.linalg.norm(w_before)),
            "weights_norm_after": None,
        }

        if seq["first_overflow"] is not None:
            fo = seq["first_overflow"]
            batch_report["status"] = "overflow"
            batch_report["overflow"] = fo
            minimal = find_minimal_subsets(indices, G16, ds.feature_names)
            failure = {
                "batch_index": b,
                "batch_number": b + 1,
                "batch_sample_indices": indices,
                "batch_sample_ids": [i + 1 for i in indices],
                "overflow_step": fo["step"],
                "overflow_position": fo["position"],
                "overflow_sample_index": fo["sample_index"],
                "overflow_sample_id": fo["sample_id"],
                "overflow_components": fo["components"],
                "accumulator_at_overflow": fo["accumulator"],
                # 批前状态被完整保留；训练状态停在这里，不应用本批更新。
                "state_before": {
                    "weights": fp_vec_to_json(w_before),
                    "momentum": fp_vec_to_json(m_before),
                    "weights_norm": float(np.linalg.norm(w_before)),
                    "momentum_norm": float(np.linalg.norm(m_before)),
                },
                "minimal": minimal,
                "steps": seq["steps"],
            }
            batches.append(batch_report)
            break

        # 本批累加全程有限：把 float16 累加器提升回 float64 参与动量更新。
        grad = seq["final_acc"]
        grad_f64 = np.asarray(grad, dtype=np.float64)
        m = momentum * m_before + grad_f64
        w = w_before - learning_rate * m

        loss_after = _sse(w, X, y, indices)
        loss_full_after = _sse(w, X, y, list(range(n)))
        last_success_batch = b

        batch_report.update(
            {
                "status": "success",
                "update_applied": True,
                "loss_after": loss_after,
                "loss_full_after": loss_full_after,
                "weights_after": fp_vec_to_json(w),
                "momentum_after": fp_vec_to_json(m),
                "weights_norm_after": float(np.linalg.norm(w)),
            }
        )
        batches.append(batch_report)
        loss_curve.append(
            {
                "batch_index": b,
                "batch_number": b + 1,
                "loss_before": loss_before,
                "loss_after": loss_after,
                "loss_full_after": loss_full_after,
            }
        )

    status = "overflow" if failure is not None else "completed"
    initial_loss_full = _sse(w_init, X, y, list(range(n)))
    hints: list[str] = []
    if ds.overflow_fixture and batch_size < 5:
        hints.append(
            "该溢出夹具按批大小 5–8 标定：批大小 ≤4 时首批四条大梯度样本累加至 "
            "-64000 仍有限，首批会成功更新；随后权重变化可能使后续批次出现其他形式的"
            "溢出。要复现“每条梯度有限、批内累加溢出”的标准场景，请把批大小设为 5–8"
            "（默认 8 对应首次溢出恰在第 5 条样本）。"
        )
    if failure is not None:
        hints.append(
            "训练已在首次溢出批次中止，失败批次的权重/动量更新未应用；"
            "请使用 failure.state_before 中的批前状态在网页重放核实最小组合。"
        )
    else:
        hints.append("本次训练所有批次的 float16 累加均有限，未发生溢出。")

    return {
        "app": "vibration-fp16-overflow-lab",
        "hints": hints,
        "dataset": {
            "key": ds.key,
            "name": ds.name,
            "description": ds.description,
            "feature_names": ds.feature_names,
            "target_name": ds.target_name,
            "n_samples": ds.n_samples,
            "n_features": ds.n_features,
            "overflow_fixture": ds.overflow_fixture,
            "notes": ds.notes,
        },
        "config": {
            "batch_size": batch_size,
            "max_batch_size": MAX_BATCH_SIZE,
            "learning_rate": learning_rate,
            "momentum": momentum,
            "accum_dtype": "float16",
            "parameter_dtype": "float64",
            "engine": "numpy-cpu",
            "gradient_definition": "g_i=(w.x_i-y_i)*x_i; 批内逐条转为 float16 后顺序累加到 float16 缓冲",
            "momentum_rule": "m = momentum*m + fp16_accumulator_as_fp64; w = w - lr*m",
            "fp16_max_finite": FP16_MAX,
        },
        "status": status,
        "planned_batches": planned_batches,
        "executed_batches": len(batches),
        "initial_loss_full": initial_loss_full,
        "batches": batches,
        "loss_curve": loss_curve,
        "failure": failure,
        "final_state": {
            "weights": fp_vec_to_json(w),
            "momentum": fp_vec_to_json(m),
            "weights_norm": float(np.linalg.norm(w)),
            "momentum_norm": float(np.linalg.norm(m)),
            "last_successful_batch_index": last_success_batch,
            "last_successful_batch_number": (
                last_success_batch + 1 if last_success_batch >= 0 else None
            ),
            "note": (
                "训练状态停在最后一次成功更新之后；溢出批次的更新未应用。"
                if failure is not None
                else "全部批次均成功完成。"
            ),
        },
        "engine_versions": {
            "numpy": np.__version__,
            "fp16_max": FP16_MAX,
        },
    }


# --------------------------------------------------------------------------- #
# 只读重放
# --------------------------------------------------------------------------- #

def run_replay(
    ds: SampleSet,
    sample_ids: list[int],
    weights_before: list[float],
    momentum_before: list[float] | None = None,
) -> dict[str, Any]:
    n = ds.n_samples
    if not sample_ids:
        raise ValueError("至少选择 1 条样本")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("重放样本编号不能重复")
    bad_ids = [sid for sid in sample_ids if not (1 <= int(sid) <= n)]
    if bad_ids:
        raise ValueError(f"样本编号超出范围 1..{n}: {bad_ids}")

    w = np.asarray(weights_before, dtype=np.float64)
    if w.shape != (ds.n_features,):
        raise ValueError(f"weights_before 长度应为 {ds.n_features}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights_before 必须全部有限（请使用训练报告中保留的批前权重）")

    if momentum_before is not None:
        m = np.asarray(momentum_before, dtype=np.float64)
        if m.shape != (ds.n_features,):
            raise ValueError(f"momentum_before 长度应为 {ds.n_features}")
        if not np.all(np.isfinite(m)):
            raise ValueError("momentum_before 必须全部有限")

    # 关键：按样本编号升序 = 沿用样本在数据集中的原相对顺序。
    ordered_ids = sorted(int(sid) for sid in sample_ids)
    indices = [sid - 1 for sid in ordered_ids]

    raw_grads, G16 = _prepare_batch_grads(ds, w, indices)
    seq = accumulate_sequence(G16, indices, ds.feature_names, raw_grads)

    fo = seq["first_overflow"]
    if seq["reproduced"]:
        verdict = (
            f"已在批前状态复现 float16 累加溢出：重放 {len(ordered_ids)} 条样本，"
            f"第 {fo['step']} 步（样本 #{fo['sample_id']}，"
            f"分量 {', '.join(c['name'] + ' ' + c['symbol'] for c in fo['components'])}）"
            f"累加器变为非有限。"
        )
    else:
        verdict = (
            f"未复现溢出：按原顺序重放 {len(ordered_ids)} 条样本后，"
            f"float16 累加器始终有限（最终 {seq['final_acc']}）。"
        )

    return {
        "dataset_key": ds.key,
        "dataset_name": ds.name,
        "requested_sample_ids": [int(sid) for sid in sample_ids],
        "order_sample_ids": ordered_ids,
        "order_sample_indices": indices,
        "state": {
            "weights_before": fp_vec_to_json(w),
            "momentum_before": (
                fp_vec_to_json(m) if momentum_before is not None else None
            ),
            "source": "训练报告 failure.state_before（批前保留状态）",
        },
        "reproduced_overflow": seq["reproduced"],
        "first_overflow": fo,
        "steps": seq["steps"],
        "final_acc": seq["final_acc"],
        "verdict": verdict,
        "note": "重放为只读模拟，不改变服务器/页面中的训练状态；训练仍停在最后一次成功更新。",
    }


def dataset_overview(ds: SampleSet) -> dict[str, Any]:
    return {
        "key": ds.key,
        "name": ds.name,
        "tagline": ds.tagline,
        "description": ds.description,
        "feature_names": ds.feature_names,
        "target_name": ds.target_name,
        "n_samples": ds.n_samples,
        "n_features": ds.n_features,
        "suggested_batch_size": ds.suggested_batch_size,
        "overflow_fixture": ds.overflow_fixture,
        "notes": ds.notes,
        "rows": [
            {
                "sample_id": i + 1,
                "sample_index": i,
                "x": [float(v) for v in ds.X[i]],
                "y": float(ds.y[i]),
            }
            for i in range(ds.n_samples)
        ],
    }
