"""引擎层自测：float16 累加语义、首次溢出状态保留、最小组合穷举、重放、正常收敛。

可直接运行：
    python3 -m pytest tests/ -v
或：
    python3 tests/test_engine.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engine import (  # noqa: E402
    MAX_BATCH_SIZE,
    accumulate_sequence,
    find_minimal_subsets,
    run_replay,
    run_training,
)
from app.samples import get_dataset  # noqa: E402

OV_KEY = "fp16_overflow_repro"
NM_KEY = "vibration_normal"


def _ov():
    return get_dataset(OV_KEY)


def _zero_state(ds):
    d = ds.n_features
    return [0.0] * d, [0.0] * d


# --------------------------------------------------------------------------- #
# 1. 夹具数值标定：单条梯度全部有限，且关键分量精确等于设计值
# --------------------------------------------------------------------------- #
def test_fixture_each_single_gradient_is_finite_and_calibrated():
    ds = _ov()
    w = np.zeros(ds.n_features, dtype=np.float64)
    impact_j = ds.feature_names.index("impact_energy_index")
    expected = [-16000.0, -16000.0, -16000.0, -16000.0,
                -24000.0, -8000.0, -8000.0, -8000.0]
    for i in range(8):
        g = (float(ds.X[i] @ w) - float(ds.y[i])) * ds.X[i]
        g16 = g.astype(np.float16)
        assert np.all(np.isfinite(g16)), f"样本 #{i+1} 的 fp16 梯度必须有限"
        assert float(g16[impact_j]) == expected[i], (i + 1, float(g16[impact_j]))
        assert abs(float(g16[impact_j])) <= np.finfo(np.float16).max


# --------------------------------------------------------------------------- #
# 2. 默认配置（bs=8）首次溢出位置与批前状态保留
# --------------------------------------------------------------------------- #
def test_default_run_first_overflow_and_state_preserved():
    rep = run_training(_ov(), batch_size=8, learning_rate=3e-5, momentum=0.9)
    assert rep["status"] == "overflow"
    assert rep["executed_batches"] == 1  # 首批即中止
    f = rep["failure"]
    assert f["batch_number"] == 1
    assert f["batch_sample_ids"] == list(range(1, 9))
    assert f["overflow_step"] == 5
    assert f["overflow_sample_id"] == 5
    comp = f["overflow_components"][0]
    assert comp["name"] == "impact_energy_index"
    assert comp["kind"] == "negative_inf"

    # 批前状态 = 零初始化；训练最终状态仍停在初始（无成功批次）
    sb = f["state_before"]
    assert sb["weights"] == [0.0] * 4
    assert sb["momentum"] == [0.0] * 4
    assert rep["final_state"]["last_successful_batch_number"] is None
    assert rep["final_state"]["weights"] == [0.0] * 4
    assert rep["final_state"]["momentum"] == [0.0] * 4

    # 失败批次记录中包含 5 步轨迹，最后一步标记溢出
    steps = f["steps"]
    assert len(steps) == 5
    assert steps[-1]["sample_id"] == 5
    assert steps[-1]["finite"] is False
    # impact 分量是第 0 列（X 列顺序：impact, rms, crest, bias）
    assert steps[3]["acc_fp16"][0] == -64000.0  # 第 4 步后 -64000 仍有限
    assert steps[4]["acc_fp16"][0] is None       # 第 5 步后 -Inf -> null


# --------------------------------------------------------------------------- #
# 3. 最小组合穷举结果（确定性答案）
# --------------------------------------------------------------------------- #
def test_minimal_subset_answer_is_1_2_3_5():
    rep = run_training(_ov(), batch_size=8, learning_rate=3e-5, momentum=0.9)
    mn = rep["failure"]["minimal"]
    assert mn["minimal_size"] == 4
    assert mn["primary"]["sample_ids"] == [1, 2, 3, 5]
    assert mn["primary"]["batch_positions"] == [0, 1, 2, 4]
    assert mn["primary_replay_overflow_step"] == 4
    assert [s["sample_ids"] for s in mn["all_minimal_subsets"]] == [
        [1, 2, 3, 5],
        [1, 2, 4, 5],
        [1, 3, 4, 5],
        [2, 3, 4, 5],
    ]
    assert mn["all_minimal_count"] == 4
    assert mn["search_space"]["all_nonempty_subsets"] == 255
    assert mn["search_space"]["combinations_evaluated"] == 162  # C8,1..C8,4


def test_no_subset_smaller_than_4_overflow():
    ds = _ov()
    rep = run_training(ds, batch_size=8, learning_rate=3e-5, momentum=0.9)
    f = rep["failure"]
    # 直接对失败批次的 fp16 梯度做独立枚举复核
    w = np.zeros(ds.n_features)
    indices = f["batch_sample_indices"]
    raw = [(float(ds.X[i] @ w) - float(ds.y[i])) * ds.X[i] for i in indices]
    G16 = np.stack([g.astype(np.float16) for g in raw])
    mn = find_minimal_subsets(indices, G16, ds.feature_names)
    assert mn["minimal_size"] == 4
    # 所有 k<=3 的组合都不应溢出
    from itertools import combinations
    for k in range(1, 4):
        for combo in combinations(range(8), k):
            seq = accumulate_sequence(G16[list(combo)], [indices[p] for p in combo],
                                     ds.feature_names)
            assert seq["reproduced"] is False, f"k={k} combo={combo} 意外溢出"


# --------------------------------------------------------------------------- #
# 4. 重放：最小组合复现、前缀对照不溢出、整批复现、乱序请求按原顺序
# --------------------------------------------------------------------------- #
def test_replay_minimal_reproduces_and_controls():
    ds = _ov()
    w0, m0 = _zero_state(ds)

    r_min = run_replay(ds, [1, 2, 3, 5], w0, m0)
    assert r_min["reproduced_overflow"] is True
    assert r_min["first_overflow"]["step"] == 4
    assert r_min["first_overflow"]["sample_id"] == 5
    assert r_min["order_sample_ids"] == [1, 2, 3, 5]

    r_prefix = run_replay(ds, [1, 2, 3, 4], w0, m0)
    assert r_prefix["reproduced_overflow"] is False
    assert r_prefix["final_acc"][0] == -64000.0

    r_full = run_replay(ds, [1, 2, 3, 4, 5, 6, 7, 8], w0, m0)
    assert r_full["reproduced_overflow"] is True
    assert r_full["first_overflow"]["step"] == 5
    assert r_full["first_overflow"]["sample_id"] == 5

    # 请求顺序打乱时，服务端按编号升序恢复相对顺序
    r_shuffled = run_replay(ds, [5, 1, 3, 2], w0, m0)
    assert r_shuffled["order_sample_ids"] == [1, 2, 3, 5]
    assert r_shuffled["reproduced_overflow"] is True


def test_replay_validates_inputs():
    ds = _ov()
    w0 = [0.0] * ds.n_features
    try:
        run_replay(ds, [1, 1], w0)
        raise AssertionError("重复编号应报错")
    except ValueError:
        pass
    try:
        run_replay(ds, [99], w0)
        raise AssertionError("越界编号应报错")
    except ValueError:
        pass
    try:
        run_replay(ds, [1, 2], [0.0, 0.0])  # 权重长度不对
        raise AssertionError("权重长度错误应报错")
    except ValueError:
        pass


# --------------------------------------------------------------------------- #
# 5. 常规样本：默认超参下完成且全量损失单调下降、无溢出
# --------------------------------------------------------------------------- #
def test_normal_dataset_completes_with_monotone_loss():
    rep = run_training(get_dataset(NM_KEY), batch_size=8,
                       learning_rate=3e-5, momentum=0.9)
    assert rep["status"] == "completed"
    assert rep["failure"] is None
    assert rep["executed_batches"] == 6
    full = [c["loss_full_after"] for c in rep["loss_curve"]]
    assert len(full) == 6
    for a, b in zip(full, full[1:]):
        assert b < a, f"全量 SSE 应逐批下降: {full}"
    assert full[-1] < rep["initial_loss_full"] * 0.3
    # 所有批次累加器有限
    for b in rep["batches"]:
        assert b["status"] == "success"
        assert all(v is not None for v in b["accumulator_final"])


# --------------------------------------------------------------------------- #
# 6. 参数校验与 JSON 安全（FastAPI 严格 JSON 不允许 NaN/Infinity）
# --------------------------------------------------------------------------- #
def test_batch_size_bounds_engine():
    ds = _ov()
    for bad in (0, -1, 9, 100):
        try:
            run_training(ds, batch_size=bad, learning_rate=1e-4, momentum=0.9)
            raise AssertionError(f"batch_size={bad} 应被拒绝")
        except ValueError:
            pass


def test_report_is_strict_json_serializable():
    rep = run_training(_ov(), batch_size=8, learning_rate=3e-5, momentum=0.9)
    text = json.dumps(rep, allow_nan=False)  # 非有限值必须已映射为 null
    assert "Infinity" not in text and "NaN" not in text
    parsed = json.loads(text)
    assert parsed["failure"]["minimal"]["primary"]["sample_ids"] == [1, 2, 3, 5]


if __name__ == "__main__":
    import traceback

    fns = [
        (k, v)
        for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
    ]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} engine tests passed")
    sys.exit(1 if failed else 0)
