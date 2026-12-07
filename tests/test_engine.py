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
    # 夹具中不存在“别的故障”子集
    assert mn["search_space"]["overflow_subsets_rejected"] == 0


def test_failure_signature_records_stage_and_kind():
    """夹具首批故障签名：impact 分量、negative_inf、累加阶段。"""
    rep = run_training(_ov(), batch_size=8, learning_rate=3e-5, momentum=0.9)
    f = rep["failure"]
    comps = f["overflow_components"]
    assert len(comps) == 1
    c = comps[0]
    assert c["name"] == "impact_energy_index"
    assert c["kind"] == "negative_inf"
    assert c["stage"] == "accumulate"
    assert c["stage_label"] == "累加阶段"
    assert f["signature"]["key"] == [[0, "negative_inf", "accumulate"]]
    assert f["signature"]["components"][0]["stage"] == "accumulate"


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
# --------------------------------------------------------------------------- #def test_replay_minimal_reproduces_and_controls():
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
# 4b. 常规工况 lr=0.2：第 2 批累加阶段溢出，单条样本 cast 溢出不得入选
# --------------------------------------------------------------------------- #
def _normal_lr02_report():
    return run_training(get_dataset(NM_KEY), batch_size=8,
                        learning_rate=0.2, momentum=0.9)


def test_normal_lr02_batch2_accumulate_overflow_signature():
    """常规集 bs=8 lr=0.2：第 2 批首次溢出发生在累加阶段（两个分量 +Inf）。"""
    rep = _normal_lr02_report()
    assert rep["status"] == "overflow"
    f = rep["failure"]
    assert f["batch_number"] == 2
    assert f["batch_sample_ids"] == list(range(9, 17))
    # 批前状态是第 1 批成功更新后的权重/动量（非零且被完整保留）
    assert any(v != 0.0 for v in f["state_before"]["weights"])
    assert rep["final_state"]["last_successful_batch_number"] == 1
    assert rep["final_state"]["weights"] == f["state_before"]["weights"]
    # 故障签名：两个分量、positive_inf、均发生在累加阶段
    got = {c["name"]: (c["kind"], c["stage"]) for c in f["overflow_components"]}
    assert got == {
        "rms_velocity_mms": ("positive_inf", "accumulate"),
        "peak_accel_ms2": ("positive_inf", "accumulate"),
    }
    assert f["signature"]["key"] == [
        [0, "positive_inf", "accumulate"],
        [1, "positive_inf", "accumulate"],
    ]


def test_normal_lr02_minimal_search_excludes_cast_stage_singleton():
    """最小组合必须复现同一故障：单条 #15 在转换阶段即溢出（别的故障），不得入选。"""
    rep = _normal_lr02_report()
    f = rep["failure"]
    mn = f["minimal"]
    # 修复前此处会错误地给出 K=1 [15]；修复后最小基数为 4
    assert mn["minimal_size"] == 4
    assert [s["sample_ids"] for s in mn["all_minimal_subsets"]] == [
        [9, 12, 13, 14],
        [10, 13, 14, 16],
        [11, 13, 14, 16],
        [12, 13, 14, 16],
    ]
    assert mn["all_minimal_count"] == 4
    assert all(15 not in s["sample_ids"] for s in mn["all_minimal_subsets"])
    # 已评估组合中存在被排除的“别的故障”溢出子集（含单条 #15）
    assert mn["search_space"]["overflow_subsets_rejected"] > 0
    # 每个命中组合都记录了组合内首次溢出步
    assert all(s["overflow_step"] == 4 for s in mn["all_minimal_subsets"])
    # 提示中应说明过滤情况
    assert any("同一故障" in h and "78" in h for h in rep["hints"])


def test_normal_lr02_replay_three_way_classification():
    """重放须区分：同一故障 / 别的故障 / 全程有限。"""
    ds = get_dataset(NM_KEY)
    rep = _normal_lr02_report()
    f = rep["failure"]
    sb = f["state_before"]
    sig = f["signature"]["components"]

    # 1) 最小组合 -> 同一故障
    r_same = run_replay(ds, [9, 12, 13, 14], sb["weights"], sb["momentum"],
                        expected_signature=sig)
    assert r_same["match"] == "same_failure"
    assert r_same["match_label"] == "同一故障"
    assert r_same["reproduced_overflow"] is True
    assert r_same["first_overflow"]["step"] == 4
    stages = {c["name"]: c["stage"] for c in r_same["first_overflow"]["components"]}
    assert stages == {"rms_velocity_mms": "accumulate",
                      "peak_accel_ms2": "accumulate"}

    # 2) 单条 #15 -> 别的故障（转换阶段即溢出，且分量集合不同）
    r_diff = run_replay(ds, [15], sb["weights"], sb["momentum"],
                        expected_signature=sig)
    assert r_diff["match"] == "different_failure"
    assert r_diff["match_label"] == "别的故障"
    assert r_diff["reproduced_overflow"] is True
    dcomps = r_diff["first_overflow"]["components"]
    assert len(dcomps) == 1
    assert dcomps[0]["name"] == "peak_accel_ms2"
    assert dcomps[0]["kind"] == "positive_inf"
    assert dcomps[0]["stage"] == "cast"
    assert "别的故障" in r_diff["verdict"]

    # 3) 小前缀 -> 全程有限
    r_fin = run_replay(ds, [9, 10], sb["weights"], sb["momentum"],
                       expected_signature=sig)
    assert r_fin["match"] == "finite"
    assert r_fin["match_label"] == "全程有限"
    assert r_fin["reproduced_overflow"] is False
    assert r_fin["first_overflow"] is None
    assert r_fin["replay_signature"] is None

    # 4) 完整失败批次 -> 同一故障（与训练时首个非有限步骤一致）
    r_full = run_replay(ds, f["batch_sample_ids"], sb["weights"], sb["momentum"],
                        expected_signature=sig)
    assert r_full["match"] == "same_failure"
    assert r_full["first_overflow"]["step"] == f["overflow_step"]
    assert r_full["first_overflow"]["sample_id"] == f["overflow_sample_id"]

    # 5) 未提供期望签名 -> 保持旧行为（只报溢出，不分类）
    r_legacy = run_replay(ds, [15], sb["weights"], sb["momentum"])
    assert r_legacy["match"] == "overflow"
    assert r_legacy["reproduced_overflow"] is True


def test_replay_rejects_malformed_expected_signature():
    ds = _ov()
    w0 = [0.0] * ds.n_features
    for bad in (
        [{"index": 0, "kind": "positive_inf"}],                 # 缺 stage
        [{"index": 0, "kind": "positive_inf", "stage": "x"}],   # 非法阶段
        [{"index": 0, "kind": "inf", "stage": "cast"}],         # 非法类型
    ):
        try:
            run_replay(ds, [1, 2], w0, expected_signature=bad)
            raise AssertionError(f"非法签名应报错: {bad}")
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
