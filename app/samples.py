"""内置设备振动样本集。

包含两个内置样本：

1. ``vibration_normal`` —— 常规振动工况，特征尺度温和，float16 分批累加
   不会溢出，用于展示带动量线性回归的正常训练与损失下降。
2. ``fp16_overflow_repro`` —— 专门构造的溢出复现夹具：每条样本的梯度
   都是有限的 float16 值，但按样本原顺序在 float16 累加器中相加时，
   前 8 条批次会在第 5 条首次溢出。数值经过精确标定（见模块底部注释）。

所有数据均在 CPU 上由 NumPy 确定性生成，不依赖任何外部文件或网络。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SampleSet:
    key: str
    name: str
    tagline: str
    description: str
    feature_names: list[str]
    target_name: str
    X: np.ndarray  # shape (n_samples, n_features), float64
    y: np.ndarray  # shape (n_samples,), float64
    suggested_batch_size: int = 8
    overflow_fixture: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def row(self, i: int) -> tuple[np.ndarray, float]:
        return self.X[i], float(self.y[i])


def _build_normal_dataset() -> SampleSet:
    """常规振动数据集：固定随机种子生成，目标由一个线性模型加小噪声得到。"""
    rng = np.random.default_rng(20261206)
    n = 48
    # 特征尺度统一在 O(0.25~18) 且各列量级接近，使零初始化时单批梯度求和
    # 远低于 float16 上限，同时各权重坐标能在少数批次内协同收敛。
    rms_velocity = rng.uniform(2.0, 11.0, size=n)          # 振动速度有效值 mm/s
    peak_accel = rng.uniform(1.0, 18.0, size=n)            # 峰值加速度 m/s^2
    crest_factor = rng.uniform(2.2, 5.8, size=n)           # 峰值因子
    dominant_freq_100hz = rng.uniform(0.25, 4.80, size=n)  # 主导频率 / 100 Hz
    bias = np.ones(n, dtype=np.float64)

    X = np.column_stack(
        [rms_velocity, peak_accel, crest_factor, dominant_freq_100hz, bias]
    )
    true_w = np.array([0.35, 0.12, 0.70, 0.55, 1.20])
    noise = rng.normal(0.0, 0.25, size=n)
    y = X @ true_w + noise  # 综合振动烈度（标定值）

    return SampleSet(
        key="vibration_normal",
        name="设备振动 · 常规工况",
        tagline="48 条常规振动记录，训练正常收敛",
        description=(
            "模拟旋转设备（电机/泵组）的振动监测记录：振动速度有效值、峰值加速度、"
            "峰值因子、主导频率（按 100 Hz 刻度）与截距项，目标为综合振动烈度。"
            "数据满足近似线性关系并带少量噪声，各特征尺度均衡。使用默认批大小 8、"
            "学习率 3e-5、动量 0.9 时共 6 个批次，float16 梯度累加全程有限，"
            "全数据集 SSE 逐批单调下降（约 3679 → 746）。"
        ),
        feature_names=[
            "rms_velocity_mms",
            "peak_accel_ms2",
            "crest_factor",
            "dominant_freq_100hz",
            "bias",
        ],
        target_name="vibration_level",
        X=X.astype(np.float64),
        y=y.astype(np.float64),
        suggested_batch_size=8,
        overflow_fixture=False,
        notes=[
            "特征为物理量纲的归一化刻度，梯度求和量级温和。",
            "默认学习率 3e-5、动量 0.9，批大小 8，共 6 个批次。",
        ],
    )


def _build_overflow_fixture() -> SampleSet:
    """构造“单条梯度有限、顺序累加溢出”的最小复现夹具（16 条）。

    关键标定（初始权重 w=0 时，平方误差梯度 g_i = (w·x_i - y_i)·x_i = -y_i·x_i）：

    令目标 y 恒为 1.0，``impact_energy_index`` 列前 8 条取
    [16000,16000,16000,16000,24000,8000,8000,8000]，
    则该特征分量的逐条梯度（恰好可被 float16 精确表示）为
    [-16000,-16000,-16000,-16000,-24000,-8000,-8000,-8000]。

    float16 顺序累加：
        -16000 → -32000 → -48000 → -64000（仍有限）
        第 5 条加 -24000：-64000 + -24000 = -88000 → -Inf（首次溢出）。

    穷举失败批次的全部子集可得：最小基数为 4，字典序最小的复现组合是
    样本编号 [#1, #2, #3, #5]（相对顺序不变）：
        -16000 → -32000 → -48000 → 加 -24000 = -Inf。
    而前缀 [#1,#2,#3,#4] 累加结果为 -64000，不溢出，可作对照。
    """
    n = 16
    impact = np.array(
        [
            16000.0, 16000.0, 16000.0, 16000.0,
            24000.0, 8000.0, 8000.0, 8000.0,   # 第 1 批（批大小 8）
            4000.0, 4000.0, 4000.0, 4000.0,
            6000.0, 2000.0, 2000.0, 2000.0,   # 第 2 批：低量级对照
        ],
        dtype=np.float64,
    )
    # 其余振动特征取小尺度，保证它们的梯度分量远小于溢出分量，不干扰首次溢出定位。
    rms_velocity = np.array(
        [3.1, 4.2, 5.0, 3.8, 7.6, 2.4, 2.9, 3.3,
         2.2, 2.6, 3.0, 2.8, 4.1, 1.8, 2.0, 2.4],
        dtype=np.float64,
    )
    crest_factor = np.array(
        [3.2, 3.5, 4.1, 3.0, 5.2, 2.6, 2.8, 3.1,
         2.7, 2.9, 3.3, 3.0, 4.0, 2.3, 2.5, 2.7],
        dtype=np.float64,
    )
    bias = np.ones(n, dtype=np.float64)
    X = np.column_stack([impact, rms_velocity, crest_factor, bias])
    y = np.ones(n, dtype=np.float64)  # 标定目标，保证梯度分量精确等于设计值

    return SampleSet(
        key="fp16_overflow_repro",
        name="溢出复现夹具 · 逐条有限/累加溢出",
        tagline="16 条标定样本，批大小 8 时首批即触发 float16 溢出",
        description=(
            "为复现“每条样本梯度均有限，但按原顺序用 float16 累加后溢出”而构造的"
            "最小夹具。第 1 批 8 条样本中，冲击能量分量的逐条梯度为 "
            "-16000×4、-24000、-8000×3（均在 float16 有限范围内，上限 65504）；"
            "顺序累加至第 5 条时结果为 -88000，超出 float16 范围变为 -Inf。"
            "训练器在首次溢出时中止该批、不做权重更新，并保留批前权重与动量；"
            "页面会穷举失败批次的全部子集，给出能在批前状态复现溢出的最少样本编号，"
            "并支持按原相对顺序重放核实。推荐批大小 8。"
        ),
        feature_names=[
            "impact_energy_index",
            "rms_velocity_mms",
            "crest_factor",
            "bias",
        ],
        target_name="calibrated_response",
        X=X,
        y=y,
        suggested_batch_size=8,
        overflow_fixture=True,
        notes=[
            "float16 有限上限为 65504；单条梯度最大绝对值 24000，均有限。",
            "完整批次首次溢出：第 5 条（样本 #5，impact_energy_index 分量）。",
            "最小复现组合：4 条，样本 #1、#2、#3、#5（字典序最小）。",
            "对照：仅重放 #1–#4 累加结果为 -64000，不溢出。",
            "训练在首批溢出即停止，权重/动量保持初始零状态（最后一次成功更新之前）。",
        ],
    )


DATASETS: dict[str, SampleSet] = {
    ds.key: ds for ds in (_build_normal_dataset(), _build_overflow_fixture())
}


def list_datasets() -> list[SampleSet]:
    return list(DATASETS.values())


def get_dataset(key: str) -> SampleSet | None:
    return DATASETS.get(key)
