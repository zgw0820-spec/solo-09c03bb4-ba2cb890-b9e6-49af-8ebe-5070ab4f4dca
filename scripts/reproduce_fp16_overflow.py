#!/usr/bin/env python3
"""命令行复现：单条梯度均有限、float16 顺序累加溢出的最小样本组合。

不启动网页也能把证据交给维护者：
    python3 scripts/reproduce_fp16_overflow.py
    python3 scripts/reproduce_fp16_overflow.py --batch-size 8 --json

输出包括：逐条 fp16 梯度与累加轨迹、首次溢出位置、穷举得到的最少样本编号，
以及对最小组合的独立重放核实。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engine import run_replay, run_training  # noqa: E402
from app.samples import get_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="float16 梯度累加溢出最小复现")
    parser.add_argument("--batch-size", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    args = parser.parse_args()

    ds = get_dataset("fp16_overflow_repro")
    report = run_training(ds, batch_size=args.batch_size,
                          learning_rate=3e-5, momentum=0.9)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report["status"] == "overflow" else 0

    print("=" * 72)
    print("设备振动模型 · float16 梯度累加溢出最小复现")
    print("=" * 72)
    print(f"样本集        : {ds.name}（{ds.n_samples} 条，{ds.n_features} 特征）")
    print(f"批大小        : {args.batch_size}")
    print(f"NumPy         : {np.__version__}（CPU），累加器 dtype=float16，"
          f"有限上限 {np.finfo(np.float16).max}")
    print()

    if report["status"] != "overflow":
        print("本次配置未发生溢出（可尝试 --batch-size 8，即默认标定配置）。")
        return 0

    f = report["failure"]
    print(f"失败批次      : 第 {f['batch_number']} 批，样本编号 {f['batch_sample_ids']}")
    print(f"首次溢出      : 批次内第 {f['overflow_step']} 步，样本 #{f['overflow_sample_id']}")
    for c in f["overflow_components"]:
        print(f"                分量 {c['name']} 累加结果 -> {c['symbol']}")
    print()
    print("失败批次逐步 float16 累加轨迹（impact_energy_index 分量）：")
    j = ds.feature_names.index("impact_energy_index")
    for s in f["steps"]:
        g = s["grad_fp16"][j]
        acc = s["acc_fp16"][j]
        g_s = "∞" if g is None else f"{g:>9}"
        acc_s = "∞" if acc is None else f"{acc:>9}"
        mark = "  <-- 溢出" if not s["finite"] else ""
        print(f"  step {s['step']}  sample #{s['sample_id']:<2}  "
              f"g_fp16={g_s}  acc_fp16={acc_s}{mark}")
    print()

    mn = f["minimal"]
    primary = mn["primary"]["sample_ids"]
    print(f"子集穷举      : 失败批次 {mn['search_space']['batch_size']} 条样本，"
          f"{mn['search_space']['all_nonempty_subsets']} 个非空子集，"
          f"评估 {mn['search_space']['combinations_evaluated']} 个组合")
    print(f"最少复现条数  : {mn['minimal_size']}")
    print(f"最小样本编号  : {primary}（字典序最小；组内保持原相对顺序）")
    print(f"该基数全部组合: {[s['sample_ids'] for s in mn['all_minimal_subsets']]}")
    print()

    # 独立重放核实
    sb = f["state_before"]
    check = run_replay(ds, primary, sb["weights"], sb["momentum"])
    print("重放核实      : " + ("✅ 复现溢出" if check["reproduced_overflow"] else "❌ 未复现"))
    print(f"                {check['verdict']}")
    control = run_replay(ds, [1, 2, 3, 4], sb["weights"])
    print("对照 [#1,#2,#3,#4] : "
          + ("溢出（异常）" if control["reproduced_overflow"]
             else f"不溢出，终值 {control['final_acc'][j]}（有限）"))
    print()
    print("训练状态      : 停在最后一次成功更新；本夹具首批即失败，"
          "权重/动量保持批前零状态。")
    print("网页核实      : docker compose up --build 后打开 http://localhost:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
