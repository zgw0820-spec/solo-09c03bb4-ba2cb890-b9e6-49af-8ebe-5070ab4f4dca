#!/usr/bin/env python3
"""命令行复现：float16 顺序累加溢出的最小样本组合（同一故障签名过滤）。

不启动网页也能把证据交给维护者：
    python3 scripts/reproduce_fp16_overflow.py                 # 夹具：逐条有限/累加溢出
    python3 scripts/reproduce_fp16_overflow.py --dataset vibration_normal \
        --learning-rate 0.2                                    # 常规工况：第 2 批累加阶段溢出
    python3 scripts/reproduce_fp16_overflow.py --json

输出包括：逐条 fp16 梯度与累加轨迹、首次故障的分量/非有限值类型/发生阶段、
按“同一故障签名”穷举得到的最少样本编号，以及对最小组合的独立重放核实
（同一故障 / 别的故障 / 全程有限）。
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
    parser = argparse.ArgumentParser(description="float16 梯度累加溢出最小复现（同一故障）")
    parser.add_argument("--dataset", default="fp16_overflow_repro",
                        choices=["fp16_overflow_repro", "vibration_normal"])
    parser.add_argument("--batch-size", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    args = parser.parse_args()

    ds = get_dataset(args.dataset)
    report = run_training(ds, batch_size=args.batch_size,
                          learning_rate=args.learning_rate, momentum=args.momentum)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    print("=" * 72)
    print("设备振动模型 · float16 梯度累加溢出最小复现（同一故障签名过滤）")
    print("=" * 72)
    print(f"样本集        : {ds.name}（{ds.n_samples} 条，{ds.n_features} 特征）")
    print(f"批大小        : {args.batch_size}    学习率: {args.learning_rate}    动量: {args.momentum}")
    print(f"NumPy         : {np.__version__}（CPU），累加器 dtype=float16，"
          f"有限上限 {np.finfo(np.float16).max}")
    print()

    if report["status"] != "overflow":
        print("本次配置未发生溢出（夹具请用 --batch-size 8；常规集可试 --learning-rate 0.2）。")
        return 0

    f = report["failure"]
    print(f"失败批次      : 第 {f['batch_number']} 批，样本编号 {f['batch_sample_ids']}")
    print(f"首次溢出      : 批次内第 {f['overflow_step']} 步，样本 #{f['overflow_sample_id']}")
    for c in f["overflow_components"]:
        print(f"                分量 {c['name']} -> {c['symbol']}"
              f"（{c['kind']}，{c['stage_label']}）")
    print(f"故障签名      : {f['signature']['key']}")
    print(f"批前权重      : {f['state_before']['weights']}")
    print(f"批前动量      : {f['state_before']['momentum']}")
    print()
    print("失败批次逐步 float16 累加轨迹（含非有限分量的阶段标注）：")
    names = ds.feature_names
    for s in f["steps"]:
        marks = ""
        if not s["finite"]:
            marks = "  <-- 非有限: " + ", ".join(
                f"{c['name']} {c['symbol']}({c['stage_label']})"
                for c in s["overflow_components"]
            )
        cells = []
        for j, name in enumerate(names):
            g = s["grad_fp16"][j]
            a = s["acc_fp16"][j]
            g_s = "∞" if g is None else f"{g:g}"
            a_s = "∞" if a is None else f"{a:g}"
            cells.append(f"{name}: {g_s} -> {a_s}")
        print(f"  step {s['step']}  sample #{s['sample_id']:<2}  " + " | ".join(cells) + marks)
    print()

    mn = f["minimal"]
    primary = mn["primary"]["sample_ids"]
    print(f"子集穷举      : 失败批次 {mn['search_space']['batch_size']} 条样本，"
          f"{mn['search_space']['all_nonempty_subsets']} 个非空子集，"
          f"评估 {mn['search_space']['combinations_evaluated']} 个组合")
    print(f"同一故障判据  : 仅计入首个非有限步骤的分量/非有限值类型/发生阶段"
          f"与失败批次完全一致的子集；")
    print(f"                已评估组合中另有 "
          f"{mn['search_space'].get('overflow_subsets_rejected', 0)} 个溢出子集"
          f"因故障签名不同（别的故障）被排除。")
    print(f"最少复现条数  : {mn['minimal_size']}")
    print(f"最小样本编号  : {primary}（字典序最小；组内保持原相对顺序）")
    print(f"该基数全部组合: {[s['sample_ids'] for s in mn['all_minimal_subsets']]}")
    print()

    # 独立重放核实（携带失败批次故障签名 -> 三分类判定）
    sb = f["state_before"]
    sig = f["signature"]["components"]
    check = run_replay(ds, primary, sb["weights"], sb["momentum"],
                       expected_signature=sig)
    print(f"重放核实      : {check['match_label']} —— {check['verdict']}")
    full = run_replay(ds, f["batch_sample_ids"], sb["weights"], sb["momentum"],
                      expected_signature=sig)
    print(f"完整批次重放  : {full['match_label']}"
          f"（第 {full['first_overflow']['step']} 步，与训练一致）")
    print()
    print("训练状态      : 停在最后一次成功更新；失败批次的权重/动量更新未应用，"
          "批前状态已完整保留。")
    print("网页核实      : docker compose up --build 后打开 http://localhost:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
