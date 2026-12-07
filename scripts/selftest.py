#!/usr/bin/env python3
"""交付前端到端自测：

1. 引擎关键断言（溢出定位 / 最小组合 / 重放 / 常规收敛）；
2. 以与 Docker CMD 相同的方式启动 `uvicorn app.main:app`（127.0.0.1:8011）；
3. 用标准库 urllib 走真实 HTTP 核验页面、静态资源与全部 API（含 422 校验）。

用法：
    python3 scripts/selftest.py
退出码 0 表示全部通过。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import run_replay, run_training  # noqa: E402
from app.samples import get_dataset  # noqa: E402

PORT = int(os.environ.get("SELFTEST_PORT", "8011"))
BASE = f"http://127.0.0.1:{PORT}"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def http(method: str, path: str, payload: dict | None = None, timeout: int = 10):
    url = BASE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def wait_for_health(proc: subprocess.Popen, deadline: float = 40.0) -> bool:
    start = time.time()
    while time.time() - start < deadline:
        if proc.poll() is not None:
            return False
        try:
            status, _ = http("GET", "/api/health", timeout=3)
            if status == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    return False


def engine_checks() -> None:
    print("\n=== 1. 引擎层关键断言 ===")
    ov = get_dataset("fp16_overflow_repro")
    rep = run_training(ov, batch_size=8, learning_rate=3e-5, momentum=0.9)
    f = rep["failure"]
    check("溢出样例 bs=8 状态为 overflow", rep["status"] == "overflow")
    check("首次溢出在第 5 步 / 样本 #5",
          f["overflow_step"] == 5 and f["overflow_sample_id"] == 5,
          f"step={f['overflow_step']} sample=#{f['overflow_sample_id']}")
    check("溢出分量为 impact_energy_index = -∞",
          f["overflow_components"][0]["name"] == "impact_energy_index"
          and f["overflow_components"][0]["kind"] == "negative_inf")
    mn = f["minimal"]
    check("最小组合为 4 条且字典序最小是 [1,2,3,5]",
          mn["minimal_size"] == 4 and mn["primary"]["sample_ids"] == [1, 2, 3, 5],
          str(mn["primary"]["sample_ids"]))
    check("批前权重/动量保留为零，最终状态无成功批次",
          f["state_before"]["weights"] == [0.0] * 4
          and rep["final_state"]["last_successful_batch_number"] is None)

    w0 = f["state_before"]["weights"]
    rmin = run_replay(ov, [1, 2, 3, 5], w0, f["state_before"]["momentum"])
    check("引擎重放最小组合复现溢出（第 4 步）",
          rmin["reproduced_overflow"] and rmin["first_overflow"]["step"] == 4)
    rp = run_replay(ov, [1, 2, 3, 4], w0)
    check("对照前缀 #1-#4 不溢出（终值 -64000）",
          (not rp["reproduced_overflow"]) and rp["final_acc"][0] == -64000.0)

    nm = get_dataset("vibration_normal")
    rn = run_training(nm, batch_size=8, learning_rate=3e-5, momentum=0.9)
    full = [c["loss_full_after"] for c in rn["loss_curve"]]
    monotone = all(a > b for a, b in zip(full, full[1:]))
    check("常规样本完成且全量 SSE 单调下降",
          rn["status"] == "completed" and monotone
          and full[-1] < rn["initial_loss_full"] * 0.3,
          f"{rn['initial_loss_full']:.0f} -> {full[-1]:.0f}")

    json.dumps(rep, allow_nan=False)
    check("训练报告可严格 JSON 序列化（无 NaN/Infinity）", True)

    # --- 常规工况 bs=8 lr=0.2：第 2 批累加阶段溢出，同一故障最小组合 ---
    r2 = run_training(nm, batch_size=8, learning_rate=0.2, momentum=0.9)
    f2 = r2["failure"]
    sig2 = {c["name"]: (c["kind"], c["stage"]) for c in f2["overflow_components"]}
    check("lr=0.2 第 2 批溢出，签名为两个分量的累加阶段 +Inf",
          f2["batch_number"] == 2 and sig2 == {
              "rms_velocity_mms": ("positive_inf", "accumulate"),
              "peak_accel_ms2": ("positive_inf", "accumulate"),
          }, str(sig2))
    mn2 = f2["minimal"]
    check("lr=0.2 最小组合为同一故障 K=4（不含 cast 溢出的单条 #15）",
          mn2["minimal_size"] == 4
          and [s["sample_ids"] for s in mn2["all_minimal_subsets"]] == [
              [9, 12, 13, 14], [10, 13, 14, 16], [11, 13, 14, 16], [12, 13, 14, 16]]
          and mn2["search_space"]["overflow_subsets_rejected"] > 0,
          f"K={mn2['minimal_size']} rejected={mn2['search_space']['overflow_subsets_rejected']}")
    sb2, comps2 = f2["state_before"], f2["signature"]["components"]
    r_same = run_replay(nm, [9, 12, 13, 14], sb2["weights"], sb2["momentum"],
                        expected_signature=comps2)
    r_diff = run_replay(nm, [15], sb2["weights"], sb2["momentum"],
                        expected_signature=comps2)
    r_fin = run_replay(nm, [9, 10], sb2["weights"], sb2["momentum"],
                       expected_signature=comps2)
    check("重放三分类：最小组合=同一故障 / 单条#15=别的故障(cast) / 前缀=全程有限",
          r_same["match"] == "same_failure"
          and r_diff["match"] == "different_failure"
          and r_diff["first_overflow"]["components"][0]["stage"] == "cast"
          and r_fin["match"] == "finite")
    json.dumps(r2, allow_nan=False)
    check("lr=0.2 报告可严格 JSON 序列化", True)


def http_checks() -> None:
    print("\n=== 2. 真实 HTTP 服务核验（uvicorn app.main:app） ===")
    status, body = http("GET", "/api/health")
    check("GET /api/health -> 200", status == 200, body[:120])

    status, body = http("GET", "/")
    check("GET / 返回网页且含标题", status == 200 and "float16 梯度溢出复现台" in body)

    status, body = http("GET", "/static/app.js")
    check("GET /static/app.js -> 200 且含重放逻辑",
          status == 200 and "runReplay" in body and "/api/replay" in body)

    status, body = http("GET", "/static/styles.css")
    check("GET /static/styles.css -> 200", status == 200 and "status-overflow" in body)

    status, body = http("GET", "/api/datasets")
    keys = [d["key"] for d in json.loads(body)["datasets"]]
    check("GET /api/datasets 含两个内置集",
          status == 200 and keys == ["vibration_normal", "fp16_overflow_repro"], str(keys))

    status, body = http("POST", "/api/train", {
        "dataset_key": "fp16_overflow_repro", "batch_size": 8,
        "learning_rate": 0.00003, "momentum": 0.9})
    rep = json.loads(body) if status == 200 else {}
    check("POST /api/train 溢出夹具 bs=8 -> 200 且答案 [1,2,3,5]",
          status == 200
          and rep.get("failure", {}).get("minimal", {}).get("primary", {}).get("sample_ids") == [1, 2, 3, 5],
          f"http={status}")

    sb = rep.get("failure", {}).get("state_before", {})
    status, body = http("POST", "/api/replay", {
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 2, 3, 5],
        "weights_before": sb.get("weights", [0.0] * 4),
        "momentum_before": sb.get("momentum", [0.0] * 4)})
    rr = json.loads(body) if status == 200 else {}
    check("POST /api/replay 最小组合 -> 复现",
          status == 200 and rr.get("reproduced_overflow") is True,
          f"http={status} step={rr.get('first_overflow', {}).get('step')}")

    status, _ = http("POST", "/api/train",
                      {"dataset_key": "fp16_overflow_repro", "batch_size": 9})
    check("batch_size=9 被 Pydantic 拒绝 -> 422", status == 422, f"http={status}")

    status, _ = http("POST", "/api/train",
                      {"dataset_key": "nope", "batch_size": 8})
    check("未知样本集 -> 404", status == 404, f"http={status}")

    status, body = http("POST", "/api/train", {
        "dataset_key": "vibration_normal", "batch_size": 8})
    rn = json.loads(body) if status == 200 else {}
    check("常规集默认参数训练完成 -> 200",
          status == 200 and rn.get("status") == "completed", f"http={status}")

    # --- 常规工况 lr=0.2：报告与重放的同一故障判定（HTTP 层） ---
    status, body = http("POST", "/api/train", {
        "dataset_key": "vibration_normal", "batch_size": 8, "learning_rate": 0.2})
    r2 = json.loads(body) if status == 200 else {}
    f2 = r2.get("failure", {})
    mn2 = f2.get("minimal", {})
    check("HTTP lr=0.2 报告：第 2 批溢出，最小组合 [9,12,13,14]（同一故障）",
          status == 200 and f2.get("batch_number") == 2
          and mn2.get("primary", {}).get("sample_ids") == [9, 12, 13, 14]
          and f2.get("signature", {}).get("key") == [
              [0, "positive_inf", "accumulate"], [1, "positive_inf", "accumulate"]],
          f"http={status}")
    sb2 = f2.get("state_before", {})
    sig2 = f2.get("signature", {}).get("components")

    def _replay(ids):
        s, b = http("POST", "/api/replay", {
            "dataset_key": "vibration_normal", "sample_ids": ids,
            "weights_before": sb2.get("weights"),
            "momentum_before": sb2.get("momentum"),
            "expected_signature": sig2})
        return s, (json.loads(b) if s == 200 else {})

    status, rr = _replay([9, 12, 13, 14])
    check("HTTP 重放最小组合 -> 同一故障",
          status == 200 and rr.get("match") == "same_failure", f"http={status}")
    status, rr = _replay([15])
    check("HTTP 重放单条 #15 -> 别的故障（cast 阶段）",
          status == 200 and rr.get("match") == "different_failure"
          and rr.get("first_overflow", {}).get("components", [{}])[0].get("stage") == "cast",
          f"http={status}")
    status, rr = _replay([9, 10])
    check("HTTP 重放前缀 #9,#10 -> 全程有限",
          status == 200 and rr.get("match") == "finite", f"http={status}")


def main() -> int:
    engine_checks()

    print(f"\n=== 3. 启动 uvicorn（端口 {PORT}） ===")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if not wait_for_health(proc):
            out = proc.stdout.read(2000) if proc.stdout else ""
            check("uvicorn 健康检查通过", False, "服务未在 40s 内就绪\n" + out)
            _summary()
            return 1
        check("uvicorn 已启动并通过 /api/health 轮询", True)
        http_checks()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    return _summary()


def _summary() -> int:
    total = len(CHECKS)
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"\n{'='*60}\n自测结果：{passed}/{total} 项通过")
    if passed != total:
        print("失败项：")
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  - {name} {detail}")
        return 1
    print("全部自测通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
