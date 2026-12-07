/* 设备振动 float16 梯度溢出复现台 · 前端逻辑（原生 JS，无依赖） */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    datasets: [],
    datasetMap: new Map(),
    overview: null,       // 当前选中样本集 overview（含 rows）
    lastReport: null,
    lastReplay: null,
  };

  // ------------------------------------------------------------------ utils
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function fmtNum(v) {
    if (v === null || v === undefined) return "∞";
    if (typeof v !== "number" || !Number.isFinite(v)) return "∞";
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-4 || a >= 1e7)) return v.toExponential(2);
    return String(Math.round(v * 1e4) / 1e4);
  }

  function fmtLoss(v) {
    if (v === null || v === undefined) return "—";
    if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US");
    return (Math.round(v * 100) / 100).toString();
  }

  let toastTimer = null;
  function toast(msg, kind) {
    let el = document.querySelector(".toast");
    if (!el) {
      el = document.createElement("div");
      el.className = "toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.className = "toast show " + (kind === "err" ? "toast-err" : "toast-ok");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = "toast"; }, 2600);
  }

  async function api(path, options) {
    const resp = await fetch(path, Object.assign(
      { headers: { "Content-Type": "application/json" } }, options
    ));
    let data = null;
    const text = await resp.text();
    try { data = text ? JSON.parse(text) : null; } catch (e) { data = { detail: text }; }
    if (!resp.ok) {
      let msg = "请求失败（HTTP " + resp.status + "）";
      if (data) {
        if (typeof data.detail === "string") msg = data.detail;
        else if (Array.isArray(data.detail)) {
          msg = data.detail
            .map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`)
            .join("\n");
        } else if (data.message) msg = data.message;
      }
      const err = new Error(msg);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      toast("已复制：" + text);
    } catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); toast("已复制：" + text); }
      catch (_) { toast("复制失败，请手动选择", "err"); }
      document.body.removeChild(ta);
    }
  }

  // ------------------------------------------------------- vector trace chips
  const STAGE_LABELS = { cast: "float16 转换阶段", accumulate: "累加阶段" };
  const STAGE_SHORT = { cast: "转换", accumulate: "累加" };
  function stageLabel(c) {
    return (c && c.stage_label) || STAGE_LABELS[c && c.stage] || "";
  }
  function stageShort(c) {
    return STAGE_SHORT[c && c.stage] || "";
  }
  function compText(c) { // “name +∞（累加阶段）”
    return c.name + " " + c.symbol + (stageLabel(c) ? "（" + stageLabel(c) + "）" : "");
  }

  function vecChips(values, names, badMap) {
    if (!values) return '<span class="muted">—</span>';
    return '<span class="vec-cell">' + values.map((v, j) => {
      const comp = badMap && badMap[j];
      let cls = "vec-item";
      let text;
      if (v === null || v === undefined) {
        cls += " v-bad";
        text = comp ? comp.symbol : "∞";
      } else {
        text = fmtNum(v);
        if (Math.abs(v) >= 32768) cls += " v-warn";
      }
      const rawTip = comp ? `非有限分量：${comp.kind}` : `原值 ${v}`;
      return `<span class="${cls}" title="${esc(names[j] || ("w" + j))} · ${esc(rawTip)}">` +
        `<span class="vec-name">${esc((names[j] || ("w" + j)).replace(/_/g, " "))}</span>${text}</span>`;
    }).join("") + "</span>";
  }

  function traceHeadBody(steps, names) {
    const head = "<thead><tr>" +
      "<th>步</th><th>样本编号</th><th>该步加入的 fp16 梯度</th><th>float16 累加器</th><th>判定</th>" +
      "</tr></thead>";
    const body = "<tbody>" + steps.map((s) => {
      const badMap = {};
      (s.overflow_components || []).forEach((c) => { badMap[c.index] = c; });
      const g = vecChips(s.grad_fp16, names, {});
      const acc = vecChips(s.acc_fp16, names, badMap);
      const verdict = s.finite
        ? '<span class="num-ok">有限</span>'
        : `<span class="num-bad">非有限 ${esc((s.overflow_components || []).map((c) => c.symbol + "·" + stageShort(c)).join(" "))}</span>`;
      return `<tr class="${s.finite ? "" : "row-hot"}">` +
        `<td>${s.step}</td><td><strong>#${s.sample_id}</strong></td>` +
        `<td>${g}</td><td>${acc}</td><td>${verdict}</td></tr>`;
    }).join("") + "</tbody>";
    return head + body;
  }

  function traceTableHtml(steps, names) {
    return `<table class="data-table trace-table">${traceHeadBody(steps, names)}</table>`;
  }

  // ------------------------------------------------------------- dataset views
  function renderDatasetMeta(ds) {
    const chips = [
      `<span class="chip">${ds.n_samples} 条样本</span>`,
      `<span class="chip">${ds.n_features} 个特征</span>`,
      `<span class="chip">目标：${esc(ds.target_name)}</span>`,
      `<span class="chip ${ds.overflow_fixture ? "chip-warn" : "chip-ok"}">` +
        (ds.overflow_fixture ? "溢出复现夹具" : "正常收敛样本") + "</span>",
    ].join("");
    $("datasetMeta").innerHTML =
      `<div class="ds-name">${esc(ds.name)}</div>` +
      `<div class="ds-tag">${esc(ds.tagline)}</div>` +
      `<div class="ds-chips">${chips}</div>` +
      `<p style="margin:8px 0 0">${esc(ds.description)}</p>` +
      (ds.notes && ds.notes.length
        ? "<ul>" + ds.notes.map((n) => `<li>${esc(n)}</li>`).join("") + "</ul>"
        : "");
  }

  function renderSampleTable(ds) {
    const thead = "<thead><tr><th>样本编号</th>" +
      ds.feature_names.map((f) => `<th title="${esc(f)}">${esc(f.replace(/_/g, " "))}</th>`).join("") +
      `<th>目标 y</th></tr></thead>`;
    const tbody = "<tbody>" + ds.rows.map((r) => {
      const hot = ds.overflow_fixture && r.sample_id <= ds.suggested_batch_size ? " row-cal" : "";
      return `<tr class="${hot.trim()}"><td>#${r.sample_id}</td>` +
        r.x.map((v) => `<td>${fmtNum(v)}</td>`).join("") +
        `<td><strong>${fmtNum(r.y)}</strong></td></tr>`;
    }).join("") + "</tbody>";
    $("sampleTable").innerHTML = thead + tbody;
    $("datasetTableMeta").textContent =
      `共 ${ds.n_samples} 条 × ${ds.n_features} 特征；${ds.overflow_fixture ? "琥珀色行为推荐首批（批大小 " + ds.suggested_batch_size + "）" : "固定随机种子确定性生成"}`;
  }

  // ------------------------------------------------------------------ chart
  function renderLossChart(report) {
    const wrap = $("lossChartWrap");
    const curve = report.loss_curve || [];
    if (!curve.length) { wrap.hidden = true; return; }
    wrap.hidden = false;
    const pts = [{ label: "初始", v: report.initial_loss_full }]
      .concat(curve.map((c) => ({ label: "#" + c.batch_number, v: c.loss_full_after })));

    const W = 760, H = 240, PAD_L = 66, PAD_R = 20, PAD_T = 22, PAD_B = 36;
    const iw = W - PAD_L - PAD_R, ih = H - PAD_T - PAD_B;
    const vals = pts.map((p) => p.v);
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (hi === lo) { hi = lo + 1; }
    const pad = (hi - lo) * 0.08;
    lo = Math.max(0, lo - pad); hi += pad;
    const x = (i) => PAD_L + (pts.length === 1 ? iw / 2 : (i * iw) / (pts.length - 1));
    const y = (v) => PAD_T + (1 - (v - lo) / (hi - lo)) * ih;

    const grid = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const gy = PAD_T + t * ih;
      const gv = hi - t * (hi - lo);
      return `<line x1="${PAD_L}" y1="${gy.toFixed(1)}" x2="${W - PAD_R}" y2="${gy.toFixed(1)}"/>` +
        `<text x="${PAD_L - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end">${fmtLoss(gv)}</text>`;
    }).join("");

    const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
    const areaPath = `${linePath} L${x(pts.length - 1).toFixed(1)},${(PAD_T + ih).toFixed(1)} L${x(0).toFixed(1)},${(PAD_T + ih).toFixed(1)} Z`;
    const dots = pts.map((p, i) =>
      `<circle class="${i === pts.length - 1 ? "chart-point-last" : "chart-point"}" cx="${x(i).toFixed(1)}" cy="${y(p.v).toFixed(1)}" r="${i === pts.length - 1 ? 5 : 3.6}"/>` +
      (i === pts.length - 1 ? `<text x="${x(i).toFixed(1)}" y="${(y(p.v) - 10).toFixed(1)}" text-anchor="middle" fill="#8ff0cf" font-size="12" font-family="monospace">${fmtLoss(p.v)}</text>` : "")
    ).join("");
    const xlabels = pts.map((p, i) =>
      `<text x="${x(i).toFixed(1)}" y="${H - 12}" text-anchor="middle">${esc(p.label)}</text>`
    ).join("");

    $("lossChart").setAttribute("viewBox", `0 0 ${W} ${H}`);
    $("lossChart").setAttribute("preserveAspectRatio", "xMidYMid meet");
    $("lossChart").innerHTML =
      `<defs><linearGradient id="lossGradient" x1="0" y1="0" x2="0" y2="1">` +
      `<stop offset="0%" stop-color="#4f7cff" stop-opacity="0.35"/>` +
      `<stop offset="100%" stop-color="#4f7cff" stop-opacity="0.02"/></linearGradient></defs>` +
      `<g class="chart-grid">${grid}</g>` +
      `<path class="chart-area" d="${areaPath}"/>` +
      `<path class="chart-line" d="${linePath}"/>` +
      `<g class="chart-axis">${xlabels}${dots}</g>`;
  }

  // ------------------------------------------------------------- batch cards
  function renderBatches(report, names) {
    const list = $("batchList");
    list.innerHTML = report.batches.map((b) => {
      const overflow = b.status === "overflow";
      const open = overflow ? " open" : "";
      let stats = "";
      if (overflow) {
        const fo = b.overflow;
        stats = `<div class="batch-stats">` +
          `<span class="stat stat-bad">首次溢出：第 <b>${fo.step}</b> 步 / 样本 <b>#${fo.sample_id}</b></span>` +
          `<span class="stat stat-bad">分量：<b>${esc(fo.components.map((c) => c.name + " " + c.symbol + "·" + stageShort(c)).join(", "))}</b></span>` +
          `<span class="stat">批前 ‖w‖=<b>${fmtNum(b.weights_norm_before)}</b></span>` +
          `<span class="stat stat-bad">更新未应用，w/m 保持批前状态</span></div>`;
      } else {
        stats = `<div class="batch-stats">` +
          `<span class="stat">批内 SSE：<b>${fmtLoss(b.loss_before)}</b> → <b>${fmtLoss(b.loss_after)}</b></span>` +
          `<span class="stat">全量 SSE：<b>${fmtLoss(b.loss_full_after)}</b></span>` +
          `<span class="stat">‖w‖：<b>${fmtNum(b.weights_norm_before)}</b> → <b>${fmtNum(b.weights_norm_after)}</b></span>` +
          `<span class="stat num-ok">动量更新已应用</span></div>`;
      }
      return `<article class="batch-card${open}" data-batch="${b.batch_index}">` +
        `<button type="button" class="batch-head" aria-expanded="${overflow}">` +
        `<span class="batch-arrow">▶</span>` +
        `<span class="batch-title">第 ${b.batch_number} 批</span>` +
        `<span class="batch-ids">样本 #${b.sample_ids[0]}${b.sample_ids.length > 1 ? "–#" + b.sample_ids[b.sample_ids.length - 1] : ""}（${b.size} 条）</span>` +
        `<span class="batch-spacer"></span>` +
        `<span class="status-pill ${overflow ? "overflow" : "success"}">${overflow ? "溢出 · 已中止" : "累加有限 · 已更新"}</span>` +
        `</button>` +
        `<div class="batch-body">${stats}<div class="table-scroll">${traceTableHtml(b.steps, names)}</div></div>` +
        `</article>`;
    }).join("");

    list.querySelectorAll(".batch-head").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest(".batch-card");
        const isOpen = card.classList.toggle("open");
        btn.setAttribute("aria-expanded", String(isOpen));
      });
    });
  }

  // ----------------------------------------------------------- failure panel
  function renderFailure(report) {
    const sec = $("failureSection");
    const f = report.failure;
    if (!f) { sec.hidden = true; return; }
    sec.hidden = false;
    const names = report.dataset.feature_names;
    const mn = f.minimal;
    const primaryIds = mn.primary.sample_ids;

    $("failureSummary").innerHTML =
      `<div class="failure-summary-text">` +
      `训练在 <strong>第 ${f.batch_number} 批</strong>（样本编号 ${f.batch_sample_ids.map((i) => "#" + i).join("、")}）` +
      `的第 <strong>${f.overflow_step}</strong> 步（处理样本 <strong>#${f.overflow_sample_id}</strong> 时）` +
      `首次检测到 float16 累加器非有限：分量 ` +
      `<strong>${esc(f.overflow_components.map((c) => c.name + " = " + c.symbol + "（" + stageLabel(c) + "）").join("；"))}</strong>。` +
      `引擎随即中止该批，<strong>未执行动量更新</strong>，权重与动量完整保留为批前状态。` +
      `</div>`;

    $("overflowLocation").innerHTML =
      `<div class="kv-list">` +
      `<div class="kv"><span class="k">失败批次</span><span class="v">第 ${f.batch_number} 批 / 共 ${report.planned_batches} 批</span></div>` +
      `<div class="kv"><span class="k">批次样本（原顺序）</span><span class="v">[${f.batch_sample_ids.join(", ")}]</span></div>` +
      `<div class="kv"><span class="k">首次溢出步</span><span class="v bad">第 ${f.overflow_step} 步 / 样本 #${f.overflow_sample_id}</span></div>` +
      f.overflow_components.map((c) =>
        `<div class="kv"><span class="k">溢出分量</span><span class="v bad">${esc(c.name)} → ${c.symbol}（${esc(stageLabel(c))}）</span></div>`
      ).join("") +
      `<div class="kv"><span class="k">故障签名</span><span class="v">${esc(f.overflow_components.map((c) => c.name + "/" + c.kind + "/" + c.stage).join("；"))}</span></div>` +
      `<div class="kv"><span class="k">累加器（溢出时刻）</span><span class="v">${f.accumulator_at_overflow.map((v) => v === null ? "null(∞)" : fmtNum(v)).join(", ")}</span></div>` +
      `</div>`;

    const sb = f.state_before;
    $("stateBefore").innerHTML =
      `<div class="state-table-wrap"><table class="state-table"><thead><tr><th>参数</th>` +
      names.map((n) => `<th>${esc(n.replace(/_/g, " "))}</th>`).join("") +
      `</tr></thead><tbody>` +
      `<tr><td>权重 w（批前）</td>${sb.weights.map((v) => `<td>${fmtNum(v)}</td>`).join("")}</tr>` +
      `<tr><td>动量 m（批前）</td>${sb.momentum.map((v) => `<td>${fmtNum(v)}</td>`).join("")}</tr>` +
      `</tbody></table></div>` +
      `<p class="tiny-note">‖w‖=${fmtNum(sb.weights_norm)}，‖m‖=${fmtNum(sb.momentum_norm)}；` +
      `训练最终状态：${report.final_state.last_successful_batch_number === null
        ? "尚无成功批次（停在初始状态）"
        : "停在第 " + report.final_state.last_successful_batch_number + " 批成功更新后"}。</p>`;

    // minimal main
    const rejected = (mn.search_space && mn.search_space.overflow_subsets_rejected) || 0;
    $("minimalMain").innerHTML =
      `<div class="minimal-main-line">穷举失败批次 ${mn.search_space.batch_size} 条样本的 ` +
      `<strong>${mn.search_space.all_nonempty_subsets}</strong> 个非空子集（实际按基数递增评估 ` +
      `${mn.search_space.combinations_evaluated} 个组合），按<strong>同一故障</strong>判据得到最小复现基数 ` +
      `<strong>${mn.minimal_size}</strong> 条；` +
      `字典序最小组合在其第 <strong>${mn.primary_replay_overflow_step}</strong> 步触发同一故障：</div>` +
      `<div class="minimal-ids">${primaryIds.map((id) => `<span class="sample-chip">#${id}</span>`).join("")}</div>` +
      `<div class="minimal-meta">样本编号按数据集原顺序排列；重放时同样保持该相对顺序。` +
      `同一故障判据：子集首个非有限步骤的出错分量、各分量非有限值类型与发生阶段` +
      `（${esc(f.overflow_components.map((c) => c.name + " " + c.symbol + "·" + stageShort(c)).join("，"))}）须与失败批次完全一致。` +
      (rejected
        ? `已评估组合中另有 <strong>${rejected}</strong> 个溢出子集因故障签名不同（别的故障，如单条样本在 float16 转换阶段即溢出）被排除。`
        : "") +
      `该基数下共找到 <strong>${mn.all_minimal_count}</strong> 个可复现组合（点击下方编号可直接重放）。</div>`;

    $("minimalBtnIds").textContent = "（" + primaryIds.map((i) => "#" + i).join(" ") + "）";

    $("minimalAlternatives").innerHTML =
      mn.all_minimal_subsets.length > 1
        ? `<div class="minimal-alt">全部 ${mn.all_minimal_count} 个最小组合：</div><div class="alt-list">` +
          mn.all_minimal_subsets.map((s) =>
            `<button type="button" class="alt-chip" data-ids="${s.sample_ids.join(",")}">[${s.sample_ids.join(", ")}]</button>`
          ).join("") + `</div>`
        : "";
    $("minimalAlternatives").querySelectorAll(".alt-chip").forEach((btn) => {
      btn.addEventListener("click", () => runReplay(btn.dataset.ids.split(",").map(Number)));
    });

    // custom checkboxes
    $("customChecks").innerHTML = f.batch_sample_ids.map((id) =>
      `<label class="check-item"><input type="checkbox" value="${id}" />#${id}</label>`
    ).join("");
    $("checkAllSamples").checked = false;
    $("checkAllSamples").onchange = (e) => {
      $("customChecks").querySelectorAll("input").forEach((c) => { c.checked = e.target.checked; });
    };

    // wire replay buttons
    $("replayMinimalBtn").onclick = () => runReplay(primaryIds.slice());
    $("replayFullBtn").onclick = () => runReplay(f.batch_sample_ids.slice());
    const prefixIds = f.batch_sample_ids.slice(0, 4);
    const prefixBtn = $("replayPrefixBtn");
    prefixBtn.textContent = `对照：重放批次前 4 条（${prefixIds.map((i) => "#" + i).join(" ")}，通常不溢出）`;
    prefixBtn.onclick = () => runReplay(prefixIds);
    $("replayCustomBtn").onclick = () => {
      const ids = Array.from($("customChecks").querySelectorAll("input:checked")).map((c) => Number(c.value));
      if (!ids.length) { toast("请先勾选至少 1 条样本", "err"); return; }
      runReplay(ids);
    };

    $("copyMinimalBtn").onclick = () => {
      const r = state.lastReport;
      copyText(`dataset=${r.dataset.key} batch_size=${r.config.batch_size} minimal_sample_ids=[${primaryIds.join(",")}]`);
    };
    $("downloadReportBtn").onclick = downloadReport;

    $("replayResult").hidden = true;
    state.lastReplay = null;
  }

  // ----------------------------------------------------------------- replay
  async function runReplay(ids) {
    const report = state.lastReport;
    if (!report || !report.failure) { toast("请先运行训练", "err"); return; }
    const payload = {
      dataset_key: report.dataset.key,
      sample_ids: ids,
      weights_before: report.failure.state_before.weights,
      momentum_before: report.failure.state_before.momentum,
      // 失败批次首次故障签名：服务端据此判定 同一故障/别的故障/全程有限
      expected_signature: (report.failure.signature && report.failure.signature.components) || null,
    };
    try {
      const result = await api("/api/replay", { method: "POST", body: JSON.stringify(payload) });
      state.lastReplay = result;
      renderReplay(result, report.dataset.feature_names);
    } catch (e) {
      toast("重放失败：" + e.message, "err");
    }
  }

  const MATCH_VIEW = {
    same_failure: { cls: "repro-yes", icon: "✅", title: "重放核实：同一故障已复现" },
    different_failure: { cls: "repro-warn", icon: "⚠️", title: "重放结果：出现溢出，但属于别的故障" },
    finite: { cls: "repro-no", icon: "🟢", title: "重放结果：全程有限，未复现故障" },
    overflow: { cls: "repro-warn", icon: "⚠️", title: "重放结果：出现溢出（未分类）" },
  };

  function renderReplay(result, names) {
    const box = $("replayResult");
    box.hidden = false;
    const verdict = $("replayVerdict");
    const view = MATCH_VIEW[result.match] ||
      (result.reproduced_overflow ? MATCH_VIEW.overflow : MATCH_VIEW.finite);
    verdict.className = "replay-verdict " + view.cls;
    const expected = result.expected_signature && result.expected_signature.components;
    const actual = result.replay_signature && result.replay_signature.components;
    verdict.innerHTML =
      `${view.icon} <strong>${view.title}</strong>` +
      (result.match_label ? `<span class="match-pill">${esc(result.match_label)}</span>` : "") +
      `<br/>` + esc(result.verdict) +
      (expected
        ? `<div class="tiny-note" style="color:inherit;opacity:0.85">期望故障签名：${esc(expected.map(compText).join("；"))}` +
          (actual ? `<br/>本次首个非有限步骤：${esc(actual.map(compText).join("；"))}` : "<br/>本次全程有限，无非有限步骤") +
          `</div>`
        : "") +
      `<div class="tiny-note" style="color:inherit;opacity:0.75">重放顺序（升序恢复原相对顺序）：[${result.order_sample_ids.join(", ")}]；${esc(result.note)}</div>`;
    $("replayTable").innerHTML = traceHeadBody(result.steps, names);
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ------------------------------------------------------------- report file
  function downloadReport() {
    const report = state.lastReport;
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `fp16-overflow-report-${report.dataset.key}-bs${report.config.batch_size}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    toast("复现报告 JSON 已下载");
  }

  // ------------------------------------------------------------- render main
  function renderReport(report) {
    state.lastReport = report;
    $("welcomeCard").style.display = "none";
    $("resultArea").hidden = false;

    const banner = $("statusBanner");
    if (report.status === "overflow") {
      const f = report.failure;
      banner.className = "status-banner status-overflow";
      banner.innerHTML =
        `<div class="banner-icon">🚨</div><div style="min-width:0">` +
        `<h2>首次 float16 累加溢出已捕获 —— 训练停在最后一次成功更新</h2>` +
        `<p>样本集「${esc(report.dataset.name)}」· 批大小 ${report.config.batch_size} · ` +
        `第 ${f.batch_number} 批第 ${f.overflow_step} 步（样本 #${f.overflow_sample_id}）溢出；` +
        `最少复现组合为 <strong>#${f.minimal.primary.sample_ids.join("、#")}</strong>（${f.minimal.minimal_size} 条）。</p>` +
        `<div class="banner-meta">` +
        `<span class="badge badge-danger">fp16 累加器非有限</span>` +
        `<span class="badge badge-warn">批前 w/m 已保留</span>` +
        `<span class="badge badge-info">${f.minimal.search_space.all_nonempty_subsets} 子集穷举</span>` +
        `</div></div>`;
    } else {
      const first = report.loss_curve[0];
      const last = report.loss_curve[report.loss_curve.length - 1];
      const drop = report.initial_loss_full > 0
        ? ((1 - last.loss_full_after / report.initial_loss_full) * 100).toFixed(1) : "0";
      banner.className = "status-banner status-completed";
      banner.innerHTML =
        `<div class="banner-icon">✅</div><div style="min-width:0">` +
        `<h2>训练完成 —— 全部批次 float16 累加均有限</h2>` +
        `<p>样本集「${esc(report.dataset.name)}」· 批大小 ${report.config.batch_size} · ` +
        `执行 ${report.executed_batches}/${report.planned_batches} 批；全数据集 SSE ` +
        `${fmtLoss(report.initial_loss_full)} → ${fmtLoss(last.loss_full_after)}（下降 ${drop}%）。</p>` +
        `<div class="banner-meta"><span class="badge badge-ok">无溢出</span>` +
        `<span class="badge badge-ok">动量更新正常</span></div></div>`;
    }

    $("hintsBox").innerHTML = (report.hints || []).map((h, i) =>
      `<div class="hint-item ${report.status === "completed" && i === 0 ? "info" : ""}">${esc(h)}</div>`
    ).join("");

    const ds = state.datasetMap.get(report.dataset.key);
    if (ds) renderSampleTable(ds);
    renderLossChart(report);
    renderBatches(report, report.dataset.feature_names);
    renderFailure(report);

    $("resultArea").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function showError(msg) {
    const box = $("errorBox");
    box.hidden = false;
    box.textContent = msg;
    box.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  // ------------------------------------------------------------------ train
  function setLoading(loading) {
    $("trainBtn").disabled = loading;
    $("trainSpinner").hidden = !loading;
    $("trainBtnText").textContent = loading ? "训练中…" : "开始训练";
  }

  async function onTrain() {
    $("errorBox").hidden = true;
    const batchSize = Number($("batchSizeInput").value);
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 8) {
      showError("每批样本数必须是 1..8 的整数（最多 8 条）。");
      return;
    }
    const lr = Number($("lrInput").value);
    const mom = Number($("momentumInput").value);
    if (!Number.isFinite(lr) || lr <= 0 || lr > 10) { showError("学习率需在 (0, 10] 之间。"); return; }
    if (!Number.isFinite(mom) || mom < 0 || mom >= 1) { showError("动量需在 [0, 1) 之间。"); return; }

    const body = {
      dataset_key: $("datasetSelect").value,
      batch_size: batchSize,
      learning_rate: lr,
      momentum: mom,
    };
    setLoading(true);
    try {
      const report = await api("/api/train", { method: "POST", body: JSON.stringify(body) });
      renderReport(report);
    } catch (e) {
      showError("训练请求失败：\n" + e.message);
    } finally {
      setLoading(false);
    }
  }

  // ------------------------------------------------------------------ init
  function syncBatchFromRange() {
    $("batchSizeInput").value = $("batchSizeRange").value;
  }
  function syncRangeFromInput() {
    let v = Math.round(Number($("batchSizeInput").value));
    if (!Number.isInteger(v) || v < 1) v = 1;
    if (v > 8) v = 8;
    $("batchSizeInput").value = v;
    $("batchSizeRange").value = v;
  }

  async function init() {
    $("trainBtn").addEventListener("click", onTrain);
    $("loadFixtureBtn").addEventListener("click", () => {
      $("datasetSelect").value = "fp16_overflow_repro";
      $("batchSizeRange").value = 8;
      $("batchSizeInput").value = 8;
      $("lrInput").value = "0.00003";
      $("momentumInput").value = "0.9";
      onDatasetChange();
      toast("已载入溢出复现推荐配置：夹具 + 批大小 8");
    });

    $("batchSizeRange").addEventListener("input", syncBatchFromRange);
    $("batchSizeInput").addEventListener("input", syncRangeFromInput);
    $("datasetSelect").addEventListener("change", onDatasetChange);

    try {
      const data = await api("/api/datasets");
      state.datasets = data.datasets;
      state.datasetMap = new Map(state.datasets.map((d) => [d.key, d]));
      $("datasetSelect").innerHTML = state.datasets.map((d) =>
        `<option value="${esc(d.key)}">${esc(d.name)}${d.overflow_fixture ? " ★" : ""}</option>`
      ).join("");
      // 默认选中溢出复现夹具，批大小 8，打开页面即可一键复现。
      $("datasetSelect").value = "fp16_overflow_repro";
      onDatasetChange();
    } catch (e) {
      showError("无法加载内置样本集：" + e.message + "\n请确认后端服务已启动。");
    }
  }

  function onDatasetChange() {
    const ds = state.datasetMap.get($("datasetSelect").value);
    if (!ds) return;
    state.overview = ds;
    renderDatasetMeta(ds);
    renderSampleTable(ds);
    // 切换样本集时同步推荐批大小（两个内置集均为 8）。
    $("batchSizeRange").value = ds.suggested_batch_size;
    $("batchSizeInput").value = ds.suggested_batch_size;
  }

  document.addEventListener("DOMContentLoaded", init);
})();
