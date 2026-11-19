/* Dashboard for the diabetic retinopathy screening API. Plain JS + Chart.js, served by FastAPI. */
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NEG = "No_DR", POS = "DR";
const nice = (cls) => String(cls).replace("_", " ");
const COLORS = () => ({ [NEG]: css("--neg"), [POS]: css("--pos"), muted: css("--muted"),
  border: css("--border"), ok: css("--ok"), bad: css("--bad"), accent: css("--accent") });
const pct = (x, d = 1) => (x == null ? "–" : (x * 100).toFixed(d) + "%");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtTime = (ts) => new Date(ts * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const fmtDuration = (s) => {
  s = Math.floor(s); const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${h}h ${m}m` : h ? `${h}h ${m}m ${s % 60}s` : `${m}m ${s % 60}s`;
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* no body */ }
  if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  return body;
}

const charts = {};
function chart(id, config) {
  if (charts[id]) charts[id].destroy();
  const c = COLORS();
  Chart.defaults.color = c.muted;
  Chart.defaults.borderColor = c.border;
  Chart.defaults.font.family = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif";
  charts[id] = new Chart(document.getElementById(id), config);
  return charts[id];
}
const baseOpts = (extra = {}) => ({ responsive: true, maintainAspectRatio: false, animation: false,
  plugins: { legend: { labels: { boxWidth: 12, boxHeight: 12 } } }, ...extra });

/* ---------------- tabs ---------------- */
const loaders = {};
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === btn.dataset.tab));
  history.replaceState(null, "", "#" + btn.dataset.tab);
  loaders[btn.dataset.tab]?.();
}));

/* ---------------- uptime / health ---------------- */
const pings = [];
let health = null;
let healthAt = 0;

async function ping() {
  const t0 = performance.now();
  let ok = false;
  try {
    health = await api("/health", { cache: "no-store" });
    healthAt = Date.now();
    ok = health.status === "ok";
  } catch { health = null; }
  pings.push({ t: new Date(), ms: performance.now() - t0, ok });
  if (pings.length > 60) pings.shift();
  renderHealth();
}

function renderHealth() {
  const pill = $("#statusPill");
  pill.className = "status-pill " + (!health ? "down" : health.retraining ? "busy" : health.status === "ok" ? "up" : "busy");
  $("#statusText").textContent = !health ? "API unreachable" : health.retraining ? "Online · retraining" :
    health.status === "ok" ? "Online" : "Degraded";
  if (health) {
    $("#kpiStarted").textContent = "since " + new Date(health.started_at).toLocaleString();
    $("#kpiVersion").textContent = health.model_version ? "v" + health.model_version : "none";
    $("#kpiLoaded").textContent = health.model_loaded_at ? "loaded " + new Date(health.model_loaded_at).toLocaleTimeString() : "";
    const okCount = pings.filter((p) => p.ok).length;
    $("#healthFacts").innerHTML = `<span>Container <b>${esc(health.container)}</b></span>
      <span>Checks passed <b>${okCount}/${pings.length}</b> (${pct(okCount / pings.length, 0)})</span>
      <span>Requests <b>${health.requests_served}</b></span><span>Errors <b>${health.errors}</b></span>`;
  }
  const c = COLORS();
  if (!charts.pingChart) {
    chart("pingChart", { type: "bar", data: { labels: [], datasets: [{ data: [], backgroundColor: [] }] },
      options: baseOpts({ plugins: { legend: { display: false } },
        scales: { x: { ticks: { maxTicksLimit: 6 } }, y: { title: { display: true, text: "ms" }, beginAtZero: true } } }) });
  }
  const ch = charts.pingChart;
  ch.data.labels = pings.map((p) => p.t.toLocaleTimeString());
  ch.data.datasets[0].data = pings.map((p) => (p.ok ? Math.round(p.ms) : 0) || 1);
  ch.data.datasets[0].backgroundColor = pings.map((p) => (p.ok ? c.ok : c.bad));
  ch.update();
}

setInterval(() => {   // ticking uptime between pings
  if (health) $("#kpiUptime").textContent = fmtDuration(health.uptime_seconds + (Date.now() - healthAt) / 1000);
  else $("#kpiUptime").textContent = "down";
}, 1000);

/* ---------------- overview ---------------- */
async function loadOverview() {
  try {
    const [model, prod] = await Promise.all([api("/model"), api("/metrics/production")]);
    const cur = model.current;
    $("#kpiAcc").textContent = cur ? pct(cur.test_metrics.accuracy, 2) : "–";
    $("#kpiAuc").textContent = cur ? `ROC-AUC ${cur.test_metrics.roc_auc?.toFixed(4)} · F1 ${cur.test_metrics.f1.toFixed(4)}` : "";
    $("#versionsTable tbody").innerHTML = model.versions.map((v) => `<tr>
      <td>v${v.version}</td><td>${esc(v.kind)}</td><td>${new Date(v.created_at).toLocaleString()}</td>
      <td>${pct(v.test_metrics.accuracy, 2)}</td><td>${v.test_metrics.f1.toFixed(4)}</td><td>${v.test_metrics.roc_auc?.toFixed(4) ?? "–"}</td>
      <td>${v.version === model.current?.version ? '<span class="tag ok">serving</span>' : v.promoted ? '<span class="tag neutral">retired</span>' : '<span class="tag bad">rejected</span>'}</td></tr>`).join("");

    $("#kpiPreds").textContent = prod.window_predictions;
    $("#kpiLatency").textContent = prod.latency_ms.p50 != null ? `p50 ${prod.latency_ms.p50} ms · p95 ${prod.latency_ms.p95} ms` : "no traffic yet";
    $("#kpiLive").textContent = prod.feedback.accuracy != null ? pct(prod.feedback.accuracy) : "–";
    $("#kpiLiveN").textContent = `${prod.feedback.correct}/${prod.feedback.n} confirmed labels correct`;

    const now = Math.floor(Date.now() / 60000) * 60, labels = [], counts = [];
    const byTs = Object.fromEntries(prod.per_minute.map((p) => [p.ts, p.count]));
    for (let t = now - 59 * 60; t <= now; t += 60) { labels.push(new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })); counts.push(byTs[t] || 0); }
    chart("trafficChart", { type: "bar", data: { labels, datasets: [{ data: counts, backgroundColor: COLORS().accent }] },
      options: baseOpts({ plugins: { legend: { display: false } }, scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { beginAtZero: true, title: { display: true, text: "per min" } } } }) });
    $("#trafficFacts").innerHTML = `<span>Total <b>${prod.total_predictions}</b></span>
      <span>DR <b>${prod.label_counts[POS]}</b></span><span>No DR <b>${prod.label_counts[NEG]}</b></span>
      ${Object.entries(prod.by_container).map(([k, v]) => `<span>${esc(k)} <b>${v}</b></span>`).join("")}`;

    $("#recentTable tbody").innerHTML = prod.recent.map((r) => `<tr><td>${fmtTime(r.ts)}</td><td>${esc(r.filename)}</td>
      <td><span class="tag ${r.label}">${nice(r.label)}</span></td><td>${r.prob_positive.toFixed(3)}</td><td>${r.latency_ms?.toFixed(1)} ms</td>
      <td>${esc(r.container)}</td><td>${r.true_label ? `<span class="tag ${r.true_label === r.label ? "ok" : "bad"}">${nice(r.true_label)}</span>` : "–"}</td></tr>`).join("")
      || `<tr><td colspan="7" class="muted">No predictions yet.</td></tr>`;
  } catch (e) { console.error(e); }
}
loaders.overview = loadOverview;

/* ---------------- predict ---------------- */
let lastPrediction = null;
function bindDrop(zone, input, onFiles) {
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("over"); onFiles(e.dataTransfer.files); });
  input.addEventListener("change", () => onFiles(input.files));
}

async function predictBlob(blob, name) {
  $("#previewImg").src = URL.createObjectURL(blob);
  $("#previewImg").hidden = false;
  $("#dropText").innerHTML = `${esc(name)}<br><small>drop another image to replace it</small>`;
  const fd = new FormData();
  fd.append("file", blob, name);
  $("#resultEmpty").textContent = "Predicting…";
  $("#resultEmpty").hidden = false;
  $("#result").hidden = true;
  try {
    const r = await api("/predict", { method: "POST", body: fd });
    lastPrediction = r;
    $("#resultEmpty").hidden = true;
    $("#result").hidden = false;
    const color = r.label === POS ? "var(--pos)" : "var(--neg)";
    $("#verdict").innerHTML = `<span style="color:${color}">${r.label === POS ? "Diabetic retinopathy" : "No DR"}</span><small>${pct(r.confidence)} confidence</small>`;
    $("#referral").className = "referral " + r.label;
    $("#referral").textContent = r.referral;
    $("#barU").style.width = pct(r.probabilities[NEG]);
    $("#barP").style.width = pct(r.probabilities[POS]);
    $("#pU").textContent = pct(r.probabilities[NEG]);
    $("#pP").textContent = pct(r.probabilities[POS]);
    $("#resultFacts").innerHTML = `<span>Model <b>v${r.model_version}</b></span><span>Inference <b>${r.inference_ms} ms</b></span>
      <span>Container <b>${esc(r.container)}</b></span><span>ID <b>${r.prediction_id}</b></span>`;
    $("#fbMsg").textContent = "";
  } catch (e) {
    $("#resultEmpty").textContent = "Error: " + e.message;
  }
}

bindDrop($("#dropZone"), $("#predictFile"), (files) => files[0] && predictBlob(files[0], files[0].name));

async function loadSamples() {
  if ($("#samples").childElementCount) return;
  try {
    const list = await api("/samples");
    $("#samples").innerHTML = list.map((s) => `<button title="${nice(s.label)} (true label)" data-url="${s.url}"><img src="${s.url}" alt="${nice(s.label)} sample" loading="lazy"></button>`).join("");
    $("#samples").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
      const blob = await (await fetch(b.dataset.url)).blob();
      predictBlob(blob, b.dataset.url.split("/").pop());
    }));
  } catch (e) { console.error(e); }
}
loaders.predict = loadSamples;

document.querySelectorAll("[data-fb]").forEach((b) => b.addEventListener("click", async () => {
  if (!lastPrediction) return;
  try {
    const r = await api(`/predict/${lastPrediction.prediction_id}/feedback`, { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ true_label: b.dataset.fb }) });
    $("#fbMsg").textContent = `Saved${b.dataset.fb === lastPrediction.label ? " ✓ model was right" : " — model was wrong"}${r.retrain_triggered ? " · drift trigger started retraining" : ""}.`;
  } catch (e) { $("#fbMsg").textContent = e.message; }
}));

/* ---------------- insights ---------------- */
function histChart(id, dist, xLabel, fmt = (v) => v) {
  const c = COLORS();
  const labels = dist.bins.slice(0, -1).map((b, i) => fmt((b + dist.bins[i + 1]) / 2));
  const datasets = Object.entries(dist.counts).map(([cls, counts]) => {
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    return { label: `${nice(cls)} (median ${fmt(dist.median[cls])})`, data: counts.map((v) => (100 * v) / total),
      backgroundColor: c[cls] + "99", borderColor: c[cls], borderWidth: 1, barPercentage: 1, categoryPercentage: 1 };
  });
  chart(id, { type: "bar", data: { labels, datasets },
    options: baseOpts({ scales: { x: { stacked: false, title: { display: true, text: xLabel }, ticks: { maxTicksLimit: 10 } },
      y: { title: { display: true, text: "% of class" } } } }) });
}

function gradeLine(id, s, key, yLabel, fmt) {
  const c = COLORS();
  chart(id, { type: "bar", data: { labels: s.grade_names,
    datasets: [{ label: `median ${yLabel} by grade`, data: s.by_grade[key],
      backgroundColor: s.grade_names.map((_, g) => (g === 0 ? c[NEG] : c[POS]) + "cc") }] },
    options: baseOpts({ plugins: { legend: { display: false }, tooltip: { callbacks: { label: (ctx) => fmt(ctx.raw) } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: yLabel }, ticks: { callback: (v) => fmt(v) } } } }) });
}

async function loadInsights() {
  try {
    const s = await api("/stats");
    const c = COLORS();
    const splits = Object.keys(s.counts);
    chart("countChart", { type: "bar", data: { labels: splits,
      datasets: s.class_names.map((cls) => ({ label: nice(cls), data: splits.map((sp) => s.counts[sp][cls]), backgroundColor: c[cls] })) },
      options: baseOpts({ scales: { y: { title: { display: true, text: "photos" } } } }) });
    chart("gradeChart", { type: "bar", data: { labels: s.grade_names,
      datasets: [{ label: "training photos per grade", data: s.grade_counts,
        backgroundColor: s.grade_names.map((_, g) => (g === 0 ? c[NEG] : c[POS])) }] },
      options: baseOpts({ plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: "training photos" } } } }) });
    const pctFmt = (v) => (v * 100).toFixed(2) + "%";
    histChart("lesionChart", s.distributions.bright_lesion, "bright-lesion share of retina pixels", pctFmt);
    gradeLine("lesionGradeChart", s, "lesion_present", "photos with lesions", (v) => Math.round(v * 100) + "%");
    histChart("greenChart", s.distributions.mean_g, "mean green intensity", (v) => Math.round(v));
    chart("channelChart", { type: "bar", data: { labels: ["Red", "Green", "Blue"],
      datasets: s.class_names.map((cls) => ({ label: nice(cls), data: ["r", "g", "b"].map((k) => s.channel_means[cls][k]), backgroundColor: c[cls] })) },
      options: baseOpts({ scales: { y: { beginAtZero: true, title: { display: true, text: "mean intensity (0-255)" } } } }) });
    histChart("fovChart", s.distributions.fov_width, "retina width / frame width", (v) => v.toFixed(2));
    histChart("sharpChart", s.distributions.sharpness, "sharpness (edge variance)", (v) => Math.round(v));

    const wrap = $("#meanImages");
    wrap.innerHTML = "";
    s.class_names.forEach((cls) => {
      const px = s.mean_images[cls];
      if (!px.length) return;
      const h = px.length, w = px[0].length;
      const cv = Object.assign(document.createElement("canvas"), { width: w, height: h });
      const ctx = cv.getContext("2d"), img = ctx.createImageData(w, h);
      px.flat().forEach((rgb, i) => { img.data.set([...rgb, 255], i * 4); });
      ctx.putImageData(img, 0, 0);
      const fig = document.createElement("figure");
      fig.append(cv, Object.assign(document.createElement("figcaption"), { textContent: `Mean ${nice(cls)}` }));
      wrap.append(fig);
    });
    $("#statsMeta").textContent = `Features from ${s.sample_per_class} random training photos per class · generated ${new Date(s.generated_at).toLocaleString()}`;
  } catch (e) { console.error(e); }
}
loaders.insights = loadInsights;

/* ---------------- upload & retrain ---------------- */
let bulkFiles = [];
bindDrop($("#bulkDrop"), $("#bulkFiles"), (files) => {
  bulkFiles = [...files];
  const zips = bulkFiles.filter((f) => f.name.toLowerCase().endsWith(".zip")).length;
  $("#bulkText").innerHTML = `${bulkFiles.length} file(s) selected${zips ? ` (${zips} zip)` : ""}<br><small>click to change</small>`;
});

$("#uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = $("#uploadMsg");
  if (!bulkFiles.length) { msg.className = "msg error"; msg.textContent = "Choose files first."; return; }
  const fd = new FormData();
  bulkFiles.forEach((f) => fd.append("files", f, f.name));
  if ($("#bulkLabel").value) fd.append("label", $("#bulkLabel").value);
  $("#uploadBtn").disabled = true;
  msg.className = "msg"; msg.textContent = "Uploading…";
  try {
    const r = await api("/upload", { method: "POST", body: fd });
    msg.textContent = `Saved ${r.saved[POS]} DR + ${r.saved[NEG]} No DR` +
      (r.skipped_count ? ` · skipped ${r.skipped_count} (not an image / no label)` : "") +
      (r.retrain_triggered ? " · threshold reached: automatic retraining started" : "");
    bulkFiles = []; $("#bulkFiles").value = ""; $("#bulkText").innerHTML = "Drop images / zip here or <u>browse</u>";
    loadRetrain();
  } catch (err) { msg.className = "msg error"; msg.textContent = err.message; }
  $("#uploadBtn").disabled = false;
});

$("#retrainBtn").addEventListener("click", async () => {
  $("#retrainBtn").disabled = true;
  try { await api("/retrain", { method: "POST" }); } catch (e) { alert(e.message); }
  loadRetrain();
});

let retrainTimer = null;
async function loadRetrain() {
  try {
    const [st, hist] = await Promise.all([api("/retrain/status"), api("/retrain/history")]);
    const p = st.pending, thr = (await api("/uploads")).auto_retrain_threshold;
    $("#pendingTotal").textContent = p.total;
    $("#pendingSplit").textContent = `${p[POS]} DR · ${p[NEG]} No DR`;
    $("#thresholdBar").style.width = Math.min(100, (100 * p.total) / thr) + "%";
    $("#thresholdText").textContent = `Automatic retraining starts at ${thr} waiting images (${Math.max(0, thr - p.total)} to go).`;
    const running = st.state === "running";
    $("#retrainBtn").disabled = running || p.total === 0;
    $("#retrainBtn").textContent = running ? "Retraining…" : "Retrain model now";
    if (st.state && st.state !== "idle") {
      $("#retrainStatus").hidden = false;
      $("#rsState").textContent = { running: "Running", completed: "Completed", failed: "Failed" }[st.state] || st.state;
      $("#rsTrigger").textContent = st.trigger || "";
      $("#rsBar").style.width = ((st.progress || 0) * 100) + "%";
      let m = st.message || "";
      if (st.state === "completed" && st.result) {
        const r = st.result;
        m = `${r.promoted ? "Promoted" : "Rejected"} v${r.version}: accuracy ${pct(r.baseline.accuracy, 2)} → ${pct(r.candidate.accuracy, 2)} in ${r.seconds}s`;
      }
      $("#rsMsg").textContent = m;
    }
    $("#retrainTable tbody").innerHTML = hist.map((h) => { const r = h.result; return `<tr><td>${fmtTime(h.ts)}</td>
      <td>${esc(h.trigger)}</td><td>${r.new_images}</td><td>${pct(r.baseline.accuracy, 2)} → ${pct(r.candidate.accuracy, 2)}</td>
      <td>${r.baseline.f1.toFixed(4)} → ${r.candidate.f1.toFixed(4)}</td><td>v${r.version}</td>
      <td><span class="tag ${r.promoted ? "ok" : "bad"}">${r.promoted ? "promoted" : "rejected"}</span></td><td>${r.seconds}s</td></tr>`; }).join("")
      || `<tr><td colspan="8" class="muted">No retraining runs yet.</td></tr>`;
    clearTimeout(retrainTimer);
    if (running) retrainTimer = setTimeout(loadRetrain, 2000);
  } catch (e) { console.error(e); }
}
loaders.retrain = loadRetrain;

/* ---------------- evaluate ---------------- */
function renderCM(cm) {
  const [[tn, fp], [fn, tp]] = cm, n = tn + fp + fn + tp, c = COLORS();
  const cell = (v, good) => `<div class="cell" style="background:color-mix(in srgb, ${good ? c.ok : c.bad} ${Math.round(12 + 70 * v / n)}%, transparent)">${v}<small>${pct(v / n)}</small></div>`;
  $("#cm").className = "cm";
  $("#cm").innerHTML = `<div></div><div class="head">pred No DR</div><div class="head">pred DR</div>
    <div class="head">true No DR</div>${cell(tn, true)}${cell(fp, false)}
    <div class="head">true DR</div>${cell(fn, false)}${cell(tp, true)}`;
}

$("#evalBtn").addEventListener("click", async () => {
  const btn = $("#evalBtn"), msg = $("#evalMsg");
  btn.disabled = true; msg.className = "msg"; msg.textContent = "Evaluating…";
  try {
    const r = await api(`/evaluate?samples=${$("#evalN").value}`, { method: "POST" });
    const m = r.metrics;
    msg.textContent = `Model v${r.model_version} · ${m.n} test images · ${m.seconds}s`;
    $("#evalMetrics").innerHTML = [["Accuracy", m.accuracy], ["Precision", m.precision], ["Recall", m.recall], ["Specificity", m.specificity],
      ["F1", m.f1], ["ROC-AUC", m.roc_auc]].map(([k, v]) => `<div class="metric"><span>${k}</span><b>${k === "ROC-AUC" ? v.toFixed(4) : pct(v, 2)}</b></div>`).join("")
      + `<div class="metric"><span>Log loss</span><b>${m.log_loss.toFixed(4)}</b></div>`;
    renderCM(m.confusion_matrix);
    loadEvalHistory();
  } catch (e) { msg.className = "msg error"; msg.textContent = e.message; }
  btn.disabled = false;
});

async function loadEvalHistory() {
  try {
    const hist = await api("/evaluate/history");
    $("#evalTable tbody").innerHTML = hist.map((h) => `<tr><td>${fmtTime(h.ts)}</td><td>v${h.model_version}</td><td>${esc(h.source)}</td>
      <td>${pct(h.metrics.accuracy, 2)}</td><td>${pct(h.metrics.precision, 2)}</td><td>${pct(h.metrics.recall, 2)}</td>
      <td>${h.metrics.f1.toFixed(4)}</td><td>${h.metrics.roc_auc?.toFixed(4) ?? "–"}</td></tr>`).join("")
      || `<tr><td colspan="8" class="muted">No evaluations yet.</td></tr>`;
    const rows = [...hist].reverse(), c = COLORS();
    chart("evalChart", { type: "line", data: { labels: rows.map((h) => `${fmtTime(h.ts)} · v${h.model_version}`),
      datasets: [["accuracy", c.accent], ["f1", c[POS]], ["recall", c[NEG]]].map(([k, col]) => ({
        label: k, data: rows.map((h) => h.metrics[k]), borderColor: col, backgroundColor: col, tension: .2 })) },
      options: baseOpts({ scales: { x: { ticks: { display: false } }, y: { suggestedMin: 0.8, suggestedMax: 1 } } }) });
  } catch (e) { console.error(e); }
}
loaders.evaluate = loadEvalHistory;

/* ---------------- boot ---------------- */
ping();
setInterval(ping, 5000);
setInterval(() => { if ($("#overview").classList.contains("active")) loadOverview(); }, 10000);
const start = location.hash.slice(1);
const startTab = document.querySelector(`.tab[data-tab="${start}"]`);
if (startTab) startTab.click(); else loadOverview();
window.addEventListener("hashchange", () => {
  const t = document.querySelector(`.tab[data-tab="${location.hash.slice(1)}"]`);
  if (t && !t.classList.contains("active")) t.click();
});
loadSamples();
