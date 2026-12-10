/* SONAR web UI — vanilla JS, no build step, works offline. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pretty = (s) => String(s ?? "").replace(/_/g, " ");
const pct = (v, d = 1) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
const fix = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));

const state = { status: null, models: [], items: [], selected: -1, filter: "all", runs: [], runSel: null };

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = "toast"), 3200);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `Request failed (${r.status})`);
  return body;
}

/* ------------------------------------------------------------------ routing */
const pages = ["analyze", "results", "dataset", "setup"];
const loaders = { results: loadResults, dataset: loadDataset, setup: renderSetup };
function route() {
  const page = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : "analyze";
  $$(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + page));
  $$(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  loaders[page]?.();
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------------ status */
async function loadStatus() {
  try {
    [state.status, state.models] = await Promise.all([api("/api/status"), api("/api/models")]);
  } catch (e) {
    toast("Can't reach the SONAR server: " + e.message, true);
    return;
  }
  const s = state.status;
  $("#dotModel").className = "dot " + (state.models.length ? "ok" : "warn");
  $("#ssModel").textContent = state.models.length ? `${state.models.length} model${state.models.length > 1 ? "s" : ""} ready` : "No trained model";
  $("#dotData").className = "dot " + (s.data_present ? "ok" : "warn");
  $("#ssData").textContent = s.data_present ? "Dataset found" : "Dataset not added";
  $("#dataDirLabel").textContent = s.data_dir + "/";

  const sel = $("#modelSelect");
  sel.innerHTML = state.models.length
    ? state.models.map((m) => `<option value="${esc(m.id)}">${esc(m.run_name)} · ${m.n_classes} organs${m.val_macro_f1 != null ? " · val F1 " + fix(m.val_macro_f1, 2) : ""}</option>`).join("")
    : `<option>No models found</option>`;
  sel.disabled = !state.models.length;
  $("#noModel").classList.toggle("hidden", !!state.models.length);
  $("#analyzeArea").classList.toggle("hidden", !state.models.length);
}

/* ------------------------------------------------------------------ analyze */
const fileInput = $("#fileInput");
const dz = $("#dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
// allow dropping onto the viewer too
$("#viewer").addEventListener("dragover", (e) => e.preventDefault());
$("#viewer").addEventListener("drop", (e) => { e.preventDefault(); addFiles(e.dataTransfer.files); });
fileInput.addEventListener("change", () => { addFiles(fileInput.files); fileInput.value = ""; });
$("#addMore").addEventListener("click", () => fileInput.click());

$("#threshold").addEventListener("input", (e) => {
  const t = +e.target.value;
  $("#thrVal").textContent = t.toFixed(2);
  state.items.forEach((it) => it.pred && (it.pred.uncertain = it.pred.confidence < t));
  renderSelected();
  renderBatch();
});
$("#modelSelect").addEventListener("change", () => {
  if (!state.items.length) return;
  state.items.forEach((it) => { it.pred = null; it.error = null; });
  runPredictions(state.items);
});

function addFiles(list) {
  const ok = /\.(png|jpe?g|bmp|tiff?)$/i;
  const files = [...list].filter((f) => ok.test(f.name));
  if (!files.length) return toast("Those files aren't images SONAR can read.", true);
  if (!state.models.length) return toast("Add a trained model first (see Setup).", true);
  const fresh = files.map((f) => ({ file: f, url: URL.createObjectURL(f), pred: null, error: null }));
  state.items.push(...fresh);
  if (state.selected < 0) state.selected = 0;
  else state.selected = state.items.length - fresh.length;
  $("#dropzone").classList.add("hidden");
  $("#viewer").classList.remove("hidden");
  renderSelected();
  renderBatch();
  runPredictions(fresh);
}

async function runPredictions(items) {
  const model = $("#modelSelect").value;
  const threshold = $("#threshold").value;
  renderSelected(); renderBatch();
  // send in small chunks so the first results show up quickly
  for (let i = 0; i < items.length; i += 8) {
    const chunk = items.slice(i, i + 8);
    const fd = new FormData();
    fd.append("model", model);
    fd.append("threshold", threshold);
    chunk.forEach((it) => fd.append("images", it.file, it.file.name));
    try {
      const res = await api("/api/predict", { method: "POST", body: fd });
      res.predictions.forEach((p, j) => {
        if (p.error) chunk[j].error = p.error; else chunk[j].pred = p;
      });
    } catch (e) {
      chunk.forEach((it) => (it.error = e.message));
      toast(e.message, true);
    }
    renderSelected(); renderBatch();
  }
}

function ring(conf, uncertain) {
  const r = 44, c = 2 * Math.PI * r;
  const color = uncertain ? "var(--warn)" : "var(--accent)";
  return `<div class="ring">
    <svg viewBox="0 0 104 104"><circle class="track" cx="52" cy="52" r="${r}"/>
    <circle class="arc" cx="52" cy="52" r="${r}" stroke="${color}" stroke-dasharray="${c}" stroke-dashoffset="${c}" data-off="${c * (1 - conf)}"/></svg>
    <div class="ring-label"><div><div class="pct">${Math.round(conf * 100)}%</div><small>confidence</small></div></div></div>`;
}

function renderSelected() {
  const it = state.items[state.selected];
  const card = $("#resultCard");
  if (!it) {
    $("#dropzone").classList.remove("hidden");
    $("#viewer").classList.add("hidden");
    card.innerHTML = `<div class="result-placeholder"><div class="pulse"></div><p>Your prediction will appear here.</p></div>`;
    return;
  }
  const img = $("#viewerImg");
  if (img.dataset.src !== it.url) { img.src = it.url; img.dataset.src = it.url; }
  $("#viewerName").textContent = it.file.name;

  if (it.error) {
    card.innerHTML = `<div class="result-placeholder"><p style="color:var(--bad)">Couldn't analyze this image.</p><p class="muted">${esc(it.error)}</p></div>`;
    return;
  }
  if (!it.pred) {
    card.innerHTML = `<div class="result-placeholder"><span class="spinner"></span><p>Analyzing…</p></div>`;
    return;
  }
  const p = it.pred;
  const top = p.ranked.slice(0, 5);
  const model = state.models.find((m) => m.id === $("#modelSelect").value);
  card.innerHTML = `
    <div class="verdict">
      ${ring(p.confidence, p.uncertain)}
      <div class="verdict-text">
        <div class="eyebrow">Predicted organ</div>
        <div class="organ">${esc(pretty(p.organ))}</div>
        ${p.uncertain
          ? `<span class="badge warn">Uncertain · needs review</span>`
          : `<span class="badge ok">Confident</span>`}
      </div>
    </div>
    <div class="ranked">
      <h4>Top ${top.length} candidates</h4>
      ${top.map((r, i) => `
        <div class="rank-row ${i === 0 ? "top" : ""}">
          <span class="lbl">${esc(pretty(r.label))}</span><span class="val">${pct(r.p)}</span>
          <div class="bar"><i style="width:0" data-w="${(r.p * 100).toFixed(1)}%"></i></div>
        </div>`).join("")}
    </div>
    ${p.uncertain ? `<div class="note">Top choice is below your ${(+$("#threshold").value).toFixed(2)} threshold. Check the runner-up organs and confirm by eye.</div>` : ""}
    <div class="meta-row">
      <span>Model · ${esc(model?.run_name || "")}</span>
      <span>${p.ms} ms</span>
      <span>${p.ranked.length} organ classes</span>
    </div>`;
  requestAnimationFrame(() => {
    $$(".arc", card).forEach((a) => (a.style.strokeDashoffset = a.dataset.off));
    $$(".bar i", card).forEach((b) => (b.style.width = b.dataset.w));
  });
}

function renderBatch() {
  const n = state.items.length;
  $("#batch").classList.toggle("hidden", n < 2);
  if (n < 2) return;
  const done = state.items.filter((i) => i.pred);
  const unc = done.filter((i) => i.pred.uncertain).length;
  $("#batchSummary").textContent = `${done.length}/${n} analyzed · ${unc} need${unc === 1 ? "s" : ""} review`;
  $("#batchStrip").innerHTML = state.items.map((it, idx) => {
    if (state.filter === "uncertain" && !(it.pred && it.pred.uncertain)) return "";
    const cls = ["thumb", idx === state.selected ? "sel" : "", it.pred?.uncertain ? "uncertain" : "", !it.pred ? "loading" : ""].join(" ");
    const org = it.error ? "Error" : it.pred ? pretty(it.pred.organ) : "Analyzing…";
    const conf = it.pred ? `<span class="num">${Math.round(it.pred.confidence * 100)}%</span>` : "";
    return `<div class="${cls}" data-i="${idx}"><img src="${it.url}" alt=""><div class="t-body"><div class="t-org"><span>${esc(org)}</span>${conf}</div><div class="t-name">${esc(it.file.name)}</div></div></div>`;
  }).join("");
}

$("#batchStrip").addEventListener("click", (e) => {
  const t = e.target.closest(".thumb");
  if (!t) return;
  state.selected = +t.dataset.i;
  renderSelected(); renderBatch();
  window.scrollTo({ top: 0, behavior: "smooth" });
});
$("#batchFilter").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  state.filter = b.dataset.f;
  $$("#batchFilter button").forEach((x) => x.classList.toggle("on", x === b));
  renderBatch();
});
$("#clearBatch").addEventListener("click", clearAll);
function clearAll() {
  state.items.forEach((i) => URL.revokeObjectURL(i.url));
  state.items = []; state.selected = -1;
  renderSelected(); renderBatch();
}
$("#exportCsv").addEventListener("click", () => {
  const rows = [["filename", "predicted_organ", "confidence", "needs_review", "second_choice", "second_conf"]];
  state.items.forEach((it) => {
    if (!it.pred) return;
    const p = it.pred, s = p.ranked[1] || {};
    rows.push([it.file.name, p.organ, p.confidence.toFixed(4), p.uncertain ? "yes" : "no", s.label || "", s.p != null ? s.p.toFixed(4) : ""]);
  });
  const csv = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "sonar_predictions.csv";
  a.click();
});

// viewer adjustments (display only, never sent to the model)
function applyFilter() {
  $("#viewerImg").style.filter = `brightness(${$("#vBright").value}%) contrast(${$("#vContrast").value}%)`;
}
$("#vBright").addEventListener("input", applyFilter);
$("#vContrast").addEventListener("input", applyFilter);
$("#vReset").addEventListener("click", () => { $("#vBright").value = 100; $("#vContrast").value = 100; applyFilter(); });

document.addEventListener("keydown", (e) => {
  if (!$("#page-analyze").classList.contains("active") || state.items.length < 2) return;
  if (e.target.matches("input, select")) return;
  if (e.key === "ArrowRight") state.selected = Math.min(state.items.length - 1, state.selected + 1);
  else if (e.key === "ArrowLeft") state.selected = Math.max(0, state.selected - 1);
  else return;
  renderSelected(); renderBatch();
});

/* ------------------------------------------------------------------ results */
function emptyBlock(title, text, cmd) {
  return `<div class="empty"><div class="empty-icon"><svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg></div>
    <h2>${title}</h2><p>${text}</p>${cmd ? `<pre style="max-width:560px;margin:0 auto;text-align:left">${esc(cmd)}</pre>` : ""}</div>`;
}

async function loadResults() {
  const body = $("#resultsBody");
  body.innerHTML = `<div class="card"><span class="spinner"></span></div>`;
  try { state.runs = await api("/api/results"); } catch (e) { body.innerHTML = emptyBlock("Couldn't load results", esc(e.message)); return; }
  const runs = state.runs;
  if (!runs.length) {
    body.innerHTML = emptyBlock("No evaluated runs yet", "Once you train and evaluate on Kaggle, copy the <code>results/</code> folder into this project and every run shows up here.",
      "python -m bd_usbench.scripts.evaluate --track a \\\n  --config bd_usbench/configs/track_a_dinov2_linear.yaml");
    return;
  }
  const best = runs[0];
  const bestAcc = runs.reduce((a, b) => ((b.accuracy ?? 0) > (a.accuracy ?? 0) ? b : a));
  const timed = runs.filter((r) => typeof r.latency_ms === "number");
  const fastest = timed.length ? timed.reduce((a, b) => (b.latency_ms < a.latency_ms ? b : a)) : null;
  const tracks = [...new Set(runs.map((r) => r.track))].sort();

  body.innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="k-label">Best macro-F1</div><div class="k-val">${fix(best.macro_f1)}</div><div class="k-sub">${esc(best.run_name)}</div></div>
      <div class="kpi"><div class="k-label">Best accuracy</div><div class="k-val">${pct(bestAcc.accuracy)}</div><div class="k-sub">${esc(bestAcc.run_name)}</div></div>
      <div class="kpi"><div class="k-label">Fastest</div><div class="k-val">${fastest ? fix(fastest.latency_ms, 1) + "<small style='font-size:13px;color:var(--muted)'> ms</small>" : "—"}</div><div class="k-sub">${fastest ? esc(fastest.run_name) + " · per image" : ""}</div></div>
      <div class="kpi"><div class="k-label">Runs evaluated</div><div class="k-val">${runs.length}</div><div class="k-sub">Tracks ${tracks.join(", ")}</div></div>
    </div>
    <div class="card">
      <h3>Leaderboard</h3><p class="sub">Click a run to see per-organ scores, confusion matrix and its mistakes.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>#</th><th>Run</th><th>Track</th><th>Split · domain</th><th>Macro-F1</th><th>95% CI</th><th>Accuracy</th><th>ECE ↓</th><th>ms / img</th><th>n</th></tr></thead>
        <tbody>${runs.map((r, i) => `
          <tr data-i="${i}">
            <td class="rank">${i + 1}</td>
            <td><b>${esc(r.run_name)}</b></td>
            <td><span class="trk ${esc(r.track)}">${esc(r.track)}</span></td>
            <td class="muted">${esc(r.split)} · ${esc(r.domain)}</td>
            <td><div class="inline-bar"><span class="num">${fix(r.macro_f1)}</span><div class="bar"><i style="width:${(r.macro_f1 || 0) * 100}%"></i></div></div></td>
            <td class="num muted">${r.macro_f1_ci95 ? fix(r.macro_f1_ci95[0], 2) + "–" + fix(r.macro_f1_ci95[1], 2) : "—"}</td>
            <td class="num">${pct(r.accuracy)}</td>
            <td class="num">${r.ece == null ? "n/a" : fix(r.ece)}</td>
            <td class="num">${typeof r.latency_ms === "number" ? fix(r.latency_ms, 1) : "—"}</td>
            <td class="num muted">${r.n_samples ?? "—"}${r.n_unparsed ? ` <span title="unparsed VLM answers" style="color:var(--warn)">(${r.n_unparsed}?)</span>` : ""}</td>
          </tr>`).join("")}</tbody>
      </table></div>
    </div>
    <div id="runDetail"></div>`;
  $$("#resultsBody tbody tr").forEach((tr) => tr.addEventListener("click", () => showRun(+tr.dataset.i)));
  showRun(0);
}

async function showRun(i) {
  const r = state.runs[i];
  $$("#resultsBody tbody tr").forEach((tr) => tr.classList.toggle("sel", +tr.dataset.i === i));
  const pc = Object.entries(r.per_class || {}).filter(([, v]) => v.support > 0).sort((a, b) => b[1].f1 - a[1].f1);
  const weakCut = 0.6;
  const det = $("#runDetail");
  det.innerHTML = `
    <div class="grid-2">
      <div class="card">
        <h3>Per-organ F1 · ${esc(r.run_name)}</h3>
        <p class="sub">Organs under ${weakCut} F1 are highlighted. These are where the model needs more data or work.</p>
        <div class="hbars">${pc.map(([k, v]) => `
          <div class="hbar ${v.f1 < weakCut ? "weak" : ""}" title="precision ${fix(v.precision, 2)} · recall ${fix(v.recall, 2)} · ${v.support} test images">
            <span class="lbl">${esc(pretty(k))}</span><div class="bar"><i style="width:${v.f1 * 100}%"></i></div><span class="val">${fix(v.f1, 2)}</span>
          </div>`).join("") || `<p class="muted">No per-class scores in this run.</p>`}
        </div>
      </div>
      <div class="card">
        <h3>Confusion matrix</h3><p class="sub">Rows are the true organ, columns the prediction. A strong diagonal is good.</p>
        ${r.images.confusion ? `<img class="plot-img" src="/files/${esc(r.images.confusion)}" alt="Confusion matrix">` : `<p class="muted">Not available.</p>`}
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>Calibration</h3><p class="sub">Does "80% confident" really mean right 80% of the time? Closer to the diagonal is better. ECE ${r.ece == null ? "n/a" : fix(r.ece)}.</p>
        ${r.images.reliability ? `<img class="plot-img" src="/files/${esc(r.images.reliability)}" alt="Reliability diagram">` : `<p class="muted">Not available for generative VLMs (no probabilities).</p>`}
      </div>
      <div class="card" id="mistakes"><h3>Mistakes</h3><p class="sub"><span class="spinner"></span></p></div>
    </div>`;
  if (!r.has_predictions) { $("#mistakes").innerHTML = `<h3>Mistakes</h3><p class="muted">No predictions.csv for this run.</p>`; return; }
  try {
    const m = await api("/api/results/predictions?run=" + encodeURIComponent(r.id));
    const pairs = {};
    m.mistakes.forEach((x) => { const k = `${x.true_label} → ${x.pred_label || "unparsed"}`; pairs[k] = (pairs[k] || 0) + 1; });
    const top = Object.entries(pairs).sort((a, b) => b[1] - a[1]).slice(0, 8);
    $("#mistakes").innerHTML = `<h3>Mistakes</h3>
      <p class="sub">${m.n_wrong} of ${m.n} test images wrong. Most common mix-ups:</p>
      ${top.length ? `<table><thead><tr><th>True → predicted</th><th style="text-align:right">Count</th></tr></thead><tbody>
        ${top.map(([k, v]) => `<tr style="cursor:default"><td style="text-transform:capitalize">${esc(pretty(k))}</td><td class="num" style="text-align:right">${v}</td></tr>`).join("")}
      </tbody></table>` : `<p class="muted">No mistakes. Suspiciously perfect, so double-check the split.</p>`}`;
  } catch { $("#mistakes").innerHTML = `<h3>Mistakes</h3><p class="muted">Couldn't read predictions.csv.</p>`; }
}

/* ------------------------------------------------------------------ dataset */
async function loadDataset() {
  const body = $("#datasetBody");
  body.innerHTML = `<div class="card"><span class="spinner"></span></div>`;
  let d;
  try { d = await api("/api/dataset"); } catch (e) { body.innerHTML = emptyBlock("Couldn't read the dataset", esc(e.message)); return; }
  if (!d.present) {
    body.innerHTML = emptyBlock("Dataset not added yet",
      `The ultrasound images are in a private Kaggle dataset. Once you have access, put them in <code>${esc(d.data_dir)}/</code> like this:`,
      `${d.data_dir}/\n  metadata.csv\n  images/\n    <filename>.png ...`);
    return;
  }
  const splitTotal = (d.splits.train || 0) + (d.splits.val || 0) + (d.splits.test || 0) || 1;
  const maxTotal = Math.max(...d.classes.map((c) => c.total), 1);
  const col = { train: "var(--accent)", val: "var(--track-b)", test: "var(--track-c)" };
  const chips = (obj) => Object.entries(obj).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<span class="chip">${esc(pretty(k))}<b>${v}</b></span>`).join("");

  const alerts = [];
  if (d.patient_leaks.length) alerts.push(`<div class="alert bad"><div><b>${d.patient_leaks.length} patient(s) appear in more than one split.</b> This leaks information and inflates scores. Examples: ${d.patient_leaks.slice(0, 5).map(esc).join(", ")}</div></div>`);
  if (d.n_missing_files) alerts.push(`<div class="alert bad"><div><b>${d.n_missing_files} file(s) listed in metadata.csv are missing</b> from images/. e.g. ${d.missing_examples.slice(0, 3).map(esc).join(", ")}</div></div>`);
  if (d.low_classes.length) alerts.push(`<div class="alert warn"><div><b>${d.low_classes.length} organ(s) have fewer than 30 training images:</b> ${d.low_classes.map((c) => esc(pretty(c))).join(", ")}. Expect weaker scores there.</div></div>`);
  if (!alerts.length) alerts.push(`<div class="alert ok"><div><b>Looks healthy.</b> Splits are patient-level, every file is present, every organ has 30+ training images.</div></div>`);

  body.innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="k-label">Images</div><div class="k-val">${d.n_images.toLocaleString()}</div></div>
      <div class="kpi"><div class="k-label">Patients</div><div class="k-val">${d.n_patients ?? "—"}</div></div>
      <div class="kpi"><div class="k-label">Organ classes</div><div class="k-val">${d.classes.length}</div></div>
      <div class="kpi"><div class="k-label">Train / val / test</div><div class="k-val" style="font-size:20px">${["train", "val", "test"].map((s) => Math.round(((d.splits[s] || 0) / splitTotal) * 100)).join(" / ")}<small style="font-size:13px;color:var(--muted)"> %</small></div></div>
    </div>
    ${alerts.join("")}
    <div class="grid-2" style="grid-template-columns:1.4fr 1fr">
      <div class="card">
        <h3>Images per organ</h3><p class="sub">Split into train / val / test.</p>
        <div class="legend"><span style="--c:var(--accent)">train</span><span style="--c:var(--track-b)">val</span><span style="--c:var(--track-c)">test</span></div>
        <div class="hbars">${d.classes.map((c) => `
          <div class="hbar ${d.low_classes.includes(c.organ) ? "weak" : ""}">
            <span class="lbl">${esc(pretty(c.organ))}</span>
            <div class="stack" style="width:${(c.total / maxTotal) * 100}%">${["train", "val", "test"].map((s) => `<i style="width:${((c[s] || 0) / c.total) * 100}%;background:${col[s]}" title="${s}: ${c[s] || 0}"></i>`).join("")}</div>
            <span class="val">${c.total}</span>
          </div>`).join("")}
        </div>
      </div>
      <div class="card">
        <h3>Breakdown</h3><p class="sub">How the images were collected.</p>
        <div style="display:grid;gap:16px">
          <div><div class="muted" style="font-size:12px;margin-bottom:6px">Domain</div><div class="chips">${chips(d.domains)}</div></div>
          <div><div class="muted" style="font-size:12px;margin-bottom:6px">Image quality</div><div class="chips">${chips(d.quality)}</div></div>
          <div><div class="muted" style="font-size:12px;margin-bottom:6px">Scan plane</div><div class="chips">${chips(d.planes)}</div></div>
          <div><div class="muted" style="font-size:12px;margin-bottom:6px">Machine</div><div class="chips">${chips(d.machines)}</div></div>
        </div>
      </div>
    </div>
    <div class="card" style="margin-top:20px">
      <h3>Sample images</h3><p class="sub">A few examples of each organ, to sanity-check the labels.</p>
      <div class="gallery">${Object.entries(d.samples).filter(([, v]) => v.length).map(([k, v]) => `
        <div class="g-row"><h4>${esc(pretty(k))}</h4><div class="g-imgs">${v.map((p) => `<img loading="lazy" src="/files/${esc(p)}" alt="${esc(k)}">`).join("")}</div></div>`).join("")}
      </div>
    </div>`;
}

/* ------------------------------------------------------------------ setup */
function renderSetup() {
  const s = state.status;
  if (!s) return;
  const core = ["torch", "timm", "cv2", "pandas", "sklearn"];
  const coreOk = core.every((p) => s.packages[p]);
  const step = (done, n, title, text, cmd) => `
    <div class="step ${done ? "done" : "todo"}">
      <div class="step-num">${done ? "✓" : n}</div>
      <div><h3>${title} ${done ? `<span class="badge ok">Done</span>` : `<span class="badge warn">To do</span>`}</h3>
      <p>${text}</p>${cmd ? `<pre><button class="copy">Copy</button>${esc(cmd)}</pre>` : ""}</div>
    </div>`;
  $("#setupBody").innerHTML = `
    <div class="steps">
      ${step(coreOk, 1, "Python packages", `Running Python ${esc(s.python)} on ${esc(s.platform)}. Missing: ${core.filter((p) => !s.packages[p]).join(", ") || "nothing"}.`,
        coreOk ? "" : "cd ~/Documents/SONAR\nsource .venv/bin/activate\npip install -r requirements-local.txt flask && pip install -e .")}
      ${step(s.data_present, 2, "Add the dataset", `Get access to the private Kaggle dataset from the project owner, then place <code>metadata.csv</code> and <code>images/</code> inside <code>${esc(s.data_dir)}/</code>. Check it on the Dataset page.`)}
      ${step(s.n_models > 0, 3, "Train a model (on Kaggle GPU)", "Training needs a GPU, so open <code>notebooks/train_kaggle.ipynb</code> on Kaggle, attach the dataset and run it. Download the <code>results/</code> folder it produces and copy it into this project.",
        "python -m bd_usbench.scripts.train --config bd_usbench/configs/track_a_dinov2_linear.yaml")}
      ${step(s.n_runs > 0, 4, "Evaluate & compare", "Evaluation runs on CPU too. Results then show up on the Results page.",
        "python -m bd_usbench.scripts.evaluate --track a --config bd_usbench/configs/track_a_dinov2_linear.yaml\npython -m bd_usbench.scripts.analyze --results-dir results\npython -m bd_usbench.scripts.compare --results-dir results")}
    </div>
    <div class="card" style="margin-top:20px">
      <h3>Project location</h3>
      <p class="sub" style="margin:6px 0 0"><code>${esc(s.repo)}</code></p>
    </div>`;
  $$("#setupBody .copy").forEach((b) => b.addEventListener("click", () => {
    navigator.clipboard.writeText(b.parentElement.textContent.replace(/^Copy/, "")).then(() => toast("Copied"));
  }));
}

/* ------------------------------------------------------------------ boot */
loadStatus().then(route);
