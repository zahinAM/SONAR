/* SONAR web UI — vanilla JS, no build step, works offline. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pretty = (s) => String(s ?? "").replace(/_/g, " ");
const pct = (v, d = 1) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
const fix = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));

const state = { status: null, models: [], items: [], selected: -1, filter: "all", runs: [], runSel: null, history: null, histDirty: true, openAfterLoad: null, report: null };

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
const pages = ["analyze", "history", "results", "dataset", "setup"];
const loaders = { history: loadHistory, results: loadResults, dataset: loadDataset, setup: renderSetup };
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
  $("#histCount").textContent = s.n_history || "";
  $("#demoBanner").classList.toggle("hidden", !s.demo);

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
const stage = $("#stage");
const vimg = $("#viewerImg");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
$("#viewer").addEventListener("dragover", (e) => e.preventDefault());
$("#viewer").addEventListener("drop", (e) => { e.preventDefault(); addFiles(e.dataTransfer.files); });
fileInput.addEventListener("change", () => { addFiles(fileInput.files); fileInput.value = ""; });
$("#addMore").addEventListener("click", () => fileInput.click());

$("#threshold").addEventListener("input", (e) => {
  const t = +e.target.value;
  $("#thrVal").textContent = t.toFixed(2);
  state.items.forEach((it) => it.pred && (it.pred.uncertain = it.pred.confidence < t));
  renderSelected(false);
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
  const fresh = files.map((f) => {
    const url = URL.createObjectURL(f);
    return { file: f, orig: f, url, origUrl: url, crop: null, pred: null, error: null, historyId: null };
  });
  state.items.push(...fresh);
  state.selected = state.items.length - fresh.length;
  $("#dropzone").classList.add("hidden");
  $("#viewer").classList.remove("hidden");
  renderSelected();
  renderBatch();
  runPredictions(fresh);
}

async function runPredictions(items) {
  const model = $("#modelSelect").value;
  const threshold = $("#threshold").value;
  const save = $("#saveHistory").checked ? "1" : "0";
  renderSelected(false); renderBatch();
  let saved = 0;
  for (let i = 0; i < items.length; i += 8) {
    const chunk = items.slice(i, i + 8);
    const fd = new FormData();
    fd.append("model", model);
    fd.append("threshold", threshold);
    fd.append("save", save);
    chunk.forEach((it) => {
      fd.append("images", it.file, it.file.name);
      fd.append("crop", it.crop ? JSON.stringify(it.crop) : "");
    });
    try {
      const res = await api("/api/predict", { method: "POST", body: fd });
      res.predictions.forEach((p, j) => {
        if (p.error) chunk[j].error = p.error;
        else { chunk[j].pred = p; chunk[j].historyId = p.history_id || null; if (p.history_id) saved++; }
      });
    } catch (e) {
      chunk.forEach((it) => (it.error = e.message));
      toast(e.message, true);
    }
    renderSelected(false); renderBatch();
  }
  if (saved) { state.histDirty = true; bumpHistCount(saved); }
}

/* ---------- viewer: zoom & pan ---------- */
const view = { s: 1, tx: 0, ty: 0, fit: 1 };
function applyView() {
  vimg.style.transform = `translate(${view.tx}px, ${view.ty}px) scale(${view.s})`;
  $("#zLabel").textContent = Math.round((view.s / view.fit) * 100) + "%";
  stage.classList.toggle("pixel", view.s > 2.5);
  drawCropBox();
}
function fitView() {
  const W = stage.clientWidth, H = stage.clientHeight;
  const nw = vimg.naturalWidth || 1, nh = vimg.naturalHeight || 1;
  view.fit = view.s = Math.min(W / nw, H / nh) * 0.96;
  view.tx = (W - nw * view.s) / 2;
  view.ty = (H - nh * view.s) / 2;
  applyView();
}
function zoomAt(factor, cx = stage.clientWidth / 2, cy = stage.clientHeight / 2) {
  const s = Math.min(Math.max(view.s * factor, view.fit * 0.5), view.fit * 12);
  const k = s / view.s;
  view.tx = cx - (cx - view.tx) * k;
  view.ty = cy - (cy - view.ty) * k;
  view.s = s;
  applyView();
}
vimg.addEventListener("load", fitView);
window.addEventListener("resize", () => vimg.naturalWidth && fitView());
stage.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = stage.getBoundingClientRect();
  zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
  $("#zoomHint").classList.add("gone");
}, { passive: false });
stage.addEventListener("dblclick", () => !crop.mode && fitView());
$("#zIn").addEventListener("click", () => zoomAt(1.4));
$("#zOut").addEventListener("click", () => zoomAt(1 / 1.4));
$("#zFit").addEventListener("click", fitView);

/* ---------- crop tool ---------- */
const crop = { mode: false, rect: null, start: null };
const toImg = (x, y) => ({ x: (x - view.tx) / view.s, y: (y - view.ty) / view.s });
function clampRect(r, w, h) {
  const x = Math.max(0, Math.min(r.x, w - 1)), y = Math.max(0, Math.min(r.y, h - 1));
  return { x: Math.round(x), y: Math.round(y), w: Math.round(Math.min(r.w, w - x)), h: Math.round(Math.min(r.h, h - y)) };
}
function drawCropBox() {
  const box = $("#cropBox");
  if (!crop.mode || !crop.rect) return box.classList.add("hidden");
  const r = crop.rect;
  Object.assign(box.style, { left: view.tx + r.x * view.s + "px", top: view.ty + r.y * view.s + "px", width: r.w * view.s + "px", height: r.h * view.s + "px" });
  box.firstElementChild.textContent = `${r.w} × ${r.h}px`;
  box.classList.remove("hidden");
}
function setCropMode(on) {
  const it = state.items[state.selected];
  if (on && !it) return;
  crop.mode = on;
  crop.rect = on && it.crop ? { ...it.crop } : null;
  stage.classList.toggle("cropping", on);
  $("#cropBtn").classList.toggle("on", on);
  $("#cropBar").classList.toggle("hidden", !on);
  $("#cropApply").disabled = $("#cropAll").disabled = !crop.rect;
  $("#cropAll").classList.toggle("hidden", state.items.length < 2);
  // draw on the ORIGINAL image so the box is in original pixel coordinates
  const src = on ? it.origUrl : it?.url;
  if (src && vimg.dataset.src !== src) { vimg.src = src; vimg.dataset.src = src; } else drawCropBox();
}
$("#cropBtn").addEventListener("click", () => setCropMode(!crop.mode));
$("#cropCancel").addEventListener("click", () => setCropMode(false));

let pan = null;
stage.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || e.target.closest(".viewer-tools")) return;
  const r = stage.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  stage.setPointerCapture(e.pointerId);
  if (crop.mode) { crop.start = toImg(x, y); crop.rect = null; drawCropBox(); return; }
  pan = { x, y, tx: view.tx, ty: view.ty };
  stage.classList.add("panning");
});
stage.addEventListener("pointermove", (e) => {
  const r = stage.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  if (crop.mode && crop.start) {
    const p = toImg(x, y), s = crop.start;
    crop.rect = clampRect({ x: Math.min(s.x, p.x), y: Math.min(s.y, p.y), w: Math.abs(p.x - s.x), h: Math.abs(p.y - s.y) }, vimg.naturalWidth, vimg.naturalHeight);
    drawCropBox();
  } else if (pan) {
    view.tx = pan.tx + (x - pan.x); view.ty = pan.ty + (y - pan.y); applyView();
  }
});
stage.addEventListener("pointerup", () => {
  if (crop.mode && crop.start) {
    crop.start = null;
    if (crop.rect && (crop.rect.w < 16 || crop.rect.h < 16)) { crop.rect = null; drawCropBox(); }
    $("#cropApply").disabled = $("#cropAll").disabled = !crop.rect;
  }
  pan = null; stage.classList.remove("panning");
});

async function cropItem(it, rect) {
  const bmp = await createImageBitmap(it.orig);
  const r = clampRect(rect, bmp.width, bmp.height);
  if (r.w < 16 || r.h < 16) return false;
  const c = document.createElement("canvas");
  c.width = r.w; c.height = r.h;
  c.getContext("2d").drawImage(bmp, r.x, r.y, r.w, r.h, 0, 0, r.w, r.h);
  const blob = await new Promise((res) => c.toBlob(res, "image/png"));
  const name = it.orig.name.replace(/\.[^.]+$/, "") + ".png";
  if (it.url !== it.origUrl) URL.revokeObjectURL(it.url);
  it.file = new File([blob], name, { type: "image/png" });
  it.url = URL.createObjectURL(it.file);
  it.crop = r; it.pred = null; it.error = null;
  return true;
}
async function applyCrop(all) {
  if (!crop.rect) return;
  const rect = { ...crop.rect };
  const targets = all ? state.items : [state.items[state.selected]];
  const done = [];
  for (const it of targets) if (await cropItem(it, rect)) done.push(it);
  setCropMode(false);
  renderSelected(); renderBatch();
  toast(`Cropped ${done.length} image${done.length === 1 ? "" : "s"}, re-analyzing…`);
  runPredictions(done);
}
$("#cropApply").addEventListener("click", () => applyCrop(false));
$("#cropAll").addEventListener("click", () => applyCrop(true));
$("#undoCrop").addEventListener("click", () => {
  const it = state.items[state.selected];
  if (!it?.crop) return;
  URL.revokeObjectURL(it.url);
  Object.assign(it, { file: it.orig, url: it.origUrl, crop: null, pred: null, error: null });
  renderSelected(); renderBatch();
  runPredictions([it]);
});

/* ---------- result card ---------- */
function ring(conf, uncertain) {
  const r = 44, c = 2 * Math.PI * r;
  const color = uncertain ? "var(--warn)" : "var(--accent)";
  return `<div class="ring">
    <svg viewBox="0 0 104 104"><circle class="track" cx="52" cy="52" r="${r}"/>
    <circle class="arc" cx="52" cy="52" r="${r}" stroke="${color}" stroke-dasharray="${c}" stroke-dashoffset="${c}" data-off="${c * (1 - conf)}"/></svg>
    <div class="ring-label"><div><div class="pct">${Math.round(conf * 100)}%</div><small>confidence</small></div></div></div>`;
}

function renderSelected(resetView = true) {
  const it = state.items[state.selected];
  const card = $("#resultCard");
  if (!it) {
    $("#dropzone").classList.remove("hidden");
    $("#viewer").classList.add("hidden");
    card.innerHTML = `<div class="result-placeholder"><div class="pulse"></div><p>Your prediction will appear here.</p></div>`;
    return;
  }
  if (crop.mode && resetView) setCropMode(false);
  if (!crop.mode && vimg.dataset.src !== it.url) { vimg.src = it.url; vimg.dataset.src = it.url; }
  $("#viewerName").textContent = it.file.name;
  $("#cropTag").classList.toggle("hidden", !it.crop);
  $("#undoCrop").classList.toggle("hidden", !it.crop);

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
        ${p.uncertain ? `<span class="badge warn">Uncertain · needs review</span>` : `<span class="badge ok">Confident</span>`}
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
    <div class="result-actions">
      <button class="btn ghost sm" id="reportBtn">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 9V2h12v7M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
        Report / PDF</button>
      ${it.historyId ? `<span class="saved-note">✓ Saved · <a href="#history" data-open="${esc(it.historyId)}">review in History</a></span>` : ""}
    </div>
    <div class="meta-row">
      <span>Model · ${esc(model?.run_name || "")}</span>
      <span>${p.ms} ms</span>
      <span>${p.ranked.length} organ classes</span>
      ${it.crop ? `<span>Cropped ${it.crop.w}×${it.crop.h}</span>` : ""}
    </div>`;
  $("#reportBtn").addEventListener("click", () => openReport({
    image: it.url, filename: it.file.name, organ: p.organ, confidence: p.confidence, uncertain: p.uncertain,
    threshold: +$("#threshold").value, ranked: p.ranked, model: model?.run_name, created: new Date().toISOString(),
    crop: it.crop, historyId: it.historyId, review: null,
  }));
  const link = $("[data-open]", card);
  if (link) link.addEventListener("click", () => (state.openAfterLoad = link.dataset.open));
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
    return `<div class="${cls}" data-i="${idx}"><img src="${it.url}" alt=""><div class="t-body"><div class="t-org"><span>${esc(org)}</span>${conf}</div><div class="t-name">${it.crop ? "✂ " : ""}${esc(it.file.name)}</div></div></div>`;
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
  if (crop.mode) setCropMode(false);
  state.items.forEach((i) => { URL.revokeObjectURL(i.url); if (i.origUrl !== i.url) URL.revokeObjectURL(i.origUrl); });
  state.items = []; state.selected = -1;
  vimg.removeAttribute("src"); vimg.dataset.src = "";
  renderSelected(); renderBatch();
}
$("#exportCsv").addEventListener("click", () => {
  const rows = [["filename", "predicted_organ", "confidence", "needs_review", "second_choice", "second_conf", "cropped"]];
  state.items.forEach((it) => {
    if (!it.pred) return;
    const p = it.pred, s = p.ranked[1] || {};
    rows.push([it.file.name, p.organ, p.confidence.toFixed(4), p.uncertain ? "yes" : "no", s.label || "", s.p != null ? s.p.toFixed(4) : "", it.crop ? `${it.crop.x},${it.crop.y},${it.crop.w},${it.crop.h}` : ""]);
  });
  downloadCsv(rows, "sonar_predictions.csv");
});
function downloadCsv(rows, name) {
  const csv = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = name;
  a.click();
}

// viewer adjustments (display only, never sent to the model)
function applyFilter() {
  vimg.style.filter = `brightness(${$("#vBright").value}%) contrast(${$("#vContrast").value}%)`;
}
$("#vBright").addEventListener("input", applyFilter);
$("#vContrast").addEventListener("input", applyFilter);
$("#vReset").addEventListener("click", () => { $("#vBright").value = 100; $("#vContrast").value = 100; applyFilter(); fitView(); });

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey) return;
  if (e.key === "Escape") {
    if (!$("#reportWrap").classList.contains("hidden")) return closeModal("#reportWrap");
    if (!$("#drawerWrap").classList.contains("hidden")) return closeModal("#drawerWrap");
    if (crop.mode) return setCropMode(false);
  }
  if (!$("#page-analyze").classList.contains("active") || !state.items.length) return;
  if (e.key === "+" || e.key === "=") zoomAt(1.4);
  else if (e.key === "-") zoomAt(1 / 1.4);
  else if (e.key === "0") fitView();
  else if (e.key === "c" || e.key === "C") setCropMode(!crop.mode);
  else if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && state.items.length > 1) {
    state.selected = e.key === "ArrowRight" ? Math.min(state.items.length - 1, state.selected + 1) : Math.max(0, state.selected - 1);
    renderSelected(); renderBatch();
  }
});

/* ------------------------------------------------------------------ report */
const SONAR_MARK = `<svg viewBox="0 0 32 32"><circle cx="16" cy="25" r="3"/><path d="M9.5 19.5a9 9 0 0 1 13 0"/><path d="M5 14.5a15.5 15.5 0 0 1 22 0"/></svg>`;
function openModal(sel) { $(sel).classList.remove("hidden"); document.body.style.overflow = "hidden"; }
function closeModal(sel) {
  $(sel).classList.add("hidden");
  if ($("#reportWrap").classList.contains("hidden") && $("#drawerWrap").classList.contains("hidden")) document.body.style.overflow = "";
}
$$("[data-close]").forEach((el) => el.addEventListener("click", () => closeModal("#" + el.closest(".drawer-wrap, .modal-wrap").id)));

function openReport(d) {
  state.report = d;
  const when = new Date(d.created);
  const review = d.review || {};
  const reviewed = review.label ? `${pretty(review.label)}${review.label === d.organ ? " (agrees with model)" : " (corrected by reviewer)"}` : "";
  $("#report").innerHTML = `
    <div class="r-head">
      <div class="r-brand">${SONAR_MARK}<div><b>SONAR</b><small>Ultrasound organ recognition · BD-USBench</small></div></div>
      <div class="r-meta">Analysis report<br>${esc(when.toLocaleString())}${d.historyId ? `<br>Ref ${esc(d.historyId)}` : ""}</div>
    </div>
    <div class="r-grid">
      <div>
        <h2>Image</h2>
        <div class="r-img"><img src="${esc(d.image)}" alt=""></div>
        <div class="r-caption">${esc(d.filename)}${d.crop ? ` · cropped to ${d.crop.w}×${d.crop.h}px at (${d.crop.x}, ${d.crop.y})` : ""}</div>
      </div>
      <div>
        <h2>Model result</h2>
        <p class="r-organ">${esc(pretty(d.organ))}</p>
        <p class="r-conf">${pct(d.confidence)} confidence</p>
        <span class="r-flag ${d.uncertain ? "warn" : "ok"}">${d.uncertain ? `Below ${d.threshold.toFixed(2)} threshold · needs review` : "Above confidence threshold"}</span>
        <table><thead><tr><th>#</th><th>Organ</th><th>Probability</th><th></th></tr></thead><tbody>
          ${d.ranked.slice(0, 5).map((r, i) => `<tr><td>${i + 1}</td><td>${esc(pretty(r.label))}</td><td class="num">${pct(r.p)}</td><td><div class="r-bar"><i style="width:${(r.p * 100).toFixed(1)}%"></i></div></td></tr>`).join("")}
        </tbody></table>
      </div>
    </div>
    <div class="r-sec">
      <h2>Reviewer's assessment</h2>
      ${reviewed ? `<p style="margin:0 0 8px"><b>Confirmed organ:</b> ${esc(reviewed)}${review.reviewed_at ? ` · ${esc(new Date(review.reviewed_at).toLocaleString())}` : ""}</p>` : ""}
      <div class="r-box" id="rNotes">${esc(review.note || "")}</div>
    </div>
    <div class="r-sign"><div>Reviewed by (name &amp; signature)</div><div>Date</div></div>
    <div class="r-foot">
      Model: ${esc(d.model || "—")} · Uncertainty threshold ${d.threshold.toFixed(2)} · Generated by SONAR (BD-USBench research software).<br>
      This is an automated research output on a single still image and is <b>not a diagnosis</b>. It must be reviewed by a qualified clinician.
    </div>`;
  let notes = $("#reportNotes");
  if (!notes) {
    notes = document.createElement("div");
    notes.className = "report-notes no-print";
    notes.id = "reportNotes";
    notes.innerHTML = `<label for="reportNoteInput">Reviewer notes (appear on the report${d.historyId ? " and are saved to History" : ""})</label><textarea id="reportNoteInput" placeholder="e.g. Agree with liver; right lobe, transverse view."></textarea>`;
    $("#report").after(notes);
    $("#reportNoteInput").addEventListener("input", (e) => ($("#rNotes").textContent = e.target.value));
  }
  $("#reportNotes label").textContent = `Reviewer notes (appear on the report${d.historyId ? " and are saved to History" : ""})`;
  $("#reportNoteInput").value = review.note || "";
  openModal("#reportWrap");
}
$("#printReport").addEventListener("click", async () => {
  const d = state.report;
  const note = $("#reportNoteInput").value;
  if (d?.historyId && note !== (d.review?.note || "")) {
    try { await api(`/api/history/${encodeURIComponent(d.historyId)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ note }) }); state.histDirty = true; } catch { /* printing still works */ }
  }
  const img = $("#report img");
  if (img && !img.complete) await new Promise((r) => (img.onload = img.onerror = r));
  window.print();
});

/* ------------------------------------------------------------------ history */
function bumpHistCount(n) {
  if (!state.status) return;
  state.status.n_history = (state.status.n_history || 0) + n;
  $("#histCount").textContent = state.status.n_history || "";
}
const histF = { q: "", organ: "", status: "" };
$("#histSearch").addEventListener("input", (e) => { histF.q = e.target.value.toLowerCase(); renderHistory(); });
$("#histOrgan").addEventListener("change", (e) => { histF.organ = e.target.value; renderHistory(); });
$("#histStatus").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  histF.status = b.dataset.s;
  $$("#histStatus button").forEach((x) => x.classList.toggle("on", x === b));
  renderHistory();
});

async function loadHistory() {
  if (state.history && !state.histDirty) { renderHistory(); return openPending(); }
  $("#historyBody").innerHTML = `<div class="card"><span class="spinner"></span></div>`;
  try { state.history = await api("/api/history"); state.histDirty = false; }
  catch (e) { $("#historyBody").innerHTML = emptyBlock("Couldn't load history", esc(e.message)); return; }
  if (state.status) { state.status.n_history = state.history.length; $("#histCount").textContent = state.history.length || ""; }
  const organs = [...new Set(state.history.map((r) => r.organ))].sort();
  const sel = $("#histOrgan");
  sel.innerHTML = `<option value="">All organs</option>` + organs.map((o) => `<option value="${esc(o)}">${esc(pretty(o))}</option>`).join("");
  sel.value = organs.includes(histF.organ) ? histF.organ : "";
  renderHistory();
  openPending();
}
function openPending() {
  if (state.openAfterLoad) { const id = state.openAfterLoad; state.openAfterLoad = null; openDetail(id); }
}

function reviewState(r) {
  const l = r.review?.label;
  if (!l) return r.uncertain ? "review" : "none";
  return l === r.organ ? "agree" : "fix";
}
function renderHistory() {
  const all = state.history || [];
  const body = $("#historyBody");
  $("#histFilters").classList.toggle("hidden", !all.length);
  if (!all.length) {
    $("#histStats").innerHTML = "";
    body.innerHTML = `<div class="empty"><div class="empty-icon"><svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></svg></div>
      <h2>Nothing saved yet</h2><p>Analyze some images with <b>Save to history</b> switched on and they'll show up here, ready to review.</p><a class="btn" href="#analyze">Analyze images</a></div>`;
    return;
  }
  const list = all.filter((r) => {
    const st = reviewState(r);
    if (histF.organ && r.organ !== histF.organ) return false;
    if (histF.status === "review" && st !== "review") return false;
    if (histF.status === "reviewed" && !(st === "agree" || st === "fix")) return false;
    if (histF.status === "disagree" && st !== "fix") return false;
    if (histF.q) {
      const hay = `${r.filename} ${r.organ} ${r.review?.label || ""} ${r.review?.note || ""}`.toLowerCase().replace(/_/g, " ");
      if (!hay.includes(histF.q.replace(/_/g, " "))) return false;
    }
    return true;
  });
  const reviewed = all.filter((r) => r.review?.label);
  const agree = reviewed.filter((r) => r.review.label === r.organ).length;
  $("#histStats").innerHTML = `
    <span><b>${all.length}</b> saved</span>
    <span><b>${all.filter((r) => reviewState(r) === "review").length}</b> waiting for review</span>
    <span><b>${reviewed.length}</b> reviewed</span>
    ${reviewed.length ? `<span>Reviewer agreed with the model <b>${Math.round((agree / reviewed.length) * 100)}%</b> of the time</span>` : ""}`;
  if (!list.length) { body.innerHTML = `<div class="empty" style="padding:40px"><p style="margin:0">No saved analyses match these filters.</p></div>`; return; }

  const dayKey = (iso) => new Date(iso).toDateString();
  const today = new Date().toDateString(), yest = new Date(Date.now() - 864e5).toDateString();
  const groups = [];
  list.forEach((r) => { const k = dayKey(r.created); if (!groups.length || groups.at(-1).k !== k) groups.push({ k, items: [] }); groups.at(-1).items.push(r); });
  body.innerHTML = groups.map((g) => `
    <div class="day-label">${g.k === today ? "Today" : g.k === yest ? "Yesterday" : new Date(g.k).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" })}</div>
    <div class="hist-grid">${g.items.map((r) => {
      const st = reviewState(r);
      const badge = { review: `<span class="badge solid-warn">Needs review</span>`, agree: `<span class="badge solid-ok">Confirmed</span>`, fix: `<span class="badge solid-bad">Corrected</span>`, none: "" }[st];
      return `<button class="h-card" data-id="${esc(r.id)}">
        <div class="h-img"><img loading="lazy" src="/api/history/${encodeURIComponent(r.id)}/image" alt=""><span class="h-badge">${badge}</span></div>
        <div class="h-body">
          <div class="h-top"><span class="h-org">${esc(pretty(r.organ))}</span><span class="h-conf ${r.uncertain ? "warn" : ""}">${Math.round(r.confidence * 100)}%</span></div>
          <div class="h-meta">${esc(r.filename)} · ${esc(new Date(r.created).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }))}</div>
          ${st === "fix" ? `<div class="h-review fix">Reviewer: ${esc(pretty(r.review.label))}</div>` : ""}
          ${r.review?.note ? `<div class="h-meta">“${esc(r.review.note)}”</div>` : ""}
        </div></button>`;
    }).join("")}</div>`).join("");
  $$(".h-card", body).forEach((c) => c.addEventListener("click", () => openDetail(c.dataset.id)));
}

function openDetail(id) {
  const r = (state.history || []).find((x) => x.id === id);
  if (!r) return toast("That analysis is no longer in History.", true);
  const classes = r.classes?.length ? r.classes : r.ranked.map((x) => x.label);
  const label = r.review?.label || "";
  const imgUrl = `/api/history/${encodeURIComponent(r.id)}/image`;
  $("#drawer").innerHTML = `
    <div class="drawer-head">
      <div><h3 style="text-transform:capitalize">${esc(pretty(r.organ))} · ${pct(r.confidence)}</h3><p class="muted">${esc(r.filename)} · ${esc(new Date(r.created).toLocaleString())}</p></div>
      <button class="x-btn" data-x aria-label="Close">×</button>
    </div>
    <div class="drawer-img"><img src="${imgUrl}" alt=""></div>
    <div class="drawer-sec">
      <h4>Model's top candidates</h4>
      <div class="ranked" style="margin:0">${r.ranked.slice(0, 5).map((x, i) => `
        <div class="rank-row ${i === 0 ? "top" : ""}"><span class="lbl">${esc(pretty(x.label))}</span><span class="val">${pct(x.p)}</span>
        <div class="bar"><i style="width:${(x.p * 100).toFixed(1)}%"></i></div></div>`).join("")}</div>
    </div>
    <div class="drawer-sec">
      <h4>Your review</h4>
      <div class="review-choice">
        <button class="btn ghost sm ${label && label === r.organ ? "on-agree" : ""}" id="dAgree">✓ Agree, it's ${esc(pretty(r.organ))}</button>
      </div>
      <label class="field" style="margin-bottom:12px"><span>Or set the correct organ</span>
        <select id="dLabel"><option value="">Not reviewed</option>${classes.map((c) => `<option value="${esc(c)}" ${c === label ? "selected" : ""}>${esc(pretty(c))}${c === r.organ ? " (model's answer)" : ""}</option>`).join("")}</select>
      </label>
      <label class="field"><span>Note</span><textarea id="dNote" placeholder="What you saw, the view, image quality…">${esc(r.review?.note || "")}</textarea></label>
    </div>
    <div class="drawer-sec">
      <h4>Details</h4>
      <dl class="kv">
        <dt>Model</dt><dd>${esc(r.model_run || r.model_id)}</dd>
        <dt>Threshold</dt><dd>${fix(r.threshold, 2)} · ${r.uncertain ? "flagged uncertain" : "confident"}</dd>
        <dt>Cropped</dt><dd>${r.crop ? `${r.crop.w}×${r.crop.h}px at (${r.crop.x}, ${r.crop.y})` : "No"}</dd>
        <dt>Speed</dt><dd>${r.ms} ms</dd>
        ${r.review?.reviewed_at ? `<dt>Last reviewed</dt><dd>${esc(new Date(r.review.reviewed_at).toLocaleString())}</dd>` : ""}
        <dt>Reference</dt><dd class="num">${esc(r.id)}</dd>
      </dl>
    </div>
    <div class="drawer-foot">
      <button class="btn danger sm" id="dDelete">Delete</button>
      <div style="display:flex;gap:8px"><button class="btn ghost sm" id="dReport">Report / PDF</button><button class="btn sm" id="dSave">Save review</button></div>
    </div>`;
  openModal("#drawerWrap");
  $("[data-x]", $("#drawer")).addEventListener("click", () => closeModal("#drawerWrap"));
  $("#dAgree").addEventListener("click", () => { $("#dLabel").value = r.organ; saveReview(r); });
  $("#dSave").addEventListener("click", () => saveReview(r));
  $("#dReport").addEventListener("click", () => openReport({
    image: imgUrl, filename: r.filename, organ: r.organ, confidence: r.confidence, uncertain: r.uncertain,
    threshold: r.threshold, ranked: r.ranked, model: r.model_run, created: r.created, crop: r.crop, historyId: r.id,
    review: { ...r.review, label: $("#dLabel").value || null, note: $("#dNote").value },
  }));
  $("#dDelete").addEventListener("click", async () => {
    if (!confirm(`Delete this saved analysis of ${r.filename}? This can't be undone.`)) return;
    try {
      await api(`/api/history/${encodeURIComponent(r.id)}`, { method: "DELETE" });
      state.history = state.history.filter((x) => x.id !== r.id);
      state.items.forEach((it) => it.historyId === r.id && (it.historyId = null));
      bumpHistCount(-1);
      closeModal("#drawerWrap"); renderHistory(); toast("Deleted");
    } catch (e) { toast(e.message, true); }
  });
}
async function saveReview(r) {
  try {
    const upd = await api(`/api/history/${encodeURIComponent(r.id)}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: $("#dLabel").value || null, note: $("#dNote").value }),
    });
    upd.uncertain = upd.confidence < upd.threshold;
    Object.assign(r, upd);
    renderHistory();
    closeModal("#drawerWrap");
    toast(!upd.review.label ? "Note saved" : upd.review.label === r.organ ? "Confirmed ✓" : `Corrected to ${pretty(upd.review.label)}`);
  } catch (e) { toast(e.message, true); }
}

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
