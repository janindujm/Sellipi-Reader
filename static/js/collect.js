const $ = (id) => document.getElementById(id);
const pad = new DrawingPad($("pad"), { width: 14 });
let currentLabel = localStorage.getItem("brahmi.label") || "";
let writer = localStorage.getItem("brahmi.writer") || "";
let counts = {}, mine = {};
let saving = false;

function flash(msg, err = false) {
  const f = $("flash");
  f.textContent = msg; f.className = "flash show" + (err ? " err" : "");
  clearTimeout(flash.t); flash.t = setTimeout(() => (f.className = "flash"), 1400);
}

function cleanLabel(s) { return s.trim().toLowerCase().replace(/\s+/g, "_"); }
function cleanWriter(s) { return s.trim().toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 20); }
function needWriter() {
  if (writer) return false;
  flash("Enter your name first", true); $("writerInput").focus(); return true;
}

function renderCurrent() {
  const n = mine[currentLabel] || 0, total = counts[currentLabel] || 0;
  $("curTotal").textContent = total > n ? `${total} in total from everyone` : "";
  $("curName").textContent = currentLabel || "— no letter set —";
  $("curGlyph").textContent = BRAHMI[currentLabel] || "";
  $("curCount").textContent = n;
  $("bar").style.width = Math.min(100, (n / TARGET) * 100) + "%";
  $("bar").style.background = n >= TARGET ? "var(--accent-2)" : "var(--accent)";
  document.querySelectorAll(".chip").forEach((c) =>
    c.classList.toggle("active", c.dataset.label === currentLabel));
}

async function loadLabels() {
  const list = await (await fetch("/api/labels?writer=" + encodeURIComponent(writer))).json();
  counts = Object.fromEntries(list.map((x) => [x.label, x.count]));
  mine = Object.fromEntries(list.map((x) => [x.label, x.mine]));
  const box = $("labels");
  box.innerHTML = list.length ? "" : '<span class="muted">None yet</span>';
  for (const x of list) {
    const c = document.createElement("span");
    c.className = "chip" + (x.count >= TARGET ? " done" : "");
    c.dataset.label = x.label;
    c.innerHTML = `${x.glyph ? `<span class="bg">${x.glyph}</span>` : ""}${x.label} · ${x.count}`;
    c.onclick = () => setLabel(x.label);
    box.appendChild(c);
  }
  renderCurrent();
}

function setLabel(lbl) {
  lbl = cleanLabel(lbl);
  if (!/^[a-z0-9_\-]{1,32}$/.test(lbl)) { flash("Use a-z, 0-9, _ or - (e.g. ka, aa)", true); return; }
  currentLabel = lbl;
  localStorage.setItem("brahmi.label", lbl);
  $("labelInput").value = lbl;
  pad.clear();
  renderCurrent();
  $("labelInput").blur();
  flash(`Now writing: ${lbl}`);
}

async function save() {
  if (saving) return;
  if (needWriter()) return;
  if (!currentLabel) { flash("Set a letter first", true); $("labelInput").focus(); return; }
  if (pad.isEmpty()) { flash("Canvas is empty", true); return; }
  saving = true;
  try {
    const r = await postJSON("/api/save", { label: currentLabel, writer, image: pad.toDataURL() });
    mine[currentLabel] = r.count;
    counts[currentLabel] = (counts[currentLabel] || 0) + 1;
    pad.clear();
    flash(`Saved ${r.file}` + (r.count === TARGET ? " — 100 reached! 🎉" : ""));
    if (r.count === 1 || r.count === TARGET || r.count % 10 === 0) loadLabels(); else renderCurrent();
  } catch (e) { flash(e.message, true); }
  finally { saving = false; }
}

async function deleteLast() {
  if (!currentLabel || needWriter()) return;
  const r = await postJSON("/api/delete_last", { label: currentLabel, writer });
  flash(r.deleted ? `Deleted ${r.deleted}` : "Nothing to delete", !r.deleted);
  loadLabels();
}

// --- controls ---
$("writerInput").value = writer;
$("writerInput").addEventListener("change", (e) => {
  writer = cleanWriter(e.target.value);
  e.target.value = writer;
  localStorage.setItem("brahmi.writer", writer);
  loadLabels();
});
$("writerInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); e.target.blur(); }
});
$("setLabel").onclick = () => setLabel($("labelInput").value);
$("labelInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); setLabel(e.target.value); }
});
$("save").onclick = save;
$("clear").onclick = () => pad.clear();
$("undo").onclick = () => pad.undo();
$("deleteLast").onclick = deleteLast;
$("pen").oninput = (e) => { pad.width = +e.target.value; $("penVal").textContent = e.target.value; };

document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (typing) return;
  if (e.key === "Enter") { e.preventDefault(); save(); }
  else if (e.key === "Escape") pad.clear();
  else if (e.key.toLowerCase() === "z" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); pad.undo(); }
});

// --- training ---
let polling = null;
$("train").onclick = async () => {
  const n = Object.keys(counts).length;
  if (n < 2) { flash("Collect at least 2 letters first", true); return; }
  try {
    await postJSON("/api/train", { target: +$("augTarget").value, epochs: +$("epochs").value });
    $("train").disabled = true;
    startPolling();
  } catch (e) { flash(e.message, true); }
};

function startPolling() {
  clearInterval(polling);
  polling = setInterval(pollStatus, 700);
  pollStatus();
}

async function pollStatus() {
  const s = await (await fetch("/api/train/status")).json();
  const phase = { augmenting: "Augmenting data…", training: "Training…", done: "Done ✔", error: "Error", idle: "" }[s.state];
  $("trainState").textContent = phase ? `${phase} ${s.state === "augmenting" || s.state === "training" ? Math.round(s.progress * 100) + "%" : ""}` : "";
  $("trainBar").style.width = s.progress * 100 + "%";
  const log = $("log");
  log.textContent = s.log.join("\n");
  log.scrollTop = log.scrollHeight;
  const running = s.state === "augmenting" || s.state === "training";
  $("train").disabled = running;
  if (!running) { clearInterval(polling); polling = null; if (s.state === "idle") showModelInfo(); }
}

async function showModelInfo() {
  const m = await (await fetch("/api/model")).json();
  $("trainState").textContent = m.available
    ? `Model ready: ${m.labels ? m.labels.length : "?"} letters, best accuracy ${m.best_acc != null ? (m.best_acc * 100).toFixed(1) + "%" : "?"}`
    : "No model trained yet";
}

if (currentLabel) $("labelInput").value = currentLabel;
loadLabels();
pollStatus().then(() => { if ($("train").disabled) startPolling(); });
