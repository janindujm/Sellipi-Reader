const $ = (id) => document.getElementById(id);
const overlay = $("overlay"), octx = overlay.getContext("2d");
let timer = null, reqId = 0;

const pad = new DrawingPad($("pad"), {
  width: 10,
  onStrokeEnd: () => { if ($("live").checked) { clearTimeout(timer); timer = setTimeout(run, 650); } },
});

function fitCanvas() {  // keep the canvas as wide as the panel
  const w = Math.max(600, Math.min(1600, $("pad").parentElement.parentElement.clientWidth - 40));
  for (const c of [$("pad"), overlay]) { c.width = w; }
  pad.redraw(); octx.clearRect(0, 0, overlay.width, overlay.height);
}
window.addEventListener("resize", () => { clearTimeout(fitCanvas.t); fitCanvas.t = setTimeout(fitCanvas, 200); });

const COLORS = ["#b5532a", "#2f6f62", "#5a4fb0", "#a3367a", "#8a6d1f"];

function drawBoxes(chars) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  octx.lineWidth = 2; octx.font = "bold 15px Segoe UI";
  for (const c of chars) {
    const [x, y, w, h] = c.box, col = COLORS[c.word % COLORS.length];
    octx.strokeStyle = col; octx.fillStyle = col;
    octx.strokeRect(x - 4, y - 4, w + 8, h + 8);
    const t = `${c.top[0].label} ${(c.top[0].prob * 100).toFixed(0)}%`;
    octx.fillText(t, x - 4, y - 8 < 12 ? y + h + 20 : y - 8);
  }
}

async function run() {
  clearTimeout(timer);
  if (pad.isEmpty()) { clearResult(); return; }
  const id = ++reqId;
  $("status").textContent = "Reading…";
  try {
    const r = await postJSON("/api/recognize", {
      image: pad.toDataURL(), mode: $("mode").value, word_gap: +$("gap").value,
    });
    if (id !== reqId) return;  // a newer request is in flight
    $("text").textContent = r.text;
    $("brahmi").textContent = r.brahmi.replace(/\?/g, "");
    const nWords = r.lines.reduce((a, l) => a + l.words.length, 0);
    $("status").textContent = `${r.chars.length} character(s), ${nWords} word(s), ${r.lines.length} line(s)`;
    drawBoxes(r.chars);
    const box = $("chars"); box.innerHTML = "";
    for (const c of r.chars) {
      const d = document.createElement("div");
      d.className = "charcard" + (c.top[0].prob < 0.6 ? " low" : "");
      d.innerHTML = `<div class="top1"><span class="bg">${c.top[0].glyph}</span>${c.top[0].label}
          <span class="muted">${(c.top[0].prob * 100).toFixed(1)}%</span></div>` +
        c.top.slice(1).map((t) => `<div class="alt">${t.glyph} ${t.label} · ${(t.prob * 100).toFixed(1)}%</div>`).join("");
      box.appendChild(d);
    }
  } catch (e) {
    if (id === reqId) { $("status").textContent = e.message; }
  }
}

function clearResult() {
  $("text").textContent = ""; $("brahmi").textContent = ""; $("status").textContent = "";
  $("chars").innerHTML = ""; octx.clearRect(0, 0, overlay.width, overlay.height);
}

$("go").onclick = run;
$("clear").onclick = () => { pad.clear(); clearResult(); };
$("undo").onclick = () => { pad.undo(); run(); };
$("mode").onchange = run;
$("gap").oninput = (e) => { $("gapVal").textContent = (+e.target.value).toFixed(2); clearTimeout(timer); timer = setTimeout(run, 250); };
$("pen").oninput = (e) => { pad.width = +e.target.value; $("penVal").textContent = e.target.value; };
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); run(); }
  else if (e.key === "Escape") { pad.clear(); clearResult(); }
  else if (e.key.toLowerCase() === "z" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); pad.undo(); run(); }
});

fitCanvas();
