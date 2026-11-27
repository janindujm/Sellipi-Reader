// Drawing pad with stroke history (undo), pointer/touch/pen support.
class DrawingPad {
  constructor(canvas, { width = 14, onStrokeEnd = null } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.width = width;
    this.strokes = [];
    this.current = null;
    this.onStrokeEnd = onStrokeEnd;
    this.clear();

    canvas.addEventListener("pointerdown", (e) => this._down(e));
    canvas.addEventListener("pointermove", (e) => this._move(e));
    window.addEventListener("pointerup", () => this._up());
    canvas.addEventListener("pointercancel", () => this._up());
    canvas.style.touchAction = "none";
  }

  _pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * (this.canvas.width / r.width),
            (e.clientY - r.top) * (this.canvas.height / r.height)];
  }

  _down(e) {
    if (e.button !== undefined && e.button !== 0) return;
    this.canvas.setPointerCapture(e.pointerId);
    this.current = { width: this.width, pts: [this._pos(e)] };
    this.strokes.push(this.current);
    this._drawStroke(this.current);
  }

  _move(e) {
    if (!this.current) return;
    const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
    for (const ev of events) this.current.pts.push(this._pos(ev));
    this._drawStroke(this.current, events.length + 1);
  }

  _up() {
    if (!this.current) return;
    this.current = null;
    if (this.onStrokeEnd) this.onStrokeEnd();
  }

  _drawStroke(s, tail = null) {
    const c = this.ctx, p = s.pts;
    c.strokeStyle = "#000"; c.fillStyle = "#000";
    c.lineWidth = s.width; c.lineCap = "round"; c.lineJoin = "round";
    if (p.length === 1) {
      c.beginPath(); c.arc(p[0][0], p[0][1], s.width / 2, 0, Math.PI * 2); c.fill();
      return;
    }
    const start = tail ? Math.max(0, p.length - tail - 1) : 0;
    c.beginPath();
    c.moveTo(p[start][0], p[start][1]);
    for (let i = start + 1; i < p.length; i++) c.lineTo(p[i][0], p[i][1]);
    c.stroke();
  }

  redraw() {
    this.ctx.fillStyle = "#fff";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    for (const s of this.strokes) this._drawStroke(s);
  }

  clear() { this.strokes = []; this.current = null; this.redraw(); }
  undo() { this.strokes.pop(); this.redraw(); }
  isEmpty() { return this.strokes.length === 0; }
  toDataURL() { return this.canvas.toDataURL("image/png"); }
}

async function postJSON(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                               body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}
