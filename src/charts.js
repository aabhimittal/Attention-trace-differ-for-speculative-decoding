// Minimal dependency-free canvas charts (line/scatter + stacked bar).
// Handles device-pixel-ratio, log axes, legends, and marker annotations.

const FONT = '12px system-ui, sans-serif';

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function niceTicks(min, max, n = 5) {
  if (!isFinite(min) || !isFinite(max) || min === max) return [min];
  const span = max - min;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n + 1) || mag * 10;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9 * span; v += step) ticks.push(v);
  return ticks;
}

function fmtTick(v) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
  if (a >= 1e6) return (v / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (a >= 1e3) return (v / 1e3).toFixed(1).replace(/\.0$/, '') + 'k';
  if (a < 0.01) return v.toExponential(1);
  return String(+v.toFixed(2));
}

/**
 * series: [{label, color, points: [{x,y}], dash?, area?}]
 * opts: {xLabel, yLabel, xLog, yLog, markers: [{x, label, color}], hline}
 */
export function lineChart(canvas, series, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const css = getComputedStyle(document.documentElement);
  const cFg = css.getPropertyValue('--fg').trim() || '#ddd';
  const cGrid = css.getPropertyValue('--grid').trim() || '#333';
  const pad = { l: 56, r: 12, t: 10, b: 34 };
  ctx.clearRect(0, 0, w, h);
  ctx.font = FONT;

  const all = series.flatMap(s => s.points).filter(p => isFinite(p.x) && isFinite(p.y));
  if (!all.length) {
    ctx.fillStyle = cFg; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(opts.emptyMsg || 'nothing fits — model weights alone exceed the budget', w / 2, h / 2);
    return;
  }
  const tx = opts.xLog ? Math.log10 : (v) => v;
  const ty = opts.yLog ? Math.log10 : (v) => v;
  let x0 = Math.min(...all.map(p => tx(p.x))), x1 = Math.max(...all.map(p => tx(p.x)));
  let y0 = Math.min(...all.map(p => ty(p.y)), opts.yLog ? Infinity : 0);
  let y1 = Math.max(...all.map(p => ty(p.y)));
  if (opts.hline != null) { y0 = Math.min(y0, ty(opts.hline)); y1 = Math.max(y1, ty(opts.hline)); }
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) y1 = y0 + 1;
  const X = v => pad.l + (tx(v) - x0) / (x1 - x0) * (w - pad.l - pad.r);
  const Y = v => h - pad.b - (ty(v) - y0) / (y1 - y0) * (h - pad.t - pad.b);

  // grid + ticks
  ctx.strokeStyle = cGrid; ctx.fillStyle = cFg; ctx.lineWidth = 1;
  const xt = opts.xLog ? niceTicks(x0, x1, 6).map(v => 10 ** v) : niceTicks(10 ** 0 * x0, x1, 6);
  const yt = opts.yLog ? niceTicks(y0, y1, 5).map(v => 10 ** v) : niceTicks(y0, y1, 5);
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const v of xt) {
    const px = X(v);
    if (px < pad.l - 1 || px > w - pad.r + 1) continue;
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
    ctx.fillText(fmtTick(v), px, h - pad.b + 6);
  }
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const v of yt) {
    const py = Y(v);
    if (py < pad.t - 1 || py > h - pad.b + 1) continue;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.fillText(fmtTick(v), pad.l - 6, py);
  }

  // axis labels
  ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  if (opts.xLabel) ctx.fillText(opts.xLabel, pad.l + (w - pad.l - pad.r) / 2, h - 2);
  if (opts.yLabel) {
    ctx.save(); ctx.translate(10, pad.t + (h - pad.t - pad.b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(opts.yLabel, 0, 0); ctx.restore();
  }

  // hline (e.g. memory budget)
  if (opts.hline != null) {
    ctx.strokeStyle = opts.hlineColor || '#e5484d'; ctx.setLineDash([6, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, Y(opts.hline)); ctx.lineTo(w - pad.r, Y(opts.hline)); ctx.stroke();
    ctx.setLineDash([]);
    if (opts.hlineLabel) {
      ctx.fillStyle = opts.hlineColor || '#e5484d'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText(opts.hlineLabel, pad.l + 4, Y(opts.hline) - 2);
    }
  }

  // series
  for (const s of series) {
    const pts = s.points.filter(p => isFinite(p.x) && isFinite(p.y));
    if (!pts.length) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 2;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(X(p.x), Y(p.y)) : ctx.moveTo(X(p.x), Y(p.y)));
    ctx.stroke(); ctx.setLineDash([]);
    if (s.endDot) {
      const p = pts[pts.length - 1];
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), 4, 0, Math.PI * 2); ctx.fill();
    }
  }

  // vertical markers
  for (const m of opts.markers || []) {
    if (!isFinite(m.x)) continue;
    const px = X(m.x);
    if (px < pad.l || px > w - pad.r) continue;
    ctx.strokeStyle = m.color || '#e5484d'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = m.color || '#e5484d'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(m.label, px + 4, pad.t + 2);
  }

  // legend
  let lx = pad.l + 8, ly = pad.t + 6;
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  for (const s of series) {
    if (!s.label) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 18, ly); ctx.stroke();
    ctx.fillStyle = cFg;
    ctx.fillText(s.label, lx + 24, ly);
    ly += 16;
  }
}

/** Horizontal stacked bar: segments [{label, value, color}], total for scale. */
export function stackedBar(canvas, segments, total, fmt) {
  const { ctx, w, h } = setupCanvas(canvas);
  const css = getComputedStyle(document.documentElement);
  const cFg = css.getPropertyValue('--fg').trim() || '#ddd';
  ctx.clearRect(0, 0, w, h);
  ctx.font = FONT;
  const barH = 26, barY = 6;
  let x = 0;
  for (const seg of segments) {
    const bw = Math.max(0, seg.value / total * w);
    ctx.fillStyle = seg.color;
    ctx.fillRect(x, barY, bw, barH);
    x += bw;
  }
  // legend under bar
  let lx = 0, ly = barY + barH + 16;
  ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  for (const seg of segments) {
    const label = `${seg.label} ${fmt(seg.value)}`;
    ctx.fillStyle = seg.color; ctx.fillRect(lx, ly - 5, 10, 10);
    ctx.fillStyle = cFg; ctx.fillText(label, lx + 14, ly);
    lx += 24 + ctx.measureText(label).width;
    if (lx > w - 120) { lx = 0; ly += 18; }
  }
}
