/* Results explorer: hand-written inline-SVG charts, no dependencies. */
(function () {
  "use strict";
  const DATA = JSON.parse(document.getElementById("data").textContent);
  const MODELS = DATA.models;
  const TOL = DATA.quality_tol;
  const NS = "http://www.w3.org/2000/svg";
  const CAT_SLOT = { conv: "--s1", linear: "--s2", attention: "--s3", mlp: "--s4" };
  const FMT = [
    ["dense", "dense"], ["bitmap", "bitmap"], ["csr", "CSR"], ["coo", "COO"], ["two_four", "2:4"],
  ];
  const FMT_SLOT = { dense: "--ink-2", bitmap: "--s1", csr: "--s2", coo: "--s3", two_four: "--s4", best: "--ink" };
  const MODEL_SLOT = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"];
  const state = { key: null, dtype: "fp16" };

  // ------------------------------------------------------------------ utils
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : (100 * v).toFixed(d) + "%");
  const mb = (b) => (b / 1e6).toFixed(2) + " MB";
  const kb = (b) => (b >= 1e6 ? (b / 1e6).toFixed(2) + " MB" : (b / 1e3).toFixed(1) + " KB");
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  const byKey = (k) => MODELS.find((m) => m.key === k);
  const modelColor = (m) => css(MODEL_SLOT[MODELS.indexOf(m) % MODEL_SLOT.length]);

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, attrs) {
    const t = el("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function svgFor(id, h) {
    const box = document.getElementById(id);
    box.textContent = "";
    const w = Math.max(300, box.clientWidth || 600);
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img" }, box);
    return { svg, w, h, box };
  }
  function legend(id, items) {
    document.getElementById(id).innerHTML = items
      .map(([label, color, kind]) => `<span><i class="${kind || ""}" style="${kind === "dash" ? "border-color" : "background"}:${color}"></i>${esc(label)}</span>`)
      .join("");
  }

  // tooltip
  const tip = document.getElementById("tip");
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14, r = tip.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  const hideTip = () => { tip.hidden = true; };
  const row = (k, v) => `<div class="r"><span>${k}</span><span>${v}</span></div>`;

  function yAxis(svg, y, x0, x1, ticks, fmt) {
    ticks.forEach((t) => {
      el("line", { x1: x0, x2: x1, y1: y(t), y2: y(t), class: t === ticks[0] ? "baseline" : "gridline" }, svg);
      text(svg, x0 - 6, y(t) + 4, fmt(t), { "text-anchor": "end", class: "axis-label" });
    });
  }

  // ------------------------------------------------------------------ theme
  const root = document.documentElement;
  function storedTheme() { try { return localStorage.getItem("sp-theme"); } catch (e) { return null; } }
  function currentTheme() {
    return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  const themeBtn = document.getElementById("theme");
  function setThemeLabel() { themeBtn.textContent = currentTheme() === "dark" ? "Light mode" : "Dark mode"; }
  if (storedTheme()) root.dataset.theme = storedTheme();
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = currentTheme() === "dark" ? "light" : "dark";
    try { localStorage.setItem("sp-theme", root.dataset.theme); } catch (e) { /* ignore */ }
    setThemeLabel();
    renderAll();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { setThemeLabel(); renderAll(); });

  // sequential blue ramp (light -> dark on light theme; recedes to the surface on dark theme)
  function ramp(v) {
    const light = ["#f1f6fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"];
    const dark = ["#1f2733", "#1c3a63", "#184f95", "#256abf", "#5598e7", "#b7d3f6"];
    const stops = currentTheme() === "dark" ? dark : light;
    const t = Math.min(1, Math.max(0, v)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
    const a = hex(stops[i]), b = hex(stops[i + 1]);
    return `rgb(${a.map((c, k) => Math.round(c + (b[k] - c) * f)).join(",")})`;
  }
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

  // ------------------------------------------------------------------ overview heatmap
  function renderHeatmap() {
    const rows = MODELS.filter((m) => m.heatmap);
    const lw = 112, rowH = 26, top = 4, legendH = 40;
    const { svg, w } = svgFor("heatmap", top + rows.length * rowH + legendH);
    const bins = rows[0].heatmap.length;
    const cw = (w - lw - 8) / bins;
    rows.forEach((m, r) => {
      const y = top + r * rowH;
      const t = text(svg, lw - 10, y + rowH / 2 + 4, m.name, { "text-anchor": "end", class: m.key === state.key ? "strong" : "" });
      t.style.cursor = "pointer";
      t.addEventListener("click", () => select(m.key, true));
      m.heatmap.forEach((v, i) => {
        const c = el("rect", {
          x: lw + i * cw + 1, y: y + 1, width: Math.max(1, cw - 2), height: rowH - 2, rx: 3,
          fill: v == null ? "transparent" : ramp(v), class: "cell",
        }, svg);
        c.addEventListener("pointermove", (e) => showTip(e, `<b>${esc(m.name)}</b>${row("depth bin", `${i + 1} / ${bins}`)}${row("mean exact-zero input", pct(v))}`));
        c.addEventListener("pointerleave", hideTip);
        c.addEventListener("click", () => select(m.key, true));
      });
    });
    const ly = top + rows.length * rowH + 10;
    text(svg, lw, ly + 22, "input", { class: "axis-label" });
    text(svg, w - 8, ly + 22, "output", { class: "axis-label", "text-anchor": "end" });
    // gradient legend
    const gw = Math.min(220, w / 3), gx = (w + lw) / 2 - gw / 2;
    const steps = 22;
    for (let i = 0; i < steps; i++) el("rect", { x: gx + (i * gw) / steps, y: ly + 8, width: gw / steps + 0.5, height: 8, fill: ramp(i / (steps - 1)) }, svg);
    text(svg, gx - 6, ly + 16, "0%", { class: "axis-label", "text-anchor": "end" });
    text(svg, gx + gw + 6, ly + 16, "100% exact zeros", { class: "axis-label" });
  }

  // ------------------------------------------------------------------ model: tiles + meta
  function bestIndex(m, dtype) {
    if (!m.sweep) return null;
    let best = null;
    m.sweep.rows.forEach((r, i) => {
      if (r.quality >= 1 - TOL - 1e-12 && (best == null || r[dtype + "_saving"] > m.sweep.rows[best][dtype + "_saving"])) best = i;
    });
    return best;
  }

  function renderMeta(m) {
    const params = m.params ? (m.params / 1e6).toFixed(1) + "M params" : "";
    document.getElementById("meta").innerHTML = [
      `<b>${esc(m.name)}</b>`, esc(m.activation || ""), params, m.weights ? `weights ${esc(m.weights)}` : "",
      m.metric ? `dense ${esc(m.metric.label)}: ${esc(m.metric.display)}` : "", m.samples ? esc(m.samples) : "",
    ].filter(Boolean).join(" · ");
    const dt = state.dtype, tr = m.traffic[dt];
    const bi = bestIndex(m, dt);
    const best = bi == null ? null : m.sweep.rows[bi];
    const tiles = [
      ["Exact-zero operand sparsity", pct(m.sparsity), `${m.compute_ops} compute ops`],
      ["Near-zero (|x| ≤ 0.01)", pct(m.near_zero), "not exactly zero: needs thresholding"],
      ["2:4-compliant groups", pct(m.two_four), "4-groups with ≥ 2 zeros already"],
      [`Dense ${dt} operand traffic`, mb(tr.dense), "per inference"],
      [`Best lossless ${dt} saving`, pct(tr.best_saving), `bitmap alone: ${pct(tr.bitmap_saving)}`],
      [`${dt} saving, ≤ 1% quality loss`, best ? pct(best[dt + "_saving"]) : "–", best ? `sweep target ${best.target.toFixed(2)}` : "no sweep"],
    ];
    document.getElementById("tiles").innerHTML = tiles
      .map(([k, v, d]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="d">${esc(d)}</div></div>`)
      .join("");
  }

  // ------------------------------------------------------------------ per-op bars
  function renderOps(m) {
    const cats = [...new Set(m.ops.map((o) => o.cat))];
    legend("legend-ops", cats.map((c) => [c, css(CAT_SLOT[c] || "--other")]).concat([["near-zero extension", css("--muted") + "66"]]));
    const H = 250, ml = 44, mr = 8, mt = 8, mb_ = 30;
    const { svg, w } = svgFor("ops", H);
    const iw = w - ml - mr, ih = H - mt - mb_;
    const y = lin(0, 1, mt + ih, mt);
    yAxis(svg, y, ml, w - mr, [0, 0.25, 0.5, 0.75, 1], (t) => pct(t, 0));
    const n = m.ops.length, band = iw / n, gap = Math.min(2, band * 0.3), bw = Math.max(1, band - gap);
    m.ops.forEach((o, i) => {
      const x = ml + i * band + gap / 2, col = css(CAT_SLOT[o.cat] || "--other");
      const nz = Math.max(o.near_zero ?? 0, o.sparsity);
      if (nz > o.sparsity) el("rect", { x, y: y(nz), width: bw, height: y(o.sparsity) - y(nz), fill: col, "fill-opacity": 0.3 }, svg);
      if (o.sparsity > 0) el("rect", { x, y: y(o.sparsity), width: bw, height: y(0) - y(o.sparsity), fill: col }, svg);
      const hit = el("rect", { x: ml + i * band, y: mt, width: band, height: ih, class: "hit" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(e,
        `<b>${esc(o.name)}</b><div>${esc(o.type)} · ${esc(o.cat)} · op ${i + 1}/${n}</div>` +
        row("input shape", o.shape.join(" × ")) + row("exact zeros", pct(o.sparsity)) +
        row("|x| ≤ 0.01", pct(o.near_zero)) + row("2:4-compliant groups", pct(o.two_four)) +
        row("fp16 dense → best", `${kb(o.dense16)} → ${kb(o.best16)}`)));
      hit.addEventListener("pointerleave", hideTip);
    });
    text(svg, ml, H - 8, "input of network", { class: "axis-label" });
    text(svg, w - mr, H - 8, "output", { class: "axis-label", "text-anchor": "end" });
    text(svg, ml + iw / 2, H - 8, `compute op, forward order (${n} ops)`, { class: "axis-label", "text-anchor": "middle" });
  }

  // ------------------------------------------------------------------ categories
  function renderCats(m) {
    const rowsH = 30, ml = 128, mr = 56;
    const { svg, w } = svgFor("cats", m.categories.length * rowsH + 26);
    const x = lin(0, 1, ml, w - mr);
    [0, 0.5, 1].forEach((t) => {
      el("line", { x1: x(t), x2: x(t), y1: 0, y2: m.categories.length * rowsH, class: t ? "gridline" : "baseline" }, svg);
      text(svg, x(t), m.categories.length * rowsH + 16, pct(t, 0), { class: "axis-label", "text-anchor": "middle" });
    });
    m.categories.forEach((c, i) => {
      const yy = i * rowsH, v = c.input_sparsity;
      text(svg, ml - 10, yy + rowsH / 2 + 4, `${c.cat}  ·  ${c.ops} op${c.ops === 1 ? "" : "s"}`, { "text-anchor": "end" });
      if (v != null && v > 0) {
        el("rect", { x: x(0), y: yy + 7, width: Math.max(2, x(v) - x(0)), height: rowsH - 14, rx: 3, fill: css(c.compute ? CAT_SLOT[c.cat] || "--other" : "--other") }, svg);
      }
      text(svg, Math.max(x(v || 0), x(0)) + 6, yy + rowsH / 2 + 4, v == null ? "n/a" : pct(v), { class: "val" });
      const hit = el("rect", { x: 0, y: yy, width: w, height: rowsH, class: "hit" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(e, `<b>${esc(c.cat)}</b>${row("ops", c.ops)}${row("input exact zeros", pct(v, 2))}${row("operand traffic", c.compute ? "yes" : "no")}`));
      hit.addEventListener("pointerleave", hideTip);
    });
  }

  // ------------------------------------------------------------------ format bars
  function renderFormats(m) {
    const dt = state.dtype, tr = m.traffic[dt];
    const rows = FMT.map(([k, label]) => [k, label, tr[k]]).concat([["best", "best lossless (per op)", tr.best]]);
    const rowsH = 32, ml = 150, mr = 120;
    const { svg, w } = svgFor("formats", rows.length * rowsH + 26);
    const max = Math.max(...rows.map((r) => r[2])) * 1.02;
    const x = lin(0, max, ml, w - mr);
    const ticks = niceTicks(max, 4);
    ticks.forEach((t) => {
      el("line", { x1: x(t), x2: x(t), y1: 0, y2: rows.length * rowsH, class: t ? "gridline" : "baseline" }, svg);
      text(svg, x(t), rows.length * rowsH + 16, (t / 1e6).toFixed(t / 1e6 < 10 ? 1 : 0) + " MB", { class: "axis-label", "text-anchor": "middle" });
    });
    el("line", { x1: x(tr.dense), x2: x(tr.dense), y1: 0, y2: rows.length * rowsH, stroke: css("--ink-2"), "stroke-dasharray": "3 3" }, svg);
    rows.forEach(([k, label, b], i) => {
      const yy = i * rowsH, rel = b / tr.dense - 1;
      const lossy = k === "two_four" && !(m.two_four >= 0.999999);
      text(svg, ml - 10, yy + rowsH / 2 + 4, label + (lossy ? " *" : ""), { "text-anchor": "end", class: k === "best" ? "strong" : "" });
      const bar = el("rect", { x: x(0), y: yy + 7, width: Math.max(2, x(b) - x(0)), height: rowsH - 14, rx: 3, fill: css(FMT_SLOT[k]) }, svg);
      if (lossy) bar.setAttribute("fill-opacity", "0.45");
      const relPct = Math.abs(100 * rel).toFixed(1);
      const relTxt = k === "dense" ? "" : ` · ${relPct === "0.0" ? "" : rel < 0 ? "−" : "+"}${relPct}%`;
      text(svg, x(b) + 6, yy + rowsH / 2 + 4, (b / 1e6).toFixed(2) + relTxt, { class: "val" });
      const hit = el("rect", { x: 0, y: yy, width: w, height: rowsH, class: "hit" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(e, `<b>${esc(label)} · ${dt}</b>${row("bytes / inference", mb(b))}${row("vs dense", k === "dense" ? "–" : (rel <= 0 ? "saves " : "costs ") + pct(Math.abs(rel)))}` +
        (k === "two_four" ? `<div>${lossy ? "Lossy here: only " + pct(m.two_four) + " of 4-groups already have ≥ 2 zeros." : "Lossless: every 4-group has ≥ 2 zeros."}</div>` : "")));
      hit.addEventListener("pointerleave", hideTip);
    });
    document.getElementById("formats-note").textContent =
      `Dashed line = dense. Values in MB per inference with the change vs dense. ` +
      (m.two_four >= 0.999999 ? "" : `* 2:4 has a fixed size but is lossless only where every 4-group already has ≥ 2 zeros (${pct(m.two_four)} of groups here), so it is shown faded and excluded from "best lossless".`);
  }

  function niceTicks(max, n) {
    const raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((s) => s * p).find((s) => s >= raw);
    const out = [];
    for (let t = 0; t <= max + 1e-9; t += step) out.push(t);
    return out;
  }

  // ------------------------------------------------------------------ break-even
  function renderBreakEven(m) {
    const dt = state.dtype, f = m.formats[dt], dense = f.coef.dense[0];
    const lines = [["bitmap", "bitmap"], ["csr", "CSR"], ["coo", "COO"], ["two_four", "2:4 (lossless only ≤ 50% density)"]];
    legend("legend-be", lines.map(([k, l]) => [l, css(FMT_SLOT[k]), "line"]).concat([["dense = 1.0", css("--ink-2"), "line"], [`measured density ${pct(m.density)}`, css("--ink"), "dash"]]));
    const H = 300, ml = 44, mr = 16, mt = 12, mb_ = 36;
    const { svg, w } = svgFor("breakeven", H);
    const x = lin(0, 1, ml, w - mr), y = lin(0, 2, H - mb_, mt);
    yAxis(svg, y, ml, w - mr, [0, 0.5, 1, 1.5, 2], (t) => t.toFixed(1) + "×");
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => text(svg, x(t), H - mb_ + 16, pct(t, 0), { class: "axis-label", "text-anchor": "middle" }));
    text(svg, ml + (w - ml - mr) / 2, H - 4, "activation density (non-zero fraction)", { class: "axis-label", "text-anchor": "middle" });
    const clipId = "clip-be";
    el("rect", { x: ml, y: mt, width: w - ml - mr, height: H - mt - mb_ }, el("clipPath", { id: clipId }, el("defs", {}, svg)));
    const g = el("g", { "clip-path": `url(#${clipId})` }, svg);
    el("line", { x1: x(0), x2: x(1), y1: y(1), y2: y(1), stroke: css("--ink-2"), "stroke-width": 1.5 }, g);
    const rel = (k, d) => (k === "two_four" ? f.coef.two_four[0] : f.coef[k][0] + f.coef[k][1] * d) / dense;
    lines.forEach(([k]) => {
      const d1 = k === "two_four" ? 0.5 : 1;
      el("line", { x1: x(0), y1: y(rel(k, 0)), x2: x(d1), y2: y(rel(k, d1)), stroke: css(FMT_SLOT[k]), "stroke-width": 2, "stroke-linecap": "round" }, g);
    });
    el("line", { x1: x(m.density), x2: x(m.density), y1: mt, y2: H - mb_, stroke: css("--ink"), "stroke-dasharray": "2 4", "stroke-width": 1.5 }, svg);
    // break-even points (labels staggered to avoid collisions)
    const pts = ["bitmap", "csr", "coo"].map((k) => [k, f.break_even[k]]).sort((a, b) => a[1] - b[1]);
    pts.forEach(([k, d], i) => {
      if (!(d > 0)) return;
      el("circle", { cx: x(d), cy: y(1), r: 5, fill: css(FMT_SLOT[k]), stroke: css("--surface"), "stroke-width": 2 }, svg);
      const lbl = `${k === "bitmap" ? "bitmap" : k.toUpperCase()} ${pct(d)}`;
      const anchor = x(d) > w - 90 ? "end" : "middle";
      text(svg, x(d), y(1) + 20 + i * 14, lbl, { class: "val", "text-anchor": anchor });
    });
    // crosshair
    const cross = el("line", { y1: mt, y2: H - mb_, stroke: css("--muted"), "stroke-width": 1, visibility: "hidden" }, svg);
    const hit = el("rect", { x: ml, y: mt, width: w - ml - mr, height: H - mt - mb_, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * w;
      const d = Math.min(1, Math.max(0, (px - ml) / (w - ml - mr)));
      cross.setAttribute("x1", x(d)); cross.setAttribute("x2", x(d)); cross.setAttribute("visibility", "visible");
      showTip(e, `<b>density ${pct(d)} · ${dt}</b>` + lines.map(([k, l]) =>
        row(`<span class="sw" style="background:${css(FMT_SLOT[k])}"></span>${esc(l.split(" ")[0])}`,
          k === "two_four" && d > 0.5 ? "lossy" : rel(k, d).toFixed(2) + "× dense")).join(""));
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  }

  // ------------------------------------------------------------------ sweep pareto
  function renderSweep(m) {
    const box = document.getElementById("sweep");
    const note = document.getElementById("sweep-note");
    const table = document.getElementById("sweep-table");
    if (!m.sweep) { box.textContent = "No sweep results for this model."; note.textContent = ""; table.innerHTML = ""; legend("legend-sweep", []); return; }
    const dt = state.dtype, key = dt + "_saving", s = m.sweep, bi = bestIndex(m, dt);
    note.textContent = `Calibrated per-layer magnitude thresholds at each target sparsity. Quality retained = ${s.metric === "perplexity" ? "dense perplexity / perplexity" : s.metric === "det_agreement_f1" ? "detection F1 agreement with the dense model" : "top-1 / dense top-1"}. ${s.samples}.`;
    const color = modelColor(m);
    legend("legend-sweep", [[m.name, color, "line"], ["other models", css("--other"), "line"], [`${Math.round(TOL * 100)}% quality loss`, css("--ink-2"), "dash"]]);
    const H = 330, ml = 48, mr = 16, mt = 14, mb_ = 38;
    const { svg, w } = svgFor("sweep", H);
    const allQ = MODELS.flatMap((o) => (o.sweep ? o.sweep.rows.map((r) => r.quality) : []));
    const ymax = Math.max(1.05, Math.min(1.2, Math.max(...allQ) + 0.02));
    const x = lin(0, 1, ml, w - mr), y = lin(0, ymax, H - mb_, mt);
    yAxis(svg, y, ml, w - mr, [0, 0.25, 0.5, 0.75, 1], (t) => pct(t, 0));
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => text(svg, x(t), H - mb_ + 16, pct(t, 0), { class: "axis-label", "text-anchor": "middle" }));
    text(svg, ml + (w - ml - mr) / 2, H - 4, `estimated activation operand traffic saved (${dt}, best lossless format)`, { class: "axis-label", "text-anchor": "middle" });
    text(svg, 4, mt - 2, "quality retained vs dense", { class: "axis-label" });
    el("line", { x1: x(0), x2: x(1), y1: y(1 - TOL), y2: y(1 - TOL), stroke: css("--ink-2"), "stroke-dasharray": "5 4" }, svg);
    const path = (rows) => rows.map((r, i) => `${i ? "L" : "M"}${x(r[key]).toFixed(1)},${y(r.quality).toFixed(1)}`).join("");
    MODELS.forEach((o) => { if (o !== m && o.sweep) el("path", { d: path(o.sweep.rows), fill: "none", stroke: css("--other"), "stroke-width": 1.5 }, svg); });
    el("path", { d: path(s.rows), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    if (bi != null) {
      const b = s.rows[bi];
      el("circle", { cx: x(b[key]), cy: y(b.quality), r: 10, fill: "none", stroke: css("--ink"), "stroke-width": 2 }, svg);
      // put the note on the side away from the curve's next point
      const lx = x(b[key]), nxt = s.rows[bi + 1];
      const right = nxt ? x(nxt[key]) < lx : lx < w * 0.6;
      text(svg, lx + (right ? 16 : -16), y(b.quality) + 30, `≤ ${Math.round(TOL * 100)}% loss: ${pct(b[key])} saved`, { class: "strong", "text-anchor": right ? "start" : "end" });
      text(svg, lx + (right ? 16 : -16), y(b.quality) + 45, `target ${b.target.toFixed(2)}, achieved ${pct(b.achieved)}`, { class: "val", "text-anchor": right ? "start" : "end" });
    }
    s.rows.forEach((r, i) => {
      el("circle", { cx: x(r[key]), cy: y(r.quality), r: 4.5, fill: color, stroke: css("--surface"), "stroke-width": 2 }, svg);
      const hit = el("circle", { cx: x(r[key]), cy: y(r.quality), r: 12, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(e, `<b>${esc(m.name)} · target ${r.target.toFixed(2)}</b>` +
        row("achieved sparsity", pct(r.achieved)) + row(esc(s.metric_label), fmtMetric(s.metric, r.value)) +
        row("quality retained", pct(r.quality)) + row("fp16 traffic saved", pct(r.fp16_saving)) + row("int8 traffic saved", pct(r.int8_saving)) +
        (i === bi ? `<div>Largest ${dt} saving within ${Math.round(TOL * 100)}% of dense quality.</div>` : "")));
      hit.addEventListener("pointerleave", hideTip);
    });
    table.innerHTML = `<thead><tr><th>target</th><th class="num">achieved sparsity</th><th class="num">${esc(s.metric_label)}</th><th class="num">quality retained</th><th class="num">fp16 saved</th><th class="num">int8 saved</th></tr></thead><tbody>` +
      s.rows.map((r, i) => `<tr class="${i === bi ? "mark" : ""}"><td>${r.target.toFixed(2)}${i === bi ? " ◀ ≤ 1%" : ""}</td><td class="num">${pct(r.achieved)}</td><td class="num">${fmtMetric(s.metric, r.value)}</td><td class="num">${pct(r.quality)}</td><td class="num">${pct(r.fp16_saving)}</td><td class="num">${pct(r.int8_saving)}</td></tr>`).join("") + "</tbody>";
  }
  const fmtMetric = (metric, v) => (metric === "perplexity" ? v.toFixed(2) : pct(v));

  // ------------------------------------------------------------------ selection + wiring
  const picker = document.getElementById("picker");
  picker.innerHTML = MODELS.map((m) => `<button type="button" data-key="${esc(m.key)}" aria-pressed="false">${esc(m.name)}</button>`).join("");
  picker.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) select(b.dataset.key); });
  document.getElementById("dtype").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.dtype = b.dataset.dtype;
    document.querySelectorAll("#dtype button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderModel();
  });
  document.querySelectorAll("#overview-table tbody tr").forEach((tr) => tr.addEventListener("click", () => select(tr.dataset.model, true)));

  function select(key, scroll) {
    if (!byKey(key)) return;
    state.key = key;
    if (location.hash.slice(1) !== key) history.replaceState(null, "", "#" + key);
    picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.key === key)));
    document.querySelectorAll("#overview-table tbody tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.model === key));
    renderHeatmap();
    renderModel();
    if (scroll) document.getElementById("model").scrollIntoView({ behavior: "smooth", block: "start" });
  }
  function renderModel() {
    const m = byKey(state.key);
    if (!m.traffic) return renderSweep(m);
    renderMeta(m); renderOps(m); renderCats(m); renderFormats(m); renderBreakEven(m); renderSweep(m);
  }
  function renderAll() { renderHeatmap(); renderModel(); }

  let t;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(renderAll, 120); });
  window.addEventListener("hashchange", () => select(location.hash.slice(1)));
  setThemeLabel();
  select(byKey(location.hash.slice(1)) ? location.hash.slice(1) : MODELS[0].key);
})();
