/* UI for the sporadic decentralized learning simulator (sim.js). */
(function () {
  "use strict";
  const Sim = window.SpodSim;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const form = document.getElementById("controls");
  const PLAY_SECONDS = 25;          // whole run at 1x

  // Both presets have heterogeneous data, compute and links; they differ
  // only in the graph (same node layout, one-way links for Spod-GT).
  const BASE = { m: 12, zeta: 1.0, Hc: 10, Hl: 10, tau: 4, c: 5, seed: 9,
                 diminishing: false, increasing: false };
  const PRESETS = {
    undirected: { ...BASE, graph: "Random" },
    directed: { ...BASE, graph: "Directed Random" },
  };

  let run = null;        // result of Sim.simulate
  let t = 0;             // current wall-clock time of the animation
  let playing = true;
  let lastFrame = null;
  const views = {};      // per scheme: svg elements, canvas

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // ------------------------------------------------------------ form
  function readForm() {
    const f = new FormData(form);
    return {
      graph: f.get("graph"), m: +f.get("m"), zeta: +f.get("zeta"), Hc: +f.get("Hc"),
      Hl: +f.get("Hl"), tau: +f.get("tau"), c: +f.get("c"),
      seed: Math.max(1, Math.round(+f.get("seed") || 1)),
      diminishing: form.elements.diminishing.checked,
      increasing: form.elements.increasing.checked,
    };
  }

  function writeForm(cfg) {
    for (const [k, v] of Object.entries(cfg)) {
      const el = form.elements[k];
      if (el.type === "checkbox") el.checked = v; else el.value = v;
    }
    syncOutputs();
  }

  function syncOutputs() {
    const e = form.elements;
    e.m_out.value = e.m.value;
    const z = +e.zeta.value;
    e.zeta_out.value = z === 0 ? "IID" : `ζ = ${z.toFixed(1)}`;
    e.Hc_out.value = e.Hc.value === "1" ? "equal" : e.Hc.value + "×";
    e.Hl_out.value = e.Hl.value === "1" ? "equal" : e.Hl.value + "×";
    e.tau_out.value = e.tau.value;
    e.c_out.value = e.c.value + (e.c.value === "1" ? " step" : " steps");
  }

  function markPreset() {
    // highlight the preset button while the setup still matches it
    // (the schedules are a separate choice and do not count)
    const cfg = readForm();
    form.querySelectorAll("[data-preset]").forEach((b) => {
      const p = PRESETS[b.dataset.preset];
      b.classList.toggle("active", Object.keys(p).every((k) =>
        k === "diminishing" || k === "increasing" || p[k] === cfg[k]));
    });
  }

  function rerun() { markPreset(); start(readForm()); }

  // any change re-runs the simulation (sliders on release)
  form.addEventListener("input", syncOutputs);
  form.addEventListener("change", rerun);
  form.addEventListener("submit", (ev) => { ev.preventDefault(); rerun(); });
  form.querySelectorAll("[data-preset]").forEach((btn) =>
    btn.addEventListener("click", () => {
      // keep the user's schedule choices when switching presets
      const { diminishing, increasing } = readForm();
      writeForm({ ...PRESETS[btn.dataset.preset], diminishing, increasing });
      rerun();
    }));
  // the switch in the 1% row is a shortcut for the "Increasing participation" checkbox
  const incToggle = document.getElementById("inc-toggle");
  incToggle.addEventListener("change", (ev) => {
    ev.stopPropagation();
    form.elements.increasing.checked = incToggle.checked;
    rerun();
  });
  document.getElementById("dice").addEventListener("click", () => {
    form.elements.seed.value = 1 + Math.floor(Math.random() * 9999);
    rerun();
  });

  // ------------------------------------------------------------ network
  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (parent) parent.appendChild(el);
    return el;
  }

  function buildNetwork(svg, scheme) {
    svg.replaceChildren();
    const g = run.graph, m = g.m;
    const scale = Math.min(1, Math.sqrt(12 / m));
    const defs = svgEl("defs", {}, svg);
    const arrow = (id, cls) => {
      const mk = svgEl("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 5,
        markerHeight: 5, orient: "auto-start-reverse" }, defs);
      svgEl("path", { d: "M0,0 L10,5 L0,10 z", class: cls }, mk);
    };
    if (g.directed) {
      arrow(`arr-${scheme}`, "arrowhead");
      arrow(`arr-${scheme}-on`, `arrowhead on ${scheme}`);
    }
    const edgeLayer = svgEl("g", {}, svg);
    const nodeLayer = svgEl("g", {}, svg);
    const pos = g.pos;
    const nodeR = run.s.map((s) => (0.05 + 0.06 * s) * scale);

    const edges = g.edges.map((e, k) => {
      const [x1, y1] = pos[e.from], [x2, y2] = pos[e.to];
      const w = (0.008 + 0.022 * run.b[k]) * scale;
      let el;
      if (g.directed) {
        // shorten to the node rims; bend if the reverse arc also exists
        const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
        const ux = dx / len, uy = dy / len;
        const sx = x1 + ux * nodeR[e.from], sy = y1 + uy * nodeR[e.from];
        const ex = x2 - ux * (nodeR[e.to] + 0.01), ey = y2 - uy * (nodeR[e.to] + 0.01);
        const both = g.adj[e.from][e.to];
        const bend = both ? 0.12 * len : 0;
        const mx = (sx + ex) / 2 - uy * bend, my = (sy + ey) / 2 + ux * bend;
        el = svgEl("path", { d: `M${sx},${sy} Q${mx},${my} ${ex},${ey}`, class: "edge",
          "stroke-width": w, fill: "none", "marker-end": `url(#arr-${scheme})` }, edgeLayer);
      } else {
        el = svgEl("line", { x1, y1, x2, y2, class: "edge", "stroke-width": w }, edgeLayer);
      }
      return el;
    });
    const nodes = pos.map(([x, y], i) =>
      svgEl("circle", { cx: x, cy: y, r: nodeR[i], class: "node idle",
        "stroke-width": 0.012 * scale }, nodeLayer));
    return { edges, nodes, state: { nodes: [], edges: [] } };
  }

  /** What every client and link is doing at time t in this scheme. */
  function activity(trace, time) {
    const R = trace.rounds;
    // binary search the round containing `time`
    let lo = 1, hi = R.length - 1;
    if (time >= R[hi].t1) return { k: hi, done: true };
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (R[mid].t1 <= time) lo = mid + 1; else hi = mid;
    }
    return { k: lo, done: false };
  }

  function drawNetwork(scheme, time) {
    const v = views[scheme], trace = run[scheme], g = run.graph;
    const { k, done } = activity(trace, time);
    const r = trace.rounds[k];
    const m = g.m, E = g.edges.length;
    const nodeState = new Array(m).fill("idle");
    const edgeOn = new Array(E).fill(false);
    if (!done) {
      if (time < r.tComp) {
        if (scheme === "same") {
          for (let i = 0; i < m; i++)
            nodeState[i] = time - r.t0 < run.cfg.tau / run.s[i] ? "computing" : "waiting";
        } else {
          const q = Math.min(r.slots.length - 1, Math.floor((time - r.t0) / r.slotLen));
          for (let i = 0; i < m; i++) nodeState[i] = r.slots[q][i] ? "computing" : "idle";
        }
      } else {
        for (let e = 0; e < E; e++) {
          if (scheme === "same") edgeOn[e] = time - r.tComp < run.cfg.c / run.b[e];
          else edgeOn[e] = r.active[e];
        }
      }
    }
    for (let i = 0; i < m; i++)
      if (v.net.state.nodes[i] !== nodeState[i]) {
        v.net.nodes[i].setAttribute("class", `node ${nodeState[i]} ${scheme}`);
        v.net.state.nodes[i] = nodeState[i];
      }
    for (let e = 0; e < E; e++)
      if (v.net.state.edges[e] !== edgeOn[e]) {
        v.net.edges[e].setAttribute("class", edgeOn[e] ? `edge on ${scheme}` : "edge");
        if (g.directed)
          v.net.edges[e].setAttribute("marker-end",
            `url(#arr-${scheme}${edgeOn[e] ? "-on" : ""})`);
        v.net.state.edges[e] = edgeOn[e];
      }

    // status line
    const computing = nodeState.filter((s) => s === "computing").length;
    const waiting = nodeState.filter((s) => s === "waiting").length;
    const links = edgeOn.filter(Boolean).length;
    let phase;
    if (done) phase = "finished";
    else if (time < r.tComp)
      phase = `${computing} computing` + (waiting ? `, ${waiting} waiting` : "");
    else phase = `${links} link${links === 1 ? "" : "s"} in use`;
    const err = currentError(trace, time).opt / run.e0;
    const part = scheme === "prop" && run.cfg.increasing
      ? ` · participation ${Math.round(100 * r.dMean)}%` : "";
    v.status.textContent = `round ${k} · ${phase}${part} · error ${+(100 * err).toPrecision(2)}% of initial`;
  }

  // ------------------------------------------------------------ models
  function interpModels(trace, time) {
    const { k, done } = activity(trace, time);
    const R = trace.rounds;
    if (done) return R[k].x;
    const a = R[k - 1].x, b = R[k].x, r = R[k];
    const f = Math.max(0, Math.min(1, (time - r.t0) / (r.t1 - r.t0)));
    return a.map((p, i) => [p[0] + f * (b[i][0] - p[0]), p[1] + f * (b[i][1] - p[1])]);
  }

  function currentError(trace, time) {
    const { k, done } = activity(trace, time);
    const R = trace.rounds;
    if (done) return R[k];
    const r = R[k], f = Math.max(0, Math.min(1, (time - r.t0) / (r.t1 - r.t0)));
    const lerp = (a, b) => Math.exp(Math.log(a) + f * (Math.log(b) - Math.log(a)));
    return { opt: lerp(R[k - 1].opt, r.opt), cons: lerp(R[k - 1].cons, r.cons) };
  }

  let modelBounds = null;
  function computeModelBounds() {
    const p = run.problem;
    const pts = p.localOpt.concat(p.theta0, [p.opt]);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y] of pts) {
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const span = Math.max(x1 - x0, y1 - y0) * 1.15;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    modelBounds = { x0: cx - span / 2, y0: cy - span / 2, span };
  }

  function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawModels(scheme, time) {
    const { ctx, w, h } = fitCanvas(views[scheme].models);
    const p = run.problem, B = modelBounds;
    const X = (x) => ((x - B.x0) / B.span) * w;
    const Y = (y) => h - ((y - B.y0) / B.span) * h;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

    // local optima
    ctx.strokeStyle = css("--muted"); ctx.lineWidth = 1.5;
    for (const [x, y] of p.localOpt) {
      const px = X(x), py = Y(y), s = 4;
      ctx.beginPath(); ctx.moveTo(px - s, py - s); ctx.lineTo(px + s, py + s);
      ctx.moveTo(px - s, py + s); ctx.lineTo(px + s, py - s); ctx.stroke();
    }
    // client models
    const th = interpModels(run[scheme], time);
    const col = css(scheme === "same" ? "--same" : "--prop");
    ctx.fillStyle = col; ctx.globalAlpha = 0.85;
    th.forEach(([x, y], i) => {
      ctx.beginPath(); ctx.arc(X(x), Y(y), 2.5 + 3 * run.s[i], 0, 2 * Math.PI); ctx.fill();
    });
    ctx.globalAlpha = 1;
    // average model
    const mx = th.reduce((a, q) => a + q[0], 0) / th.length;
    const my = th.reduce((a, q) => a + q[1], 0) / th.length;
    ctx.fillStyle = css("--ink");
    ctx.beginPath();
    const d = 5, px = X(mx), py = Y(my);
    ctx.moveTo(px, py - d); ctx.lineTo(px + d, py); ctx.lineTo(px, py + d); ctx.lineTo(px - d, py);
    ctx.closePath(); ctx.fill();
    // global optimum
    ctx.font = "18px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillStyle = css("--ink");
    ctx.fillText("★", X(p.opt[0]), Y(p.opt[1]));
  }

  // ------------------------------------------------------------ charts
  function drawChart(canvas, key, time) {
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 46, r: 10, t: 8, b: 28 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const series = ["same", "prop"].map((s) => run[s].rounds);
    let lo = Infinity, hi = 0;
    for (const R of series) for (const r of R) {
      const v = r[key] / run.e0;
      if (v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
    lo = Math.max(lo, 1e-6);
    const d0 = Math.floor(Math.log10(lo)), d1 = Math.ceil(Math.log10(hi));
    const X = (tt) => pad.l + (tt / run.tEnd) * pw;
    const Y = (v) => pad.t + ((d1 - Math.log10(Math.max(v, 10 ** d0))) / (d1 - d0 || 1)) * ph;

    ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = css("--muted");
    ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const step = Math.max(1, Math.ceil((d1 - d0) / 5));
    for (let d = d0; d <= d1; d += step) {
      const y = Y(10 ** d);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      const pct = 100 * 10 ** d;
      ctx.fillText(pct >= 1e-3 ? `${+pct.toPrecision(1)}%` : `1e${d + 2}%`, pad.l - 6, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let k = 0; k <= 4; k++) {
      const tt = (run.tEnd * k) / 4;
      ctx.textAlign = k === 0 ? "left" : k === 4 ? "right" : "center";
      ctx.fillText(Math.round(tt), X(tt), h - pad.b + 6);
    }
    ctx.textAlign = "center";
    ctx.fillText("time (steps of the fastest client)", pad.l + pw / 2, h - 13);

    if (key === "opt") {   // 5% target (headline)
      ctx.setLineDash([3, 4]); ctx.strokeStyle = css("--muted");
      const y = Y(0.05);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.setLineDash([]);
    }
    ["same", "prop"].forEach((s, n) => {
      const R = series[n];
      ctx.strokeStyle = css(s === "same" ? "--same" : "--prop");
      ctx.lineWidth = 2.2; ctx.beginPath();
      ctx.moveTo(X(0), Y(R[0][key] / run.e0));
      for (let k = 1; k < R.length; k++) {
        if (R[k].t1 > time) {
          ctx.lineTo(X(time), Y(currentError(run[s], time)[key] / run.e0));
          break;
        }
        ctx.lineTo(X(R[k].t1), Y(R[k][key] / run.e0));
      }
      ctx.stroke();
    });
    // time cursor
    ctx.strokeStyle = css("--ink2"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(time), pad.t); ctx.lineTo(X(time), pad.t + ph); ctx.stroke();
  }

  // ------------------------------------------------------------ stats
  function writeStats() {
    const fmt = (x) => Math.round(x).toLocaleString();
    const set = (id, txt, cls) => {
      const el = document.getElementById(id);
      el.textContent = txt; el.className = cls || "";
    };
    for (const [pct, key] of [[0.05, "t5"], [0.01, "t1"]]) {
      const ts = run.timeToTarget(run.same, pct * run.e0);
      const tp = run.timeToTarget(run.prop, pct * run.e0);
      set(`${key}-same`, isFinite(ts) ? fmt(ts) : "–");
      if (isFinite(tp)) set(`${key}-prop`, fmt(tp));
      else set(`${key}-prop`, run.cfg.increasing ? "needs a longer run"
                                                 : "requires increasing participation", "need");
      set(`${key}-x`, isFinite(ts) && isFinite(tp)
        ? (ts >= tp ? `${(ts / tp).toFixed(1)}× faster` : `${(tp / ts).toFixed(1)}× slower`) : "", "x");
    }
    incToggle.checked = run.cfg.increasing;
    // right after "requires increasing participation", a short label avoids saying it twice
    document.getElementById("inc-label").textContent =
      !run.cfg.increasing && !isFinite(run.timeToTarget(run.prop, 0.01 * run.e0))
        ? "turn on" : "Increasing participation";
    const directed = run.graph.directed;
    document.getElementById("same-title").textContent = `Baseline · ${directed ? "AB/Push-Pull" : "DFedAvg"}`;
    document.getElementById("prop-title").textContent = `Ours · ${directed ? "Spod-GT" : "DSpodFL"}`;
  }

  /** Average share of compute capacity in use over the compute phases up to `time`. */
  function utilization(trace, time) {
    let busy = 0, span = 0;
    for (let k = 1; k < trace.rounds.length; k++) {
      const r = trace.rounds[k];
      if (r.t0 >= time) break;
      const len = Math.min(time, r.tComp) - r.t0;
      if (len <= 0) continue;
      busy += r.util * len; span += len;
    }
    return span > 0 ? busy / span : null;
  }

  function writeUtilization() {
    for (const s of ["same", "prop"]) {
      const u = utilization(run[s], Math.max(t, 1e-9));
      // shown as idle share: the capacity a scheme leaves unused
      document.getElementById(`u-${s}`).textContent = u === null ? "–" : `${Math.round(100 * (1 - u))}%`;
    }
  }

  // ------------------------------------------------------------ loop
  const scrub = document.getElementById("scrub");
  const clock = document.getElementById("clock");
  const playBtn = document.getElementById("play");

  function render() {
    for (const s of ["same", "prop"]) { drawNetwork(s, t); drawModels(s, t); }
    drawChart(document.getElementById("chart-opt"), "opt", t);
    drawChart(document.getElementById("chart-cons"), "cons", t);
    writeUtilization();
    scrub.value = Math.round((1000 * t) / run.tEnd);
    clock.textContent = `t = ${Math.round(t)}`;
  }

  function frame(ts) {
    if (lastFrame !== null && playing && run) {
      const speed = +document.getElementById("speed").value;
      t = Math.min(run.tEnd, t + ((ts - lastFrame) / 1000) * (run.tEnd / PLAY_SECONDS) * speed);
      if (t >= run.tEnd) setPlaying(false);
      render();
    }
    lastFrame = ts;
    requestAnimationFrame(frame);
  }

  function setPlaying(on) {
    playing = on;
    playBtn.textContent = on ? "❚❚" : "▶";
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
  }
  playBtn.addEventListener("click", () => {
    if (!playing && t >= run.tEnd) t = 0;
    setPlaying(!playing);
  });
  scrub.addEventListener("input", () => { t = (scrub.value / 1000) * run.tEnd; render(); });

  function start(cfg) {
    run = Sim.simulate(cfg);
    for (const card of document.querySelectorAll(".card")) {
      const s = card.dataset.scheme;
      views[s] = {
        net: buildNetwork(card.querySelector(".net"), s),
        models: card.querySelector(".models"),
        status: card.querySelector(".status"),
      };
    }
    computeModelBounds();
    writeStats();
    t = 0;
    setPlaying(true);
    render();
  }

  new ResizeObserver(() => run && render()).observe(document.querySelector(".results"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => run && render());

  writeForm(PRESETS.undirected);
  rerun();
  requestAnimationFrame(frame);
})();
