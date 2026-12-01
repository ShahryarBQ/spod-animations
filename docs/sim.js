/*
 * Sporadic decentralized learning simulator.
 *
 * Two schemes on the same network, data and resources:
 *   same work     every round, every client takes tau gradient steps and
 *                 every link is used once; the round lasts as long as the
 *                 slowest client and the slowest link need (prior work).
 *   proportional  the round lasts tau + c (the fastest client's pace); in
 *                 each of the tau slots client i takes a step with
 *                 probability s_i, and link e is used with probability b_e
 *                 (DSpodFL on undirected graphs, Spod-GT on directed ones).
 *
 * Undirected graphs use DGD-style updates with Metropolis-Hastings mixing;
 * directed graphs use push-pull gradient tracking (A row-stochastic,
 * B column-stochastic).
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------ random
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeRng(seed) {
    const u = mulberry32(seed);
    let spare = null;
    return {
      uniform: u,
      normal() {
        if (spare !== null) { const s = spare; spare = null; return s; }
        let a, b, r;
        do { a = 2 * u() - 1; b = 2 * u() - 1; r = a * a + b * b; }
        while (r >= 1 || r === 0);
        const f = Math.sqrt(-2 * Math.log(r) / r);
        spare = b * f;
        return a * f;
      },
      shuffle(arr) {
        for (let i = arr.length - 1; i > 0; i--) {
          const j = Math.floor(u() * (i + 1));
          [arr[i], arr[j]] = [arr[j], arr[i]];
        }
        return arr;
      },
    };
  }

  // ------------------------------------------------------------ graphs
  const GRAPHS = {
    Cycle: false, Path: false, Star: false, Wheel: false, Complete: false,
    Random: false, "Directed Wheel": true, "Directed Random": true,
  };

  function zeros(m) {
    return Array.from({ length: m }, () => new Array(m).fill(false));
  }

  function reachableAll(adj, transpose) {
    const m = adj.length, seen = new Array(m).fill(false), stack = [0];
    seen[0] = true;
    while (stack.length) {
      const i = stack.pop();
      for (let j = 0; j < m; j++) {
        const e = transpose ? adj[i][j] : adj[j][i];   // edge i -> j ?
        if (e && !seen[j]) { seen[j] = true; stack.push(j); }
      }
    }
    return seen.every(Boolean);
  }

  function stronglyConnected(adj) {
    return reachableAll(adj, false) && reachableAll(adj, true);
  }

  function circle(n, r = 1, phase = -Math.PI / 2) {
    return Array.from({ length: n }, (_, k) => {
      const a = phase + (2 * Math.PI * k) / n;
      return [r * Math.cos(a), r * Math.sin(a)];
    });
  }

  function randomPositions(m, rng) {
    // random geometric graph in [-1, 1]^2; grow the radius until connected
    const pos = Array.from({ length: m }, () =>
      [2 * rng.uniform() - 1, 2 * rng.uniform() - 1]);
    let r = 2 * Math.sqrt((1.6 * Math.log(m)) / (Math.PI * m));
    for (;;) {
      const adj = zeros(m);
      for (let i = 0; i < m; i++)
        for (let j = i + 1; j < m; j++)
          if (Math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) <= r)
            adj[i][j] = adj[j][i] = true;
      if (stronglyConnected(adj)) {
        // stretch the drawing to fill [-1, 1]^2 (keeps the aspect ratio)
        const xs = pos.map((p) => p[0]), ys = pos.map((p) => p[1]);
        const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
        const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
        const half = Math.max(Math.max(...xs) - Math.min(...xs),
                              Math.max(...ys) - Math.min(...ys)) / 2 || 1;
        return { pos: pos.map(([x, y]) => [(x - cx) / half, (y - cy) / half]), adj };
      }
      r *= 1.1;
    }
  }

  /** adj[i][j] === true means client i receives from client j (j -> i). */
  function makeGraph(name, m, rng) {
    let adj = zeros(m), pos;
    const link = (i, j) => { adj[i][j] = adj[j][i] = true; };
    switch (name) {
      case "Cycle":
        for (let i = 0; i < m; i++) link(i, (i + 1) % m);
        pos = circle(m);
        break;
      case "Path":
        for (let i = 0; i < m - 1; i++) link(i, i + 1);
        // gentle arc so the path fits the panel
        pos = Array.from({ length: m }, (_, i) => {
          const a = Math.PI * (0.15 + (0.7 * i) / (m - 1));
          return [-Math.cos(a) * 1.05, 0.55 - Math.sin(a) * 1.2];
        });
        break;
      case "Complete":
        for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) link(i, j);
        pos = circle(m);
        break;
      case "Star":
      case "Wheel":
      case "Directed Wheel":
        pos = [[0, 0]].concat(circle(m - 1));
        if (name === "Star") {
          for (let i = 1; i < m; i++) link(0, i);
        } else if (name === "Wheel") {
          for (let i = 1; i < m; i++) { link(0, i); link(i, (i % (m - 1)) + 1); }
        } else {
          // hub -> every rim client, rim ring i -> i+1, every other rim
          // client -> hub
          for (let k = 0; k < m - 1; k++) {
            const i = k + 1, next = ((k + 1) % (m - 1)) + 1;
            adj[next][i] = true;
            adj[i][0] = true;
            if (k % 2 === 0) adj[0][i] = true;
          }
        }
        break;
      case "Random": {
        const g = randomPositions(m, rng);
        adj = g.adj; pos = g.pos;
        break;
      }
      case "Directed Random": {
        const g = randomPositions(m, rng);
        pos = g.pos;
        // directed ring in angular order guarantees strong connectivity
        const cx = pos.reduce((s, p) => s + p[0], 0) / m;
        const cy = pos.reduce((s, p) => s + p[1], 0) / m;
        const order = pos.map((p, i) => [Math.atan2(p[1] - cy, p[0] - cx), i])
          .sort((a, b) => a[0] - b[0]).map((x) => x[1]);
        for (let k = 0; k < m; k++) adj[order[(k + 1) % m]][order[k]] = true;
        for (let i = 0; i < m; i++)
          for (let j = i + 1; j < m; j++) {
            if (!g.adj[i][j]) continue;
            const r = rng.uniform();
            if (r < 0.5) { adj[i][j] = adj[j][i] = true; }
            else if (r < 0.75) adj[i][j] = true;
            else adj[j][i] = true;
          }
        break;
      }
      default:
        throw new Error("unknown graph " + name);
    }
    const directed = GRAPHS[name];
    // edge list: undirected {i, j} once; directed {from, to} per arc
    const edges = [];
    for (let i = 0; i < m; i++)
      for (let j = 0; j < m; j++) {
        if (!adj[i][j] || i === j) continue;
        if (directed) edges.push({ from: j, to: i });
        else if (i < j) edges.push({ from: i, to: j });
      }
    return { name, m, directed, adj, pos, edges };
  }

  // ------------------------------------------------------------ problem
  /**
   * Synthetic least squares in 2-D (so models can be drawn): client i has
   * n samples y = a^T theta_i^* + noise with theta_i^* = center + zeta u_i,
   * F_i(theta) = 1/(2n) ||A_i theta - y_i||^2. Gradients are full-batch:
   * grad_i(theta) = H_i theta - r_i.
   */
  function makeProblem(m, zeta, rng, n = 20) {
    const center = [2.2, 1.4];
    const H = [], r = [], localOpt = [], theta0 = [];
    let L = 0;
    for (let i = 0; i < m; i++) {
      const sc = [0.5 + rng.uniform(), 0.5 + rng.uniform()];
      const opt = [center[0] + zeta * rng.normal(),
                   center[1] + zeta * rng.normal()];
      const h = [0, 0, 0], rr = [0, 0];       // h = [h00, h01, h11]
      for (let k = 0; k < n; k++) {
        const a0 = rng.normal() * sc[0], a1 = rng.normal() * sc[1];
        const y = a0 * opt[0] + a1 * opt[1] + 0.1 * rng.normal();
        h[0] += a0 * a0; h[1] += a0 * a1; h[2] += a1 * a1;
        rr[0] += a0 * y; rr[1] += a1 * y;
      }
      for (let k = 0; k < 3; k++) h[k] /= n;
      rr[0] /= n; rr[1] /= n;
      H.push(h); r.push(rr); localOpt.push(opt);
      const tr = h[0] + h[2], det = h[0] * h[2] - h[1] * h[1];
      L = Math.max(L, tr / 2 + Math.sqrt(Math.max(tr * tr / 4 - det, 0)));
      theta0.push([0.8 * rng.normal(), 0.8 * rng.normal()]);
    }
    // global optimum: (sum H_i)^{-1} sum r_i
    const s = [0, 0, 0], t = [0, 0];
    for (let i = 0; i < m; i++) {
      s[0] += H[i][0]; s[1] += H[i][1]; s[2] += H[i][2];
      t[0] += r[i][0]; t[1] += r[i][1];
    }
    const det = s[0] * s[2] - s[1] * s[1];
    const opt = [(s[2] * t[0] - s[1] * t[1]) / det,
                 (s[0] * t[1] - s[1] * t[0]) / det];
    return { m, H, r, localOpt, opt, theta0, L };
  }

  function grad(p, i, th) {
    const h = p.H[i];
    return [h[0] * th[0] + h[1] * th[1] - p.r[i][0],
            h[1] * th[0] + h[2] * th[1] - p.r[i][1]];
  }

  function errors(p, th) {
    const m = th.length;
    let bx = 0, by = 0;
    for (const t of th) { bx += t[0]; by += t[1]; }
    bx /= m; by /= m;
    let cons = 0;
    for (const t of th) cons += (t[0] - bx) ** 2 + (t[1] - by) ** 2;
    return { opt: (bx - p.opt[0]) ** 2 + (by - p.opt[1]) ** 2, cons: cons / m };
  }

  const copy = (th) => th.map((t) => [t[0], t[1]]);

  // ------------------------------------------------------------ resources
  /** Client speeds: log-spaced from 1 (fastest) to 1/H, shuffled. */
  function clientSpeeds(m, H, rng) {
    const order = rng.shuffle(Array.from({ length: m }, (_, i) => i));
    return order.map((k) => Math.pow(H, -k / Math.max(m - 1, 1)));
  }

  /** Link speeds: log-uniform in [1/H, 1], fastest link scaled to 1. */
  function linkSpeeds(nEdges, H, rng) {
    const b = Array.from({ length: nEdges }, () => Math.pow(H, -rng.uniform()));
    const mx = Math.max(...b, 1e-12);
    return b.map((v) => v / mx);
  }

  // ------------------------------------------------------------ mixing
  function mixingWeights(g) {
    const m = g.m;
    if (!g.directed) {
      const deg = g.adj.map((row) => row.filter(Boolean).length);
      // per edge Metropolis weight r_ij
      return g.edges.map((e) => 1 / (1 + Math.max(deg[e.from], deg[e.to])));
    }
    const indeg = g.adj.map((row) => row.filter(Boolean).length);
    const outdeg = new Array(m).fill(0);
    for (const e of g.edges) outdeg[e.from]++;
    // push-pull: a (receiver-chosen, rows sum to 1), b (sender-chosen,
    // columns sum to 1)
    return g.edges.map((e) => ({
      a: 1 / (1 + indeg[e.to]), b: 1 / (1 + outdeg[e.from]),
    }));
  }

  /** Undirected gossip over the active edges (DSpodFL Eq. 2). */
  function gossip(th, g, w, active) {
    const out = copy(th);
    g.edges.forEach((e, k) => {
      if (!active[k]) return;
      const i = e.from, j = e.to, r = w[k];
      const dx = th[j][0] - th[i][0], dy = th[j][1] - th[i][1];
      out[i][0] += r * dx; out[i][1] += r * dy;
      out[j][0] -= r * dx; out[j][1] -= r * dy;
    });
    return out;
  }

  /** Push-pull mixing of x (row-stochastic) and y (column-stochastic)
   *  over the active arcs (Spod-GT Eq. 2). */
  function pushPull(x, y, g, w, active) {
    const nx = copy(x), ny = copy(y);
    g.edges.forEach((e, k) => {
      if (!active[k]) return;
      const i = e.to, j = e.from, a = w[k].a, b = w[k].b;
      nx[i][0] += a * (x[j][0] - x[i][0]); nx[i][1] += a * (x[j][1] - x[i][1]);
      ny[i][0] += b * y[j][0]; ny[i][1] += b * y[j][1];
      ny[j][0] -= b * y[j][0]; ny[j][1] -= b * y[j][1];
    });
    return [nx, ny];
  }

  // ------------------------------------------------------------ schemes
  /**
   * Run one scheme for up to `maxRounds` rounds or until time `tEnd`.
   * Returns a trace of rounds for the animation: timing, which clients
   * computed in which slot, which links were used, and the models after
   * the round.
   */
  function runScheme(kind, cfg, g, p, s, b, rng) {
    const { tau, c } = cfg;
    const m = g.m, w = mixingWeights(g), E = g.edges.length;
    const sMin = Math.min(...s), bMin = E ? Math.min(...b) : 1;
    const same = kind === "same";
    const lr0 = (g.directed ? 0.12 : 0.2) / p.L;
    const commTime = same ? c / bMin : c;
    const ones = new Array(m).fill(true);
    // schedules (k = computation slots so far):
    //   step size    alpha_k = alpha_0 / sqrt(1 + k / K)       (if diminishing)
    //   participation d_i(k) = 1 - (1 - s_i) phi_k,  phi_k = 1 / (1 + k / K_d)  (if increasing)
    // as in DSpodFL App. I (d_i = 1 - eta_i alpha_k, increasing over time).
    // Participation ramps faster (K_d = 30) than the step size decays, so the
    // random-participation noise fades well within the run.
    // A client computing more often than its speed allows stretches the
    // slot: slot length = max_i d_i / s_i (>= 1).
    const K = cfg.decaySlots;
    const decay = (k) => 1 / Math.sqrt(1 + k / K);
    const ramp = (k) => 1 / (1 + k / cfg.rampSlots);
    let slot = 0;

    let x = copy(p.theta0);
    // gradient tracking state (directed only): y tracks the average of
    // v_i * grad_i, g_old is each client's last contribution
    let gOld = x.map((t, i) => grad(p, i, t));
    let y = copy(gOld);

    const e0 = errors(p, x);
    const rounds = [{ t0: 0, t1: 0, tComp: 0, x: copy(x), ...e0 }];
    let t = 0;
    for (let k = 0; k < cfg.maxRounds && t < cfg.tEnd; k++) {
      // ---- computation phase
      const d = same ? null : s.map((si) =>
        cfg.increasing ? 1 - (1 - si) * ramp(slot) : si);
      const slotLen = same ? 1 / sMin
                           : Math.max(1, ...d.map((di, i) => di / s[i]));
      const compTime = tau * slotLen;
      const slots = [];
      for (let q = 0; q < tau; q++) {
        const lr = cfg.diminishing ? lr0 * decay(slot) : lr0;
        slot++;
        const v = same ? ones : d.map((di) => rng.uniform() < di);
        slots.push(v);
        if (!g.directed) {
          for (let i = 0; i < m; i++) {
            if (!v[i]) continue;
            const gi = grad(p, i, x[i]);
            x[i][0] -= lr * gi[0]; x[i][1] -= lr * gi[1];
          }
        } else {
          for (let i = 0; i < m; i++) {
            x[i][0] -= lr * y[i][0]; x[i][1] -= lr * y[i][1];
          }
          for (let i = 0; i < m; i++) {
            const gn = v[i] ? grad(p, i, x[i]) : [0, 0];
            y[i][0] += gn[0] - gOld[i][0]; y[i][1] += gn[1] - gOld[i][1];
            gOld[i] = gn;
          }
        }
      }
      // ---- communication phase
      const active = same ? new Array(E).fill(true)
                          : b.map((bi) => rng.uniform() < bi);
      if (!g.directed) x = gossip(x, g, w, active);
      else [x, y] = pushPull(x, y, g, w, active);

      const t0 = t;
      t += compTime + commTime;
      const dMean = same ? 1 : d.reduce((a, b) => a + b, 0) / m;
      // share of the clients' compute capacity in use during the compute
      // phase: client i needs 1/s_i per step, i.e. it is busy tau/s_i out of
      // tau/s_min (same work) or d_i/s_i out of each slot (proportional)
      const util = same
        ? s.reduce((a, si) => a + sMin / si, 0) / m
        : d.reduce((a, di, i) => a + di / s[i] / slotLen, 0) / m;
      rounds.push({ t0, tComp: t0 + compTime, t1: t, slotLen, dMean, util,
                    slots, active, x: copy(x), ...errors(p, x) });
    }
    return { kind, rounds, commTime, lr0 };
  }

  /** Time at which the optimality error first drops to `target`. */
  function timeToTarget(trace, target) {
    const R = trace.rounds;
    for (let k = 1; k < R.length; k++)
      if (R[k].opt <= target) {
        // log-linear interpolation inside the round
        const a = Math.log(R[k - 1].opt), b = Math.log(R[k].opt);
        const f = a === b ? 1 : (a - Math.log(target)) / (a - b);
        return R[k].t0 + f * (R[k].t1 - R[k].t0);
      }
    return Infinity;
  }

  /**
   * cfg: { graph, m, zeta, Hc, Hl, tau, c, seed, diminishing, increasing,
   *        decaySlots, rampSlots }
   * Same work runs until its optimality error falls below 1e-4 of the
   * initial error or 3x its time to 1% (at most 300 rounds); proportional
   * runs for the same wall-clock time.
   */
  function simulate(cfg) {
    cfg = { diminishing: false, increasing: false, decaySlots: 100, rampSlots: 30, ...cfg };
    const rng = makeRng(cfg.seed);
    const g = makeGraph(cfg.graph, cfg.m, rng);
    const p = makeProblem(cfg.m, cfg.zeta, rng);
    const s = clientSpeeds(cfg.m, cfg.Hc, rng);
    const b = linkSpeeds(g.edges.length, cfg.Hl, rng);
    const e0 = errors(p, p.theta0).opt;

    const same = runScheme("same", { ...cfg, maxRounds: 300, tEnd: Infinity },
                           g, p, s, b, makeRng(cfg.seed + 1));
    // end the run once same work has converged (1e-4 of the initial error)
    // or after 3x its time to reach 1%, whichever is first; this keeps the
    // animation on the interesting part when same work plateaus
    const R = same.rounds;
    let last = R.findIndex((r, k) => k > 0 && r.opt < 1e-4 * e0);
    if (last < 0) last = R.length - 1;
    const t1pct = timeToTarget(same, 0.01 * e0);
    if (isFinite(t1pct)) {
      const k3 = R.findIndex((r) => r.t1 >= 3 * t1pct);
      if (k3 > 0) last = Math.min(last, k3);
    }
    same.rounds = R.slice(0, Math.min(R.length, last + 1));
    const tEnd = same.rounds[same.rounds.length - 1].t1;
    const prop = runScheme("prop", { ...cfg, maxRounds: 200000, tEnd },
                           g, p, s, b, makeRng(cfg.seed + 2));

    const idle = 1 - s.reduce((acc, si) => acc + Math.min(...s) / si, 0) / cfg.m;
    return { cfg, graph: g, problem: p, s, b, same, prop, e0, tEnd, idle,
             timeToTarget };
  }

  const api = { simulate, makeGraph, makeProblem, makeRng, runScheme,
                errors, timeToTarget, GRAPHS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SpodSim = api;
})(typeof window !== "undefined" ? window : globalThis);
