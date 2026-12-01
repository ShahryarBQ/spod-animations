"""
Sporadic DFL experiments (DSpodFL / Spod-GT and their baselines): error vs.
latency, error floor, Spod-GT on a directed graph. Not part of the
presentation figures (see tradeoff_figures.py, heterogeneity_figure.py).

    python run_experiments.py            # all
    python run_experiments.py latency    # one experiment (see EXPERIMENTS)

Figures are written to ../figures/.
"""
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import spodsim as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})
METHOD_COLOR = {
    "DGD": SERIES[0], "RG (sporadic aggregation)": SERIES[2],
    "Sporadic SGD": SERIES[3], "DFedAvg": SERIES[6], "DSpodFL": SERIES[1],
    "GT (push-pull)": SERIES[0], "GT + sporadic aggregation": SERIES[2],
    "Sporadic DSGD (no tracking)": SERIES[7], "Spod-GT": SERIES[1],
}

M = 10           # clients
SEEDS = range(5)  # randomness of sporadic events / minibatches
TOPOS = ["Cycle", "Path", "Complete", "Star", "Wheel", "Balanced Tree"]


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", os.path.relpath(path, HERE))


def interp_runs(runs, key, grid, err):
    """Average log-error of several runs on a common latency grid."""
    ys = []
    for h in runs:
        y = np.interp(grid, h[key], np.log10(h[err] + 1e-12),
                      right=np.nan)
        ys.append(y)
    ys = np.array(ys)
    return 10 ** np.nanmean(ys, 0), 10 ** np.nanpercentile(ys, 20, 0), \
        10 ** np.nanpercentile(ys, 80, 0)


def time_to_target(runs, key, target):
    ts = []
    for h in runs:
        hit = np.where(h["opt_err"] <= target)[0]
        ts.append(h[key][hit[0]] if len(hit) else np.inf)
    return np.median(ts)


def spring_layout(adj, seed=0, iters=300):
    rng = np.random.default_rng(seed)
    m = len(adj)
    pos = rng.random((m, 2))
    for t in range(iters):
        delta = pos[:, None] - pos[None]
        dist = np.linalg.norm(delta, axis=-1) + 1e-9
        rep = (delta / dist[..., None] ** 3 * 0.01).sum(1)
        att = -(delta * adj[..., None]).sum(1) * 0.5
        pos += 0.05 * (rep + att)
    pos -= pos.mean(0)
    return pos / np.abs(pos).max()


def draw_graph(ax, adj, pos, d=None, b=None, directed=False,
               active_nodes=None, active_edges=None, title=None):
    m = len(adj)
    for i in range(m):
        for j in range(m):
            if not adj[i, j] or (not directed and j < i):
                continue
            w = 1.0 + 4.0 * (b[i, j] if b is not None else 0.5)
            col, alpha = GRID, 1.0
            if active_edges is not None:
                if active_edges[i, j]:
                    col = SERIES[1]
                else:
                    col, w = "#cfcdc6", 1.0
            elif b is not None:
                col = "#9a988f"
            if directed:   # adj[i, j]: j -> i
                ax.annotate("", xy=pos[i], xytext=pos[j],
                            arrowprops=dict(arrowstyle="-|>", color=col,
                                            lw=w * 0.6, shrinkA=13,
                                            shrinkB=13, alpha=alpha,
                                            connectionstyle="arc3,rad=0.12"))
            else:
                ax.plot(*pos[[i, j]].T, color=col, lw=w, alpha=alpha,
                        zorder=1, solid_capstyle="round")
    sizes = 200 + 700 * (d if d is not None else np.full(m, 0.5))
    face = SERIES[0] if active_nodes is None else \
        np.where(active_nodes, SERIES[0], "#ffffff")
    ax.scatter(*pos.T, s=sizes, c=face, edgecolors=SERIES[0],
               linewidths=2, zorder=3)
    for i in range(m):
        ax.text(*pos[i], str(i), ha="center", va="center", fontsize=9,
                color="white" if (active_nodes is None or active_nodes[i])
                else SERIES[0], zorder=4, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)


# ===================================================================== B
# Part B: sporadic DFL

def exp_setup():
    """Illustration of the toy system: graph, client speeds, link speeds."""
    print("[setup]")
    adj = S.make_graph("RGG", M, seed=1)
    d, b = S.draw_resources(adj, seed=1, floor=0.1)
    dadj = S.make_directed_graph(M, seed=1)
    p, ph = S.draw_resources(dadj, seed=1, symmetric=False, floor=0.1)
    pos = spring_layout(adj, seed=3)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    draw_graph(axs[0], adj, pos, d, b,
               title="Undirected RGG (DSpodFL)\nnode size ∝ $d_i$, "
                     "edge width ∝ $b_{ij}$")
    draw_graph(axs[1], dadj, pos, p, ph, directed=True,
               title="Directed graph (Spod-GT)\narrow width ∝ $\\hat p_{ij}$")
    ax = axs[2]
    order = np.argsort(d)
    ax.barh(np.arange(M), 1 / d[order], color=SERIES[0], height=0.6)
    ax.set_yticks(np.arange(M), [f"client {i}" for i in order])
    ax.set_xlabel("time per gradient  $1/d_i$  (slots)")
    ax.set_title("Computation heterogeneity\n($d_i\\sim$Beta(0.5,0.5): "
                 "a few severe stragglers)")
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.grid(axis="y", visible=False)
    save(fig, "B1_setup.png")


# ===================================================================== 2
def exp_latency(noniid=0.3, lr=0.5, K=3000):
    """Error vs latency for DSpodFL and its special cases."""
    print("[latency]  DSpodFL family, non-IID =", noniid)
    prob = S.QuadProblem(m=M, noniid=noniid, seed=0)
    adj = S.make_graph("RGG", M, seed=1)
    d, b = S.draw_resources(adj, seed=1, floor=0.1)
    runs = {meth: [S.run_dspodfl(prob, adj, d, b, meth, lr=lr, K=K, seed=s)
                   for s in SEEDS] for meth in S.DSPOD_METHODS}
    target = 0.01 * np.sum((prob.theta0.mean(0) - prob.opt) ** 2)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.4))
    specs = [("t_paper", "normalized delay  $\\tau_{proc}+\\tau_{trans}$ "
              "(paper metric)", 600),
             ("t_wall", "wall-clock time with stragglers (slots)", 3000),
             ("k", "iterations $k$", K)]
    for c, (key, xlabel, xmax) in enumerate(specs):
        grid = np.linspace(0, xmax, 400)
        for r, err in enumerate(["opt_err", "cons_err"]):
            ax = axs[r, c]
            for meth, hs in runs.items():
                mu, lo, hi = interp_runs(hs, key, grid, err)
                col = METHOD_COLOR[meth]
                lw = 3 if meth == "DSpodFL" else 1.8
                ax.plot(grid, mu, color=col, lw=lw, label=meth)
                ax.fill_between(grid, lo, hi, color=col, alpha=0.12, lw=0)
            ax.set_yscale("log")
            ax.set_xlim(0, xmax)
            if r == 0:
                ax.axhline(target, color=INK2, lw=1, ls=":")
                ax.text(xmax * 0.99, target * 1.15, "target (1% of initial)",
                        ha="right", va="bottom", fontsize=9, color=INK2)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(["optimality error  $\\|\\bar\\theta-\\theta^*\\|^2$",
                           "consensus error  "
                           "$\\frac{1}{m}\\sum_i\\|\\theta_i-\\bar\\theta\\|^2$"][r])
    axs[0, 0].legend(loc="upper right", fontsize=9)
    axs[0, 0].set_title("vs. normalized delay (as in the paper)")
    axs[0, 1].set_title("vs. wall-clock (synchronous, stragglers)")
    axs[0, 2].set_title("vs. iterations (ignores cost)")
    fig.suptitle(f"DSpodFL toy example: m={M} clients, RGG, "
                 f"non-IID level ζ={noniid}, $d_i,b_{{ij}}\\sim$Beta(0.5,0.5)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, f"B2_latency_noniid{noniid}.png")

    # time-to-target as a function of the target accuracy
    e0 = np.sum((prob.theta0.mean(0) - prob.opt) ** 2)
    targets = e0 * np.logspace(-0.3, -3.3, 60)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, lab) in zip(axs, [("t_paper", "normalized delay"),
                                    ("t_wall", "wall-clock (stragglers)")]):
        for meth, hs in runs.items():
            tt = np.array([time_to_target(hs, key, t) for t in targets])
            ax.plot(targets / e0 * 100, tt, color=METHOD_COLOR[meth],
                    lw=3 if meth == "DSpodFL" else 1.8, label=meth)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("target optimality error (% of initial)  →  "
                      "more accurate")
        ax.set_ylabel(f"{lab} to reach target")
        ax.set_title(f"Latency to reach a target — {lab}")
    axs[0].legend(fontsize=9)
    fig.suptitle(f"Where sporadicity pays off (non-IID ζ={noniid}): "
                 "missing curve = target never reached (error floor)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, f"B3_time_to_target_noniid{noniid}.png")

    print("    time to reach 1% optimality error (median over seeds)")
    print(f"    {'method':28s} {'paper delay':>12s} {'wall-clock':>12s} "
          f"{'iterations':>12s} {'#grads':>8s} {'#msgs':>8s}")
    for meth, hs in runs.items():
        tp = time_to_target(hs, "t_paper", target)
        tw = time_to_target(hs, "t_wall", target)
        tk = time_to_target(hs, "k", target)
        ng = time_to_target(hs, "grads", target)
        nm = time_to_target(hs, "msgs", target)
        print(f"    {meth:28s} {tp:12.0f} {tw:12.0f} {tk:12.0f} "
              f"{ng:8.0f} {nm:8.0f}")


# ===================================================================== 3
def exp_spodgt(noniid=1.0, lr=0.3, K=4000):
    """Spod-GT vs baselines over a directed graph with non-IID data."""
    print("[spodgt]  directed graph, non-IID =", noniid)
    prob = S.QuadProblem(m=M, noniid=noniid, seed=0)
    dadj = S.make_directed_graph(M, seed=1)
    p, ph = S.draw_resources(dadj, seed=1, symmetric=False, floor=0.1)
    runs = {meth: [S.run_spodgt(prob, dadj, p, ph, meth, lr=lr, K=K, seed=s)
                   for s in SEEDS] for meth in S.GT_METHODS}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.4))
    for c, (key, xlabel, xmax) in enumerate(
            [("t_paper", "normalized delay (paper metric)", 1500),
             ("t_wall", "wall-clock time with stragglers (slots)", 6000)]):
        grid = np.linspace(0, xmax, 400)
        for r, err in enumerate(["opt_err", "cons_err"]):
            ax = axs[r, c]
            for meth, hs in runs.items():
                mu, lo, hi = interp_runs(hs, key, grid, err)
                col = METHOD_COLOR[meth]
                ax.plot(grid, mu, color=col,
                        lw=3 if meth == "Spod-GT" else 1.8, label=meth)
                ax.fill_between(grid, lo, hi, color=col, alpha=0.12, lw=0)
            ax.set_yscale("log")
            ax.set_xlim(0, xmax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(["optimality error", "consensus error"][r])
    axs[0, 0].legend(fontsize=9)
    axs[0, 0].set_title("vs. normalized delay")
    axs[0, 1].set_title("vs. wall-clock (stragglers)")
    fig.suptitle(f"Spod-GT toy example: directed graph, m={M}, "
                 f"non-IID ζ={noniid}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, f"B5_spodgt_noniid{noniid}.png")
    for meth, hs in runs.items():
        print(f"    {meth:30s} final opt "
              f"{np.median([h['opt_err'][-1] for h in hs]):.2e}  cons "
              f"{np.median([h['cons_err'][-1] for h in hs]):.2e}")


# ===================================================================== 6
def exp_floor(lr=0.5, K=4000):
    """Error floor vs non-IID level and minimum SGD probability d_min:
    the (1 - d_min) * delta^2 term of Theorem 4.11, Eq. (10)."""
    print("[floor]")
    adj = S.make_graph("RGG", M, seed=1)
    levels = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0]
    floors = [0.05, 0.2, 0.5, 1.0]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for f_i, fl in enumerate(floors):
        ys = []
        for z in levels:
            prob = S.QuadProblem(m=M, noniid=z, seed=0)
            d, b = S.draw_resources(adj, seed=1, floor=fl)
            meth = "DSpodFL" if fl < 1 else "RG (sporadic aggregation)"
            vals = [np.mean(S.run_dspodfl(prob, adj, d, b, meth, lr=lr, K=K,
                                          seed=s)["opt_err"][-500:])
                    for s in range(3)]
            ys.append(np.mean(vals))
        lab = (f"$d_{{min}}$ = {fl}" if fl < 1
               else "$d_i$ = 1 (no sporadic SGD)")
        ax.plot(levels, ys, marker="o", ms=8, color=SERIES[f_i], label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("non-IID level ζ (spread of local optima)")
    ax.set_ylabel("steady-state optimality error")
    ax.set_title("Price of sporadic SGD: floor ∝ (1−$d_{min}$)·δ²\n"
                 "(matches Theorem 4.11, Eq. 10 of DSpodFL)")
    ax.legend(fontsize=9)
    save(fig, "B4_error_floor.png")


EXPERIMENTS = {
    "setup": exp_setup,
    "latency": lambda: (exp_latency(0.3), exp_latency(1.0)),
    "floor": exp_floor,
    "spodgt": exp_spodgt,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    for n in names:
        t0 = time.time()
        EXPERIMENTS[n]()
        print(f"  ({time.time() - t0:.1f}s)")
