"""
Figures that explain the computation-communication tradeoff, made for
two settings: decentralized learning (DFL) and simple average consensus.

  1 dynamics   - error vs. wall-clock for tau = 1, the best tau, large tau
  2 frontier   - iso-accuracy curve ((communication, computation) pairs
                 reaching the same target) + isocost lines for c = 1, 10;
                 the cheapest configuration is the tangency point

Model of one round: tau local computation steps + one communication step,
costing  tau * 1 + c  time units (c = communication / computation cost).
  DFL:       tau local gradient steps, then one gossip step.
  consensus: one exchange of values, then tau local weighted-averaging steps
             with the last received neighbor values (as in the consensus
             study).

    python tradeoff_figures.py            # all figures -> ../figures/tradeoff
    python tradeoff_figures.py dfl        # only DFL (or: directed, consensus)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import spodsim as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "tradeoff")
os.makedirs(OUT, exist_ok=True)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "font.size": 14,
    "axes.titlesize": 15, "axes.titleweight": "bold", "legend.frameon": False,
    "legend.fontsize": 12.5,
})
C_TAU1, C_BEST, C_BIG = SERIES[0], SERIES[1], SERIES[6]
C_COST = {1: SERIES[2], 10: SERIES[7]}

M = 10
TAUS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40])


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", os.path.relpath(path, os.path.join(HERE, "..")))


def rounds_to_hit(err, target):
    """Fractional number of rounds until err <= target (log-linear
    interpolation between rounds); inf if never reached."""
    hit = np.where(err <= target)[0]
    if not len(hit):
        return np.inf
    i = hit[0]
    if i == 0:
        return 0.0
    a, b = np.log(err[i - 1]), np.log(err[i])
    return i - 1 + (a - np.log(target)) / (a - b)


# ------------------------------------------------------------- settings
class DFL:
    key, name = "dfl", "Decentralized learning"
    err_label = "optimality error"
    topo, lr, rel_target, big_tau, rounds = "Wheel", 0.5, 1e-2, 20, 400

    def __init__(self, noniid=1.0, topo=None):
        self.noniid = noniid
        self.topo = topo or self.topo
        self.prob = S.QuadProblem(m=M, noniid=noniid, seed=0)
        self.adj = S.make_graph(self.topo, M)

    def curve(self, tau, rounds=None):
        return S.run_local_steps(self.prob, self.adj, tau,
                                 rounds or self.rounds, lr=self.lr,
                                 full_grad=True)[0]

    @property
    def label(self):
        return (f"{self.topo}, " + ("near-IID" if self.noniid < 0.5
                                    else "non-IID") + " data")


class DirectedDFL(DFL):
    """Push-pull gradient tracking (Spod-GT with periodic communication)
    over a directed Wheel."""
    key, name = "dgt", "Directed graph, gradient tracking"
    topo, lr, big_tau = "directed Wheel", 0.3, 40

    def __init__(self, noniid=1.0):
        self.noniid = noniid
        self.prob = S.QuadProblem(m=M, noniid=noniid, seed=0)
        self.adj = S.make_directed_wheel(M)

    def curve(self, tau, rounds=None):
        return S.run_local_steps_gt(self.prob, self.adj, tau,
                                    rounds or self.rounds, lr=self.lr,
                                    full_grad=True)[0]


class Consensus:
    key, name = "consensus", "Average consensus"
    err_label = "consensus error"
    topo, rel_target, big_tau, rounds = "Wheel", 5e-2, 10, 800

    def __init__(self, topo=None, seed=0):
        self.topo = topo or self.topo
        self.adj = S.make_graph(self.topo, M)
        self.x0 = np.random.default_rng(seed).random((M, 1))

    def curve(self, tau, rounds=None):
        return S.run_consensus(self.x0, self.adj, tau,
                               rounds or self.rounds)[0]

    @property
    def label(self):
        return f"{self.topo} graph"


def hits(setting):
    """Rounds needed to reach the target for every tau in TAUS."""
    curves = {t: setting.curve(t) for t in TAUS}
    target = setting.rel_target * curves[1][0]
    return np.array([rounds_to_hit(curves[t], target) for t in TAUS]), \
        curves, target


def best_tau(R, c):
    T = R * (TAUS + c)
    k = int(np.argmin(T))
    return TAUS[k], T[k]


# ===================================================================== 1
def fig_dynamics(setting, costs=(1, 10)):
    R, curves, target = hits(setting)
    fig, axs = plt.subplots(1, len(costs), figsize=(13, 5), sharey=True)
    for ax, c in zip(axs, costs):
        tb, Tb = best_tau(R, c)
        T1 = R[0] * (1 + c)
        big = setting.big_tau
        xmax = 1.25 * T1
        rows = [(1, C_TAU1), (tb, C_BEST), (big, C_BIG)]
        for tau, col in (rows if tb > 1 else rows[1:]):
            e = curves[tau]
            t = np.arange(len(e)) * (tau + c)
            msk = t <= xmax
            ax.plot(t[msk], e[msk], color=col, lw=3.2 if tau == tb else 2.2)
        ax.axhline(target, color=INK2, lw=1.2, ls=":")
        ax.text(xmax * 0.99, target * 1.2, "target", ha="right",
                color=INK2)
        ax.text(0.97, 0.95, f"best τ = {tb}: {T1 / Tb:.1f}× faster"
                if tb > 1 else "best τ = 1",
                transform=ax.transAxes, ha="right", va="top",
                fontweight="bold", color=C_BEST)
        ax.set_yscale("log")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("time")
        ax.set_title(f"communication costs {c} local step"
                     f"{'s' if c > 1 else ''}")
    axs[0].set_ylabel(setting.err_label)
    h = [plt.Line2D([], [], color=col, lw=lw, label=lab) for col, lw, lab in
         [(C_TAU1, 2.2, "τ = 1"),
          (C_BEST, 3.2, "best τ (reaches target in the least time)"),
          (C_BIG, 2.2, f"τ = {setting.big_tau}")]]
    fig.legend(handles=h, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{setting.name}: {setting.label}", fontsize=16,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, f"{setting.key}_1_dynamics.png")


# ===================================================================== 2
def fig_frontier(settings, costs=(1, 10)):
    fig, axs = plt.subplots(1, len(settings), figsize=(13, 5.2))
    for ax, st in zip(axs, settings):
        R, _, _ = hits(st)
        ok = np.isfinite(R) & (R > 0)
        comm, comp = R[ok], (TAUS * R)[ok]
        ax.plot(comm, comp, color=INK, lw=2.8, zorder=3,
                label="same accuracy")
        if ax is axs[0]:
            ax.scatter([], [], s=200, marker="*", color=INK2,
                       label="τ* = best τ (least time to target)")
        stars = [best_tau(R, c)[0] for c in costs]
        floor = not ok[-1]
        end = TAUS[ok][-1]
        for tau, x, y in zip(TAUS[ok], comm, comp):
            if tau in (1, end) and tau not in stars and y < 3.6 * comp.min():
                ax.scatter(x, y, s=25, color=INK, zorder=4)
                txt = f"τ={tau}" + (" (drift floor)" if floor and
                                    tau == end else "")
                ax.annotate(txt, (x, y), xytext=(6, 4),
                            textcoords="offset points", fontsize=12,
                            color=INK2)
        ymax = min(comp.max(), 2.2 * comp.min()) * 1.15
        # ignore the branch where more computation needs MORE communication
        back = np.where(np.diff(comm) > 0)[0]
        front = comm[:back[0] + 1] if len(back) else comm
        xmax = front.max() * 1.1
        xs = np.linspace(0, xmax, 100)
        for n, c in enumerate(costs):
            tb, Tb = best_tau(R, c)
            k = list(TAUS).index(tb)
            ax.plot(xs, Tb - c * xs, color=C_COST[c], lw=2.2, ls="--",
                    label=f"cost line: communication costs {c} step"
                          f"{'s' if c > 1 else ''}")
            ax.scatter(R[k], TAUS[k] * R[k], s=320, marker="*",
                       color=C_COST[c], edgecolors="white", lw=1.5, zorder=6)
            ax.annotate(f"τ*={tb}" + (" (drift floor)" if floor and
                                       tb == end else ""),
                        (R[k], TAUS[k] * R[k]),
                        xytext=(12, -22) if n == 0 else (14, 6),
                        textcoords="offset points",
                        fontsize=13, fontweight="bold", color=C_COST[c],
                        zorder=7)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("communication rounds")
        ax.set_ylabel("local steps per client")
        ax.set_title(st.label)
    axs[0].legend(loc="upper right")
    fig.suptitle(f"{settings[0].name}: configurations reaching the same "
                 f"accuracy", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, f"{settings[0].key}_2_frontier.png")


def run_dfl():
    print("[dfl]")
    fig_dynamics(DFL(noniid=1.0))
    fig_frontier([DFL(noniid=0.2), DFL(noniid=1.0)])


def run_directed():
    print("[directed]")
    fig_dynamics(DirectedDFL(noniid=1.0))
    fig_frontier([DirectedDFL(noniid=0.2), DirectedDFL(noniid=1.0)])


def run_consensus():
    print("[consensus]")
    fig_dynamics(Consensus())
    fig_frontier([Consensus(topo="Wheel"), Consensus(topo="Cycle")])


if __name__ == "__main__":
    which = sys.argv[1:] or ["dfl", "directed", "consensus"]
    for w in which:
        {"dfl": run_dfl, "directed": run_directed,
         "consensus": run_consensus}[w]()
