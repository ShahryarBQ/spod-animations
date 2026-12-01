"""
Same work for every client (prior DFL work) vs. work proportional to each
client's resources (DSpodFL / Spod-GT style sporadic participation).

Clients have compute speeds s_i in [1/H, 1] (log-spaced, randomly placed on
the graph); H = fastest / slowest is the heterogeneity knob. Communication
costs c time units per round for everyone. One round = tau computation
slots + one gossip step.

  same work:     every client takes tau gradient steps per round, so the
                 round lasts tau / s_min + c (everyone waits for the
                 slowest client).
  proportional:  the round lasts tau + c (the fastest client's pace); in
                 each slot client i takes a step with probability s_i
                 (v_i ~ Bernoulli(d_i) with d_i = s_i, as in DSpodFL).

Each scheme uses its own best tau for every H. Output:
figures/tradeoff/dfl_3_heterogeneity_{cycle,wheel}.png. The (slow, ~8 min
per graph) sweep is cached in cache/heterogeneity_<graph>.npz; delete it or
pass --recompute to rerun.

    python heterogeneity_figure.py ["Cycle"|"Wheel"|"Directed Wheel"] [--recompute]
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import spodsim as S
from tradeoff_figures import INK2, SERIES, TAUS, M, rounds_to_hit, save

C = 5                       # communication cost (in fastest-client steps)
LR = 0.5
HS = np.array([1, 2, 3, 5, 10, 20])
TARGETS = [(5e-2, "-", "5% target"), (1e-2, "--", "1% target")]
SEEDS = range(5)
C_SAME, C_PROP = SERIES[0], SERIES[1]
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "cache")
TOPOS = ("Cycle", "Wheel", "Directed Wheel")


def speeds_for(H, seed=7):
    """Log-spaced speeds from 1 (fastest) to 1/H, shuffled over clients."""
    order = np.random.default_rng(seed).permutation(M)
    return H ** (-order / (M - 1))


def runner(topo):
    """(adjacency, run function, step size) for a graph name. The directed
    Wheel uses push-pull gradient tracking (Spod-GT with periodic
    communication); the undirected graphs use DGD with local steps."""
    if topo == "Directed Wheel":
        return S.make_directed_wheel(M), S.run_local_steps_gt, 0.3
    return S.make_graph(topo, M), S.run_local_steps, LR


def best_times(prob, topo, rel):
    """Best (over tau) time-to-target for both schemes at every H."""
    adj, run, lr = runner(topo)
    e0 = np.sum((prob.theta0.mean(0) - prob.opt) ** 2)
    tgt = rel * e0
    R_same = np.array([rounds_to_hit(run(
        prob, adj, t, 800, lr=lr, full_grad=True, stop_below=tgt)[0], tgt)
        for t in TAUS])
    same, prop = [], []
    for H in HS:
        s = speeds_for(H)
        same.append(np.min(R_same * (TAUS / s.min() + C)))
        T = []
        for t in TAUS:
            rs = [rounds_to_hit(run(
                prob, adj, t, 2000, lr=lr, full_grad=True, step_prob=s,
                seed=k, stop_below=tgt)[0], tgt) for k in SEEDS]
            T.append(np.median(rs) * (t + C))
        prop.append(np.min(T))
    return np.array(same), np.array(prop)


def sweep(topo):
    """{(noniid, rel): (same, prop)} time-to-target arrays over HS."""
    slug = topo.lower().replace(" ", "_")
    cache = os.path.join(CACHE_DIR, f"heterogeneity_{slug}.npz")
    if os.path.exists(cache) and "--recompute" not in sys.argv:
        d = np.load(cache)
        return {(z, rel): (d[f"same_{z}_{rel}"], d[f"prop_{z}_{rel}"])
                for z in (0.0, 1.0) for rel, _, _ in TARGETS}
    out, flat = {}, {}
    for z in (0.0, 1.0):
        prob = S.QuadProblem(m=M, noniid=z, seed=0)
        for rel, _, _ in TARGETS:
            same, prop = best_times(prob, topo, rel)
            print(f"  {topo} ζ={z} target {rel:.0%}: same {np.round(same)}  "
                  f"proportional {np.round(prop)}")
            out[(z, rel)] = (same, prop)
            flat[f"same_{z}_{rel}"], flat[f"prop_{z}_{rel}"] = same, prop
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, **flat)
    return out


def time_panel(ax, res, noniid, title):
    for rel, ls, _ in TARGETS:
        same, prop = res[(noniid, rel)]
        ax.plot(HS, same, color=C_SAME, ls=ls, lw=2.8, marker="o", ms=7)
        ok = np.isfinite(prop)
        ax.plot(HS[ok], prop[ok], color=C_PROP, ls=ls, lw=2.8, marker="o",
                ms=7)
        if ok[-1] and rel == TARGETS[0][0]:
            ax.annotate(f"{same[-1] / prop[-1]:.1f}×", (HS[-1], prop[-1]),
                        xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=14, fontweight="bold",
                        color=C_PROP)
        if not ok.all():
            last = np.where(ok)[0][-1]
            ax.annotate(f"never reaches {rel:.0%}", (HS[last], prop[last]),
                        xytext=(14, 16), textcoords="offset points",
                        fontsize=13, color=SERIES[7],
                        arrowprops=dict(arrowstyle="->", color=SERIES[7]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(HS, [str(h) for h in HS])
    ax.minorticks_off()
    ax.set_xlim(0.9, 30)
    ax.set_xlabel("heterogeneity  (fastest / slowest client speed)")
    ax.set_ylabel("time to reach target")
    ax.set_title(title)


def idle_panel(ax):
    hs = np.logspace(0, np.log10(20), 100)
    idle = [100 * (1 - np.mean(speeds_for(h).min() / speeds_for(h)))
            for h in hs]
    ax.plot(hs, idle, color=C_SAME, lw=2.8)
    ax.plot(hs, np.zeros_like(hs), color=C_PROP, lw=2.8)
    for H in (5, 20):
        v = 100 * (1 - np.mean(speeds_for(H).min() / speeds_for(H)))
        ax.scatter(H, v, s=55, color=C_SAME, zorder=4)
        ax.annotate(f"{v:.0f}%", (H, v), xytext=(-6, 8),
                    textcoords="offset points", ha="right", fontsize=14,
                    fontweight="bold", color=C_SAME)
    ax.set_xscale("log")
    ax.set_xticks(HS, [str(h) for h in HS])
    ax.minorticks_off()
    ax.set_xlim(0.9, 30)
    ax.set_ylim(-4, 100)
    ax.set_xlabel("heterogeneity  (fastest / slowest client speed)")
    ax.set_ylabel("idle compute capacity (%)")
    ax.set_title("Idle compute under same work")


def main(topo):
    print(f"[heterogeneity: {topo}]")
    res = sweep(topo)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    time_panel(axs[0], res, 0.0, f"{topo}, IID data")
    time_panel(axs[1], res, 1.0, f"{topo}, non-IID data")
    lo = min(a.get_ylim()[0] for a in axs[:2])
    hi = max(a.get_ylim()[1] for a in axs[:2])
    for a in axs[:2]:
        a.set_ylim(lo, hi * 1.3)
    idle_panel(axs[2])
    h = [plt.Line2D([], [], color=C_SAME, lw=2.8,
                    label="same work for all clients (prior work)"),
         plt.Line2D([], [], color=C_PROP, lw=2.8,
                    label="work ∝ client resources (sporadic)")]
    h += [plt.Line2D([], [], color=INK2, ls=ls, lw=2.2, label=lab)
          for _, ls, lab in TARGETS]
    fig.legend(handles=h, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Heterogeneous clients: communication costs {C} steps of "
                 f"the fastest client; each scheme with its best τ",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    slug = topo.lower().replace(" ", "_")
    save(fig, f"dfl_3_heterogeneity_{slug}.png")


if __name__ == "__main__":
    for topo in [a for a in sys.argv[1:] if not a.startswith("--")] or TOPOS:
        main(topo)
