# Spod-Animations

Toy examples and (later) interactive animations for

- **DSpodFL** — *Decentralized Sporadic Federated Learning: A Unified Algorithmic Framework with Convergence Guarantees* (ICLR 2025, [arXiv:2402.03448](https://arxiv.org/abs/2402.03448))
- **Spod-GT** — *Sporadic Gradient Tracking over Directed Graphs: A Theoretical Perspective on Decentralized Federated Learning* ([arXiv:2602.00791](https://arxiv.org/abs/2602.00791))

```
docs/                interactive page (GitHub Pages)
papers/              the two papers (PDF, kept local, not in git)
presentation/        slides (kept local, not in git)
toy_example/         spodsim.py (simulator) and the figure scripts
figures/tradeoff/    presentation figures
```

Needs only `numpy` and `matplotlib` (tested with Python 3.10, numpy 1.23, matplotlib 3.5).

```bash
cd toy_example
python tradeoff_figures.py        # figures 1-2, DFL and consensus (~1 min)
python heterogeneity_figure.py    # figure 3, Cycle and Wheel (cached in cache/; --recompute reruns ~8 min per graph)
```

## Interactive page (`docs/`)

**Live: https://shahryarbq.github.io/spod-animations/**

A static page (GitHub Pages serves `docs/`) where visitors pick the graph, number of clients, data heterogeneity,
compute and link heterogeneity, local steps τ and communication cost, and watch "same work for all clients" vs
"work proportional to resources" (DSpodFL on undirected graphs, Spod-GT on directed ones) side by side: which
clients compute, which links are used, the client models in 2-D, and optimality / consensus error over time.
`docs/sim.js` is a port of `toy_example/spodsim.py` (checked against a numpy implementation to ~1e-15).

```bash
python -m http.server 8765 --directory docs   # then open http://localhost:8765
```

## Setup

m = 10 clients and a synthetic least-squares task. Client *i* holds 40 samples generated from its own local
optimum θᵢ\* = c₀ + ζ·uᵢ, so **ζ controls non-IIDness**. Every client starts from its own random model. Gradients
are full-batch, so curves are deterministic.

One round = **τ local computation steps + 1 communication step**, costing **τ + c** time units, where c is the
cost of a communication relative to a computation step.

- **DFL:** τ local gradient steps, then one gossip step with Metropolis–Hastings weights. Metric: optimality
  error ‖θ̄ − θ\*‖².
- **Consensus:** one exchange of values, then τ local weighted-averaging steps using the last received
  neighbor values, as in the consensus deck. Metric: RMSE to the true average.

c = 1 and c = 10 are illustrative (communication as cheap as a step, and 10× more expensive), not calibrated
to a real system.

## Figures (`figures/tradeoff/`)

| File | Message |
|---|---|
| `dfl_1_dynamics.png`, `consensus_1_dynamics.png` | Error vs time for τ = 1, the best τ, and a large τ. Large τ drops fastest early but hits a floor; τ = 1 is accurate but slow. The best τ reaches the target 1.4× / 2.9× faster than τ = 1 (DFL, Wheel, non-IID data) for c = 1 / 10. Consensus (Wheel graph) gains less: best τ = 1 at c = 1, and τ = 2 is 1.4× faster at c = 10. "Best τ" is the τ that reaches the target in the least time. |
| `dfl_2_frontier.png`, `consensus_2_frontier.png` | Every point on the black curve reaches the same accuracy: local steps can replace communication rounds. The cheapest point is where a cost line touches the curve (★); pricier communication tilts the line and moves the optimum to larger τ (DFL on a Wheel, near-IID: τ\* = 8 → 30). Non-IID data ends the curve at a drift floor (τ = 6), so τ\* only goes 3 → 6. Consensus (Wheel, Cycle graphs): τ\* = 1 → 2, and the curve bends back beyond that. |
| `dfl_3_heterogeneity_wheel.png`, `dfl_3_heterogeneity_cycle.png` | The papers' dimension, independent of τ: heterogeneous clients (speeds 1 down to 1/H). "Same work" (prior work: everyone runs τ steps, rounds wait for the slowest) vs "proportional" (sporadic, DSpodFL / Spod-GT: client i steps with probability equal to its speed). Each scheme uses its own best τ. On both graphs, at H = 20 proportional reaches the 5% target 4.2× (IID) and 3.7× (non-IID) faster, while same work leaves 66% of the compute idle. Limit: with non-IID data and a strict 1% target, proportional stalls once H ≥ 5 because it is biased toward fast clients' data (the (1−d_min)δ² term of DSpodFL's Theorem 4.11). |

### Directed-graph reference (`dgt_*`, `dfl_3_heterogeneity_directed_wheel.png`)

The same figures on a **directed Wheel** (hub sends to all rim clients, rim clients form a one-way ring, every
other rim client sends back to the hub), with push-pull **gradient tracking**: Spod-GT where all links fire once
every τ iterations. `python tradeoff_figures.py directed`; `python heterogeneity_figure.py "Directed Wheel"`.

- Gradient tracking removes the local-step drift floor: every τ converges exactly, even with non-IID data. Large τ
  is still slower (the frontier bends back past τ ≈ 15), so the tradeoff remains. Best τ = 8 / 10 for non-IID data
  (comm costs 1 / 10 steps), 1.7× / 5.0× faster than τ = 1.
- Heterogeneity: proportional work reaches the 5% target 4.8× (IID) and 4.6× (non-IID) faster at H = 20. With
  non-IID data and the 1% target it still stalls (from H = 10): the bias toward fast clients' data comes from
  sporadic computation, not from local steps, so gradient tracking does not remove it.

## Other code (not in the presentation figures)

`spodsim.py` also implements DSpodFL (with DGD, RG, Sporadic SGD and DFedAvg as special cases) and Spod-GT over
directed graphs (push-pull weights), with the papers' normalized-delay metric and a wall-clock straggler
model. `python run_experiments.py` produces those figures in `figures/`. They are kept for the interactive web
page planned later.
