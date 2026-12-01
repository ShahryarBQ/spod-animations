# Sporadic decentralized learning, animated

**Live: https://shahryarbq.github.io/spod-animations/**

An interactive simulation for

- **DSpodFL**: *Decentralized Sporadic Federated Learning: A Unified Algorithmic Framework with Convergence Guarantees* (ICLR 2025, [arXiv:2402.03448](https://arxiv.org/abs/2402.03448))
- **Spod-GT**: *Sporadic Gradient Tracking over Directed Graphs: A Theoretical Perspective on Decentralized Federated Learning* ([arXiv:2602.00791](https://arxiv.org/abs/2602.00791))

Pick the graph, number of clients, data heterogeneity, compute and link heterogeneity, local steps τ and
communication cost, and watch two schemes side by side on the same network:

- **Same work for all clients** (prior work): every client runs τ steps and uses every link each round, so rounds
  wait for the slowest client and the slowest link.
- **Work proportional to resources**: each client computes, and each link is used, with probability equal to its
  speed. DSpodFL on undirected graphs, Spod-GT (push-pull gradient tracking) on directed graphs.

The page shows which clients compute and which links are used, the client models moving in 2-D, and the
optimality and consensus error over time. Two optional schedules, a diminishing step size and participation that
rises toward 1 (DSpodFL, Appendix I), reduce the noise and remove the data-heterogeneity error floor.

The task is synthetic 2-D linear regression; time is measured in steps of the fastest client.

## Run locally

It is a static page with no build step:

```bash
python -m http.server 8765 --directory docs   # then open http://localhost:8765
```

`docs/sim.js` is the simulator, `docs/app.js` the drawing and controls.
