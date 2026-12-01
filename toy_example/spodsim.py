"""
Toy simulator for sporadic decentralized federated learning.

Implements, on a synthetic least-squares problem:
  * DSpodFL (Zehtabi et al., ICLR 2025) over undirected graphs, Eq. (2):
        theta_i <- theta_i + sum_j r_ij (theta_j - theta_i) vhat_ij - alpha g_i v_i
    and its special cases DGD, Randomized Gossip (RG), Sporadic SGD, DFedAvg.
  * Spod-GT (Zehtabi et al., 2026) over directed graphs, Eqs. (2)-(3):
        x_i^{+} = x_i + sum_j a_ij (x_j - x_i) vhat_ij
        y_i^{+} = y_i + sum_j (b_ij y_j vhat_ij - b_ji y_i vhat_ji)
        x_i <- x_i^{+} - eta y_i^{+}
        y_i <- y_i^{+} + g_i^{new} v_i^{new} - g_i^{old} v_i^{old}
    with A row-stochastic and B column-stochastic (push-pull), and its
    dense (GT) and partially sporadic variants.

Two latency metrics are tracked per iteration:
  * "paper": the normalized processing + transmission delay used in the
    papers' experiments (tau_proc + tau_trans; DGD costs exactly 2 / iter).
  * "wall": a synchronous wall-clock model with stragglers. Client i needs
    1/d_i time units per gradient and link (i,j) needs 1/b_ij per exchange.
    A method that forces every client (link) to act every iteration must
    wait for the slowest one (max_i 1/d_i); a sporadic method uses a unit
    slot in which client i finishes a gradient w.p. d_i.
"""
import numpy as np

# --------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------
GRAPHS = ["Cycle", "Path", "Complete", "Star", "Wheel", "Balanced Tree", "RGG"]


def make_graph(name, m, seed=0, radius=0.4):
    """Undirected adjacency matrix (bool, zero diagonal)."""
    A = np.zeros((m, m), dtype=bool)

    def link(i, j):
        A[i, j] = A[j, i] = True

    if name == "Cycle":
        for i in range(m):
            link(i, (i + 1) % m)
    elif name == "Path":
        for i in range(m - 1):
            link(i, i + 1)
    elif name == "Complete":
        A[:] = True
    elif name == "Star":
        for i in range(1, m):
            link(0, i)
    elif name == "Wheel":
        for i in range(1, m):
            link(0, i)
            link(i, i % (m - 1) + 1)
    elif name == "Balanced Tree":
        for i in range(1, m):
            link(i, (i - 1) // 2)
    elif name == "RGG":
        rng = np.random.default_rng(seed)
        while True:
            pos = rng.random((m, 2))
            D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
            A = D <= radius
            np.fill_diagonal(A, False)
            if is_strongly_connected(A):
                break
    else:
        raise ValueError(name)
    np.fill_diagonal(A, False)
    return A


def make_directed_graph(m, seed=0, radius=0.4, keep_prob=0.5):
    """Strongly connected digraph. adj[i, j] = True means link j -> i
    (client i receives from client j). A directed ring guarantees strong
    connectivity; RGG edges are kept in a random subset of directions."""
    rng = np.random.default_rng(seed)
    und = make_graph("RGG", m, seed=seed, radius=radius)
    adj = np.zeros((m, m), dtype=bool)
    for i in range(m):
        adj[(i + 1) % m, i] = True
    for i in range(m):
        for j in range(i + 1, m):
            if und[i, j]:
                r = rng.random()
                if r < keep_prob:          # keep both directions
                    adj[i, j] = adj[j, i] = True
                elif r < (1 + keep_prob) / 2:
                    adj[i, j] = True
                else:
                    adj[j, i] = True
    np.fill_diagonal(adj, False)
    assert is_strongly_connected(adj)
    return adj


def is_strongly_connected(adj):
    m = len(adj)
    for M in (adj, adj.T):
        seen = np.zeros(m, bool)
        seen[0] = True
        frontier = [0]
        while frontier:
            nxt = np.where(M[:, frontier].any(axis=1) & ~seen)[0]
            seen[nxt] = True
            frontier = list(nxt)
        if not seen.all():
            return False
    return True


def metropolis_weights(adj):
    """Doubly stochastic Metropolis-Hastings off-diagonal weights r_ij."""
    deg = adj.sum(1)
    R = np.where(adj, 1.0 / (1 + np.maximum(deg[:, None], deg[None, :])), 0.0)
    return R


def push_pull_weights(adj):
    """Row-stochastic A (receiver-chosen) and column-stochastic B
    (transmitter-chosen) off-diagonal weights, as in Alg. 1 of Spod-GT."""
    n_in = adj.sum(1)
    n_out = adj.sum(0)
    A = np.where(adj, 1.0 / (1 + n_in[:, None]), 0.0)
    B = np.where(adj, 1.0 / (1 + n_out[None, :]), 0.0)
    return A, B


def spectral_gap(adj):
    R = metropolis_weights(adj)
    W = R + np.diag(1 - R.sum(1))
    ev = np.sort(np.abs(np.linalg.eigvalsh(W)))[::-1]
    return 1 - ev[1]


# --------------------------------------------------------------------------
# Synthetic learning problem
# --------------------------------------------------------------------------
class QuadProblem:
    """Client i holds n samples (a, y) with y = a^T theta_i^* + noise and
    F_i(theta) = 1/(2n) ||A_i theta - y_i||^2.

    noniid  : spread of the local optima theta_i^* around a common center
              (0 = IID-like, larger = more client heterogeneity / drift).
    """

    def __init__(self, m=10, dim=10, n=40, noniid=1.0, noise=0.1,
                 batch=8, seed=0, feature_skew=0.5, init_spread=1.0):
        rng = np.random.default_rng(seed)
        self.m, self.dim, self.n, self.batch = m, dim, n, batch
        # heterogeneous feature scales per client (another non-IID facet)
        scales = 1 + feature_skew * (rng.random((m, 1, dim)) - 0.5) * 2
        self.A = rng.standard_normal((m, n, dim)) * scales / np.sqrt(dim)
        center = rng.standard_normal(dim)
        self.local_opt = center + noniid * rng.standard_normal((m, dim))
        self.y = (np.einsum("mnd,md->mn", self.A, self.local_opt)
                  + noise * rng.standard_normal((m, n)))
        H = np.einsum("mnd,mne->de", self.A, self.A) / n
        rhs = np.einsum("mnd,mn->d", self.A, self.y) / n
        self.opt = np.linalg.solve(H, rhs)
        # each client starts from its own estimate (non-zero consensus error)
        self.theta0 = init_spread * rng.standard_normal((m, dim))
        self.L = max(np.linalg.eigvalsh(
            self.A[i].T @ self.A[i] / n).max() for i in range(m))

    def grads(self, theta, rng, full=False):
        """Stochastic minibatch gradients for all clients; theta: (m, dim)."""
        if full:
            A, y = self.A, self.y
        else:
            idx = rng.integers(0, self.n, size=(self.m, self.batch))
            A = np.take_along_axis(self.A, idx[:, :, None], axis=1)
            y = np.take_along_axis(self.y, idx, axis=1)
        r = np.einsum("mbd,md->mb", A, theta) - y
        return np.einsum("mbd,mb->md", A, r) / A.shape[1]


# --------------------------------------------------------------------------
# Resource heterogeneity
# --------------------------------------------------------------------------
def draw_resources(adj, comp_beta=0.5, comm_beta=0.5, comp_scale=1.0,
                   comm_scale=1.0, floor=0.05, seed=0, symmetric=True):
    """Per-client computation probabilities d_i and per-link communication
    probabilities b_ij ~ Beta(beta, beta) (inverted bell for beta < 1 =
    strong heterogeneity), clipped to [floor, 1] and optionally scaled."""
    rng = np.random.default_rng(seed + 1000)
    m = len(adj)
    d = np.clip(rng.beta(comp_beta, comp_beta, m), floor, 1.0)
    b = np.clip(rng.beta(comm_beta, comm_beta, (m, m)), floor, 1.0)
    if symmetric:
        b = np.triu(b, 1)
        b = b + b.T
    b = np.where(adj, b, 0.0)
    return (np.clip(d * comp_scale, floor * comp_scale, 1.0),
            np.clip(b * comm_scale, floor * comm_scale, 1.0))


# --------------------------------------------------------------------------
# Latency bookkeeping
# --------------------------------------------------------------------------
class Latency:
    def __init__(self, adj, d, b):
        self.adj, self.d, self.b = adj, d, b
        deg = np.maximum(adj.sum(1), 1)
        self.inv_b = np.where(adj, 1.0 / np.where(adj, b, 1.0), 0.0)
        self.w_link = (1.0 / deg)[:, None] * self.inv_b
        self.trans_norm = self.w_link.sum()
        self.proc_norm = (1.0 / d).sum()
        self.slow_comp = (1.0 / d).max()
        self.slow_link = self.inv_b.max()

    def paper(self, v, vhat):
        """Normalized delay of the papers (Sec. 5 / App. P.3)."""
        return ((v / self.d).sum() / self.proc_norm
                + (self.w_link * vhat).sum() / self.trans_norm)

    def wall(self, sporadic_comp, sporadic_comm, any_comp, any_comm):
        """Synchronous wall-clock with stragglers (see module docstring)."""
        t = 0.0
        if any_comp:
            t += 1.0 if sporadic_comp else self.slow_comp
        if any_comm:
            t += 1.0 if sporadic_comm else self.slow_link
        return t


# --------------------------------------------------------------------------
# DSpodFL family (undirected)
# --------------------------------------------------------------------------
DSPOD_METHODS = {
    # name: (sporadic SGD?, sporadic aggregation?)
    "DGD": (False, False),
    "RG (sporadic aggregation)": (False, True),
    "Sporadic SGD": (True, False),
    "DFedAvg": (False, False),  # local steps + periodic full aggregation
    "DSpodFL": (True, True),
}


def run_dspodfl(prob, adj, d, b, method="DSpodFL", lr=0.05, K=500,
                fedavg_period=None, seed=0, record_every=1,
                record_states=False, t_budget=None):
    rng = np.random.default_rng(seed)
    m = prob.m
    R = metropolis_weights(adj)
    lat = Latency(adj, d, b)
    sp_comp, sp_comm = DSPOD_METHODS[method]
    if method == "DFedAvg" and fedavg_period is None:
        fedavg_period = int(np.ceil(np.mean(1.0 / d)))
    theta = prob.theta0.copy()
    iu = np.triu_indices(m, 1)
    hist = _new_hist()
    t_paper = t_wall = 0.0
    n_grad = n_msg = 0
    for k in range(K + 1):
        if k % record_every == 0:
            _record(hist, prob, theta, k, t_paper, t_wall, n_grad, n_msg,
                    record_states)
        if k == K or (t_budget is not None and t_paper >= t_budget):
            break
        v = (rng.random(m) < d) if sp_comp else np.ones(m, bool)
        if sp_comm:
            u = rng.random((m, m)) < b
            vhat = np.zeros((m, m), bool)
            vhat[iu] = u[iu]
            vhat = (vhat | vhat.T) & adj
        elif method == "DFedAvg":
            vhat = adj.copy() if (k + 1) % fedavg_period == 0 else \
                np.zeros_like(adj)
        else:
            vhat = adj.copy()
        g = prob.grads(theta, rng)
        P = R * vhat
        theta = theta + P @ theta - P.sum(1)[:, None] * theta \
            - lr * v[:, None] * g
        t_paper += lat.paper(v, vhat)
        t_wall += lat.wall(sp_comp, sp_comm, v.any(), vhat.any())
        n_grad += v.sum()
        n_msg += vhat.sum()
        if record_states:
            hist["v"].append(v.copy())
            hist["vhat"].append(vhat.copy())
    return _finish(hist)


def run_local_steps(prob, adj, local_steps, rounds, lr=0.05, seed=0,
                    gossip_steps=1, full_grad=False, trace=False,
                    step_prob=None, stop_below=None):
    """Conventional (non-sporadic) DFL: each round = `local_steps` SGD steps
    at every client followed by `gossip_steps` consensus steps with the
    Metropolis matrix. Returns per-round optimality / consensus errors
    (index 0 = initial state). full_grad=True uses full-batch gradients
    (deterministic, smooth contours). trace=True also returns the models
    after every local/gossip step as a list of (kind, theta).
    step_prob (array, one entry per client): in each of the `local_steps`
    computation slots, client i takes a gradient step only with probability
    step_prob[i] (sporadic SGD, v_i ~ Bernoulli(d_i) as in DSpodFL).
    stop_below: stop early once the optimality error falls below it."""
    rng = np.random.default_rng(seed)
    R = metropolis_weights(adj)
    W = R + np.diag(1 - R.sum(1))
    theta = prob.theta0.copy()
    opt, cons = [], []
    states = [("init", theta.copy())]
    for r in range(rounds + 1):
        bar = theta.mean(0)
        opt.append(np.sum((bar - prob.opt) ** 2))
        cons.append(np.mean(np.sum((theta - bar) ** 2, axis=1)))
        if r == rounds or (stop_below is not None and opt[-1] <= stop_below):
            break
        for _ in range(local_steps):
            g = prob.grads(theta, rng, full=full_grad)
            if step_prob is not None:
                g = g * (rng.random(prob.m) < step_prob)[:, None]
            theta = theta - lr * g
            if trace:
                states.append(("comp", theta.copy()))
        for _ in range(gossip_steps):
            theta = W @ theta
            if trace:
                states.append(("comm", theta.copy()))
    if trace:
        return np.array(opt), np.array(cons), states
    return np.array(opt), np.array(cons)


def make_directed_wheel(m):
    """Directed Wheel: client 0 is the hub. Rim clients form a directed
    ring (i -> i+1), the hub sends to every rim client, and every other rim
    client sends back to the hub. adj[i, j] = True means j -> i."""
    adj = np.zeros((m, m), dtype=bool)
    rim = list(range(1, m))
    for k, i in enumerate(rim):
        adj[rim[(k + 1) % len(rim)], i] = True   # ring i -> next
        adj[i, 0] = True                         # hub -> i
        if k % 2 == 0:
            adj[0, i] = True                     # i -> hub
    assert is_strongly_connected(adj)
    return adj


def run_local_steps_gt(prob, adj, local_steps, rounds, lr=0.1, seed=0,
                       full_grad=False, step_prob=None, stop_below=None):
    """Push-pull gradient tracking over a directed graph with tau local steps
    per round: Spod-GT (Eqs. 2-3) where every link is used in one iteration
    out of `local_steps` (vhat = 1) and no link in the others (vhat = 0).
    A is row-stochastic (receiver-chosen), B column-stochastic
    (transmitter-chosen). step_prob gives per-client gradient
    probabilities v_i ~ Bernoulli(d_i). Returns per-round optimality /
    consensus errors (index 0 = initial state)."""
    rng = np.random.default_rng(seed)
    m = prob.m
    Aw, Bw = push_pull_weights(adj)
    A = Aw + np.diag(1 - Aw.sum(1))
    B = Bw + np.diag(1 - Bw.sum(0))
    x = prob.theta0.copy()

    def gv(x):
        g = prob.grads(x, rng, full=full_grad)
        if step_prob is not None:
            g = g * (rng.random(m) < step_prob)[:, None]
        return g

    g_old = gv(x)
    y = g_old.copy()
    opt, cons = [], []
    for r in range(rounds + 1):
        bar = x.mean(0)
        opt.append(np.sum((bar - prob.opt) ** 2))
        cons.append(np.mean(np.sum((x - bar) ** 2, axis=1)))
        if r == rounds or (stop_below is not None and opt[-1] <= stop_below):
            break
        for k in range(local_steps):
            if k == 0:                      # communication iteration
                x, y = A @ x, B @ y
            x = x - lr * y
            g_new = gv(x)
            y = y + g_new - g_old
            g_old = g_new
    return np.array(opt), np.array(cons)


def run_consensus(x0, adj, local_steps, rounds, trace=False):
    """Average consensus with multiple local computation steps (as in the
    consensus study): each round, clients exchange values once
    (communication), then perform `local_steps` weighted-averaging steps
    using their own most recent value and the last values received from
    neighbors (computation):
        x_i <- r_ii x_i + sum_j r_ij x_j^{received}
    Returns per-round RMSE to the true average, disagreement (spread around
    the current mean) and mean deviation (index 0 = initial state)."""
    R = metropolis_weights(adj)
    rii = 1 - R.sum(1)
    x = x0.copy()
    target = x0.mean(0)
    rmse, disagree, bias = [], [], []
    states = [("init", x.copy())]
    for r in range(rounds + 1):
        bar = x.mean(0)
        rmse.append(np.sqrt(np.mean(np.sum((x - target) ** 2, axis=1))))
        disagree.append(np.sqrt(np.mean(np.sum((x - bar) ** 2, axis=1))))
        bias.append(np.sqrt(np.sum((bar - target) ** 2)))
        if r == rounds:
            break
        received = x.copy()
        if trace:
            states.append(("comm", x.copy()))
        for _ in range(local_steps):
            x = rii[:, None] * x + R @ received
            if trace:
                states.append(("comp", x.copy()))
    out = (np.array(rmse), np.array(disagree), np.array(bias))
    return out + (states,) if trace else out


# --------------------------------------------------------------------------
# Spod-GT family (directed)
# --------------------------------------------------------------------------
GT_METHODS = {
    # name: (sporadic SGD?, sporadic aggregation?, gradient tracking?)
    "GT (push-pull)": (False, False, True),
    "GT + sporadic aggregation": (False, True, True),
    "Sporadic DSGD (no tracking)": (True, True, False),
    "Spod-GT": (True, True, True),
}


def run_spodgt(prob, adj, p, phat, method="Spod-GT", lr=0.02, K=1000,
               seed=0, record_every=1):
    rng = np.random.default_rng(seed)
    m = prob.m
    Aw, Bw = push_pull_weights(adj)
    lat = Latency(adj, p, phat)
    sp_comp, sp_comm, track = GT_METHODS[method]
    x = prob.theta0.copy()
    v = (rng.random(m) < p) if sp_comp else np.ones(m, bool)
    gv = prob.grads(x, rng) * v[:, None]
    y = gv.copy()
    hist = _new_hist()
    t_paper = t_wall = 0.0
    n_grad = n_msg = 0
    for k in range(K + 1):
        if k % record_every == 0:
            _record(hist, prob, x, k, t_paper, t_wall, n_grad, n_msg, False)
        if k == K:
            break
        vhat = ((rng.random((m, m)) < phat) & adj) if sp_comm else adj.copy()
        Ah = Aw * vhat                  # a_ij vhat_ij   (j -> i)
        Bh = Bw * vhat                  # b_ij vhat_ij   (j -> i)
        x_half = x + Ah @ x - Ah.sum(1)[:, None] * x
        if track:
            y_half = y + Bh @ y - Bh.sum(0)[:, None] * y
            x = x_half - lr * y_half
            v_new = (rng.random(m) < p) if sp_comp else np.ones(m, bool)
            gv_new = prob.grads(x, rng) * v_new[:, None]
            y = y_half + gv_new - gv
            gv, v_used = gv_new, v_new
        else:
            v_used = (rng.random(m) < p) if sp_comp else np.ones(m, bool)
            x = x_half - lr * v_used[:, None] * prob.grads(x, rng)
        t_paper += lat.paper(v_used, vhat)
        t_wall += lat.wall(sp_comp, sp_comm, v_used.any(), vhat.any())
        n_grad += v_used.sum()
        n_msg += vhat.sum()
    return _finish(hist)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _new_hist():
    return {k: [] for k in ("k", "t_paper", "t_wall", "grads", "msgs",
                            "opt_err", "cons_err", "theta", "v", "vhat")}


def _record(hist, prob, theta, k, tp, tw, ng, nm, states):
    bar = theta.mean(0)
    hist["k"].append(k)
    hist["t_paper"].append(tp)
    hist["t_wall"].append(tw)
    hist["grads"].append(ng)
    hist["msgs"].append(nm)
    hist["opt_err"].append(np.sum((bar - prob.opt) ** 2))
    hist["cons_err"].append(np.mean(np.sum((theta - bar) ** 2, axis=1)))
    if states:
        hist["theta"].append(theta.copy())


def _finish(hist):
    return {k: (np.array(v) if len(v) else None) for k, v in hist.items()}
