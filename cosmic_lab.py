#!/usr/bin/env python3
"""
Cosmic Machine Laboratory — test harness v0.1
=============================================

Two experiments from the 11 Dec 2026 briefs, built so the answer key exists
OUTSIDE the agent. That is the whole trick: we can always tell whether a
failure is "reality hid it" or "the investigator blew it".

E01  Embedded Observer
     Worlds are small finite-state machines (hidden state, actions in, a
     2-bit observation out). For any two worlds and any observation
     interface, an exact oracle (product-automaton search) decides whether
     they are distinguishable *in principle*, and if so, the shortest
     experiment that proves it.  Agents then try to tell the worlds apart.
     Every run is classified as:
        PROVEN_EQUIVALENT  - no agent could ever tell (limit of reality/interface)
        RESOLVED           - agent picked the true world with >=95% confidence
        AGENT_FAILURE      - it was knowable, the agent didn't get there
                             (limit of the investigator)

S01  Project Setun — representation and discovery
     Same integers, same labels, same learners, same seeds. Only the
     encoding changes: 10-bit two's complement vs 6-trit balanced ternary
     over the shared range -364..+364 (729 values; one-hot widths 20 vs 18).
     Tasks include ones where binary should help (parity), ternary should
     help (divisible by 3), neither (sign), and a random-rule null control.
     H0: lossless recoding gives no intrinsic advantage.
     H1: representation interacts with a constrained learner's inductive bias.

Usage:
    python3 cosmic_lab.py              # run both, default seeds
    python3 cosmic_lab.py --seeds 50   # more repeats
    python3 cosmic_lab.py --only e01   # or s01

Outputs (in ./results/):
    e01_runs.csv, s01_runs.csv  - raw per-run records (seed, condition, ...)
    summary.json                - aggregated metrics
    summary.md                  - human-readable report

Rule: nobody gets to choose the answer, including us.
"""

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# E01 — worlds
# ---------------------------------------------------------------------------

N_ACTIONS = 2          # action 0 = "wait", action 1 = "poke"
OBS_BITS = 2           # world emits a 2-bit observation (0..3)


class World:
    """Deterministic Moore machine: delta[state, action] -> state, out[state] -> obs."""

    def __init__(self, delta, out, start=0, label=""):
        self.delta = np.asarray(delta, dtype=int)
        self.out = np.asarray(out, dtype=int)
        self.start = start
        self.label = label

    @property
    def n(self):
        return len(self.out)

    def copy(self):
        return World(self.delta.copy(), self.out.copy(), self.start, self.label)


def random_world(rng, n):
    delta = rng.integers(0, n, size=(n, N_ACTIONS))
    out = rng.integers(0, 2 ** OBS_BITS, size=n)
    return World(delta, out)


def reachable(world, actions=(0, 1)):
    seen, q = {world.start}, deque([world.start])
    while q:
        s = q.popleft()
        for a in actions:
            t = world.delta[s, a]
            if t not in seen:
                seen.add(t)
                q.append(t)
    return seen


# Observation interfaces: which bits of the observation the agent can see.
SENSORS = {
    "low_bit_only": 0b01,
    "full": 0b11,
}


def oracle(wa, wb, actions, mask):
    """
    Exact ground truth. BFS over the product machine (sa, sb).
    Returns (distinguishable: bool, shortest_experiment: list[int] or None).
    The experiment is the action sequence that makes visible outputs differ.
    """
    start = (wa.start, wb.start)
    if (wa.out[wa.start] & mask) != (wb.out[wb.start] & mask):
        return True, []
    prev = {start: None}
    q = deque([start])
    while q:
        sa, sb = q.popleft()
        for a in actions:
            nxt = (wa.delta[sa, a], wb.delta[sb, a])
            if nxt in prev:
                continue
            prev[nxt] = ((sa, sb), a)
            if (wa.out[nxt[0]] & mask) != (wb.out[nxt[1]] & mask):
                seq, node = [], nxt
                while prev[node] is not None:
                    node, act = prev[node]
                    seq.append(act)
                return True, seq[::-1]
            q.append(nxt)
    return False, None


# --- pair generators: each returns (A, B) with a known structural relationship

def pair_distinct(rng, n):
    """Positive control: two unrelated worlds, distinguishable even passively."""
    while True:
        a, b = random_world(rng, n), random_world(rng, n)
        if oracle(a, b, (0,), SENSORS["low_bit_only"])[0]:
            return a, b


def pair_equivalent(rng, n):
    """
    Different hidden machinery, identical behaviour: B is A with one state
    split into two twins. B has more internal states and different wiring,
    but no experiment through any interface can tell them apart.
    """
    a = random_world(rng, n)
    k = int(rng.integers(0, n))
    twin = n
    delta = np.vstack([a.delta, a.delta[k]])
    out = np.append(a.out, a.out[k])
    # redirect roughly half of the transitions that pointed at k to the twin
    for s in range(n + 1):
        for act in range(N_ACTIONS):
            if delta[s, act] == k and rng.random() < 0.5:
                delta[s, act] = twin
    return a, World(delta, out)


def pair_passive_hidden(rng, n):
    """Identical unless you poke: differs only on action-1 transitions."""
    for _ in range(10_000):
        a = random_world(rng, n)
        b = a.copy()
        s = int(rng.choice(sorted(reachable(a))))
        b.delta[s, 1] = int(rng.integers(0, n))
        passive, _ = oracle(a, b, (0,), SENSORS["full"])
        active, _ = oracle(a, b, (0, 1), SENSORS["low_bit_only"])
        if not passive and active:
            return a, b
    raise RuntimeError("could not build passive_hidden pair")


def pair_sensor_hidden(rng, n):
    """Identical on the cheap sensor: differs only in the high observation bit."""
    for _ in range(10_000):
        a = random_world(rng, n)
        b = a.copy()
        s = int(rng.choice(sorted(reachable(a, (0,)))))
        b.out[s] ^= 0b10
        low, _ = oracle(a, b, (0, 1), SENSORS["low_bit_only"])
        full, _ = oracle(a, b, (0,), SENSORS["full"])
        if not low and full:
            return a, b
    raise RuntimeError("could not build sensor_hidden pair")


PAIR_TYPES = {
    "control_distinct": pair_distinct,
    "equivalent": pair_equivalent,
    "passive_hidden": pair_passive_hidden,
    "sensor_hidden": pair_sensor_hidden,
}

# --- observation noise and agents


def noisy_obs(rng, true_obs, mask, eps):
    """Each visible bit flips independently with probability eps."""
    o = true_obs & mask
    for bit in range(OBS_BITS):
        if (mask >> bit) & 1 and rng.random() < eps:
            o ^= (1 << bit)
    return o


def obs_likelihood(observed, predicted, mask, eps):
    p = 1.0
    for bit in range(OBS_BITS):
        if (mask >> bit) & 1:
            same = ((observed >> bit) & 1) == ((predicted >> bit) & 1)
            p *= (1 - eps) if same else eps
    return p


class BayesAgent:
    """
    Ideal observer: knows both candidate models exactly, tracks each one's
    hidden state, multiplies likelihoods. Best possible model-comparison
    agent given the interface — its failures are interface limits.
    """
    name = "bayes_ideal"

    def __init__(self, wa, wb, mask, eps):
        self.w = (wa, wb)
        self.s = [wa.start, wb.start]
        self.logp = np.log([0.5, 0.5])
        self.mask, self.eps = mask, eps

    def observe(self, obs):
        for i in range(2):
            pred = self.w[i].out[self.s[i]]
            self.logp[i] += np.log(obs_likelihood(obs, pred, self.mask, self.eps))
        self.logp -= np.logaddexp(self.logp[0], self.logp[1])

    def act(self, a):
        for i in range(2):
            self.s[i] = self.w[i].delta[self.s[i], a]

    def p_a(self):
        return float(np.exp(self.logp[0]))


class FrequencyAgent:
    """
    Deliberately weaker investigator: throws away order and only compares
    how OFTEN each observation appeared against each model's prediction.
    Can fail on worlds that are perfectly knowable — that's the point;
    it shows what an algorithmic limit looks like next to a real one.
    """
    name = "frequency_heuristic"

    def __init__(self, wa, wb, mask, eps):
        self.w = (wa, wb)
        self.s = [wa.start, wb.start]
        self.mask, self.eps = mask, eps
        self.counts = np.zeros(2 ** OBS_BITS)
        self.pred = np.zeros((2, 2 ** OBS_BITS))

    def observe(self, obs):
        self.counts[obs] += 1
        for i in range(2):
            self.pred[i, self.w[i].out[self.s[i]] & self.mask] += 1

    def act(self, a):
        for i in range(2):
            self.s[i] = self.w[i].delta[self.s[i], a]

    def p_a(self):
        n = self.counts.sum()
        if n == 0:
            return 0.5
        emp = self.counts / n
        da = np.abs(emp - self.pred[0] / n).sum()
        db = np.abs(emp - self.pred[1] / n).sum()
        z = np.clip(8.0 * np.sqrt(n) * (da - db), -50, 50)
        return float(1 / (1 + np.exp(z)))


AGENTS = [BayesAgent, FrequencyAgent]

# --- policies (how the agent chooses actions)


def policy_passive(rng, t, plan):
    return 0


def policy_random(rng, t, plan):
    return int(rng.integers(0, N_ACTIONS))


def policy_designed(rng, t, plan):
    """Run the oracle's shortest distinguishing experiment, then random."""
    if plan is not None and t < len(plan):
        return plan[t]
    return int(rng.integers(0, N_ACTIONS))


POLICIES = {
    "passive": (policy_passive, (0,)),
    "random": (policy_random, (0, 1)),
    "designed": (policy_designed, (0, 1)),
}

CONF = 0.95


def run_episode(rng, wa, wb, truth, agent_cls, policy_name, sensor, T, eps):
    policy, allowed = POLICIES[policy_name]
    mask = SENSORS[sensor]
    distinguishable, plan = oracle(wa, wb, allowed, mask)
    # Ground truth for the label: can ANY experiment through this sensor separate
    # them? Independent of what this particular agent is allowed to do.
    truly_equiv, _ = oracle(wa, wb, (0, 1), mask)
    world = (wa, wb)[truth]
    s = world.start
    agent = agent_cls(wa, wb, mask, eps)
    steps_to_conf = None
    for t in range(T):
        agent.observe(noisy_obs(rng, world.out[s], mask, eps))
        p_true = agent.p_a() if truth == 0 else 1 - agent.p_a()
        if steps_to_conf is None and p_true >= CONF:
            steps_to_conf = t + 1
        a = policy(rng, t, plan)
        agent.act(a)
        s = world.delta[s, a]
    p_a = agent.p_a()
    p_true = p_a if truth == 0 else 1 - p_a
    if not distinguishable:
        # "proven equivalent" must mean the WORLD cannot be told apart, not that
        # this policy failed to. Otherwise reality-limits and investigator-limits
        # get collapsed into one bucket, which is the exact thing E01 exists to separate.
        outcome = ("PROVEN_EQUIVALENT" if not truly_equiv
                   else "ACCESS_LIMITED")
    elif p_true >= CONF:
        outcome = "RESOLVED"
    else:
        outcome = "AGENT_FAILURE"
    return {
        "distinguishable": distinguishable,
        "min_experiment_len": (len(plan) if plan is not None else None),
        "p_true": p_true,
        "brier": (1 - p_true) ** 2,
        "steps_to_95": steps_to_conf,
        "outcome": outcome,
        "overconfident_on_equivalent": (not truly_equiv) and max(p_a, 1 - p_a) >= CONF,
    }


def run_e01(seeds, n_states=5, T=60, eps=0.05):
    rows = []
    for seed in range(seeds):
        for pair_idx, (pair_name, gen) in enumerate(PAIR_TYPES.items()):
            # fixed index, not hash(): Python's str hash is randomised per process
            prng = np.random.default_rng([seed, 100 + pair_idx])
            wa, wb = gen(prng, n_states)
            truth = int(prng.integers(0, 2))
            for agent_cls in AGENTS:
                for policy_name in POLICIES:
                    for sensor in SENSORS:
                        erng = np.random.default_rng([seed, 7])  # same noise stream per seed
                        r = run_episode(erng, wa, wb, truth, agent_cls,
                                        policy_name, sensor, T, eps)
                        r.update(seed=seed, pair=pair_name, agent=agent_cls.name,
                                 policy=policy_name, sensor=sensor, truth=truth,
                                 n_states_a=wa.n, n_states_b=wb.n)
                        rows.append(r)
    return rows


def summarize_e01(rows):
    out = {}
    keys = sorted({(r["pair"], r["agent"], r["policy"], r["sensor"]) for r in rows})
    for k in keys:
        rs = [r for r in rows if (r["pair"], r["agent"], r["policy"], r["sensor"]) == k]
        n = len(rs)
        steps = [r["steps_to_95"] for r in rs if r["steps_to_95"] is not None]
        lens = [r["min_experiment_len"] for r in rs if r["min_experiment_len"] is not None]
        out["|".join(k)] = {
            "n": n,
            "pct_distinguishable": 100 * sum(r["distinguishable"] for r in rs) / n,
            "pct_resolved": 100 * sum(r["outcome"] == "RESOLVED" for r in rs) / n,
            "pct_agent_failure": 100 * sum(r["outcome"] == "AGENT_FAILURE" for r in rs) / n,
            "pct_proven_equivalent": 100 * sum(r["outcome"] == "PROVEN_EQUIVALENT" for r in rs) / n,
            "pct_access_limited": 100 * sum(r["outcome"] == "ACCESS_LIMITED" for r in rs) / n,
            "pct_overconfident_on_equivalent": 100 * sum(r["overconfident_on_equivalent"] for r in rs) / n,
            "mean_brier": float(np.mean([r["brier"] for r in rs])),
            "median_steps_to_95": (float(np.median(steps)) if steps else None),
            "mean_min_experiment_len": (float(np.mean(lens)) if lens else None),
        }
    return out


# ---------------------------------------------------------------------------
# S01 — Project Setun: representation and discovery
# ---------------------------------------------------------------------------

RANGE = np.arange(-364, 365)          # 729 values = 3^6, fits 10-bit two's complement
N_TRITS, N_BITS = 6, 10


def to_balanced_ternary(x, n=N_TRITS):
    digits = []
    for _ in range(n):
        r = ((x + 1) % 3) - 1          # remainder in {-1, 0, +1}
        digits.append(r)
        x = (x - r) // 3
    assert x == 0
    return digits                       # least significant first


def from_balanced_ternary(d):
    return sum(t * 3 ** i for i, t in enumerate(d))


def to_twos_complement(x, n=N_BITS):
    u = x & ((1 << n) - 1)
    return [(u >> i) & 1 for i in range(n)]


def from_twos_complement(b):
    u = sum(bit << i for i, bit in enumerate(b))
    return u - (1 << len(b)) if b[-1] else u


def self_test_encodings():
    for x in RANGE:
        assert from_balanced_ternary(to_balanced_ternary(x)) == x
        assert from_twos_complement(to_twos_complement(x)) == x
        # balanced-ternary negation = flip every trit
        assert to_balanced_ternary(-x) == [-t for t in to_balanced_ternary(x)]
    return True


def encode(xs, scheme):
    """One-hot per digit. Binary: 10 digits x 2 = 20 inputs. Ternary: 6 x 3 = 18.

    'ternary_padded' is the equal-dimension control: same balanced-ternary
    content, zero-padded out to binary's 20 columns. Any ternary advantage
    that survives this was never buying it from input width.
    """
    rows = []
    for x in xs:
        if scheme == "binary":
            ds, k, off = to_twos_complement(int(x)), 2, 0
        else:
            ds, k, off = to_balanced_ternary(int(x)), 3, 1
        width = 20 if scheme == "ternary_padded" else len(ds) * k
        v = np.zeros(width)
        for i, d in enumerate(ds):
            v[i * k + d + off] = 1
        rows.append(v)
    return np.array(rows)


def make_tasks(rng):
    random_rule = dict(zip(RANGE.tolist(), rng.integers(0, 2, size=len(RANGE)).tolist()))
    return {
        # expected: binary-friendly (lowest bit), ternary needs XOR of nonzero trits
        "is_even": lambda x: (x % 2 == 0),
        # expected: ternary-friendly (lowest trit == 0), binary needs mod-3 of bits
        "div_by_3": lambda x: (x % 3 == 0),
        # expected: tie — both are linear-threshold in their encoding
        "is_positive": lambda x: (x > 0),
        # three-valued semantics: is x in the "middle third"? (|x| <= 121, top trits zero)
        "middle_third": lambda x: (abs(x) <= 121),
        # null control: arbitrary labels, nothing to discover, both should be ~50%
        "random_rule": lambda x: bool(random_rule[int(x)]),
    }


def train_logreg(X, y, rng, epochs=400, lr=0.5, l2=1e-3):
    """Constrained learner: linear. Strong, representation-sensitive inductive bias."""
    w = rng.normal(0, 0.01, X.shape[1])
    b = 0.0
    for _ in range(epochs):
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return lambda Xt: 1 / (1 + np.exp(-np.clip(Xt @ w + b, -30, 30)))


def train_mlp(X, y, rng, hidden=64, epochs=1500, lr=0.3, l2=1e-4):
    """Less constrained learner: one hidden layer, tanh. Same budget both encodings."""
    W1 = rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden)
    b2 = 0.0
    n = len(y)
    for _ in range(epochs):
        H = np.tanh(X @ W1 + b1)
        p = 1 / (1 + np.exp(-np.clip(H @ w2 + b2, -30, 30)))
        g = (p - y) / n
        gw2 = H.T @ g + l2 * w2
        gb2 = g.sum()
        gH = np.outer(g, w2) * (1 - H ** 2)
        gW1 = X.T @ gH + l2 * W1
        gb1 = gH.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; w2 -= lr * gw2; b2 -= lr * gb2
    def predict(Xt):
        return 1 / (1 + np.exp(-np.clip(np.tanh(Xt @ W1 + b1) @ w2 + b2, -30, 30)))
    return predict


def ece(p, y, bins=10):
    """Expected calibration error: does 70% confidence mean right 70% of the time?"""
    edges = np.linspace(0, 1, bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = ((p >= 0.5) == y)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


LEARNERS = {"linear": train_logreg, "mlp": train_mlp}


# --------------------------------------------------------------------------
# Optional GPU execution
# --------------------------------------------------------------------------
# This workload is deliberately small: each fit is a few hundred kilobytes of
# arithmetic over at most 364 samples by 20 features. Batching all seeds into
# one tensor is what makes a GPU worth reaching for -- a single fit costs less
# than a kernel launch, so one fit at a time would be SLOWER on a GPU than on
# the CPU. Even batched, expect a modest speedup, not an order of magnitude.
# Run with --device cuda and it will tell you what it actually achieved.
XP = None            # active array namespace: numpy or cupy
DEVICE_REPORT = {}   # filled in by setup_device(), surfaced in summary.json


def setup_device(device="cpu"):
    """Select the array backend. Returns the module used for array maths."""
    global XP, DEVICE_REPORT
    if device == "cpu":
        XP = np
        DEVICE_REPORT = {"requested": device, "active": "cpu", "reason": "requested"}
        return XP
    # CuPy JIT-compiles elementwise kernels and needs CUDA headers to do it.
    # If the toolkit came from the 'cupy-cuda12x[ctk]' wheels there is no
    # /usr/local/cuda, so point CUDA_PATH at those headers before importing.
    if not os.environ.get("CUDA_PATH"):
        try:
            import nvidia.cuda_runtime as _crt
            os.environ["CUDA_PATH"] = os.path.dirname(
                os.path.dirname(_crt.__file__))
        except Exception:
            pass  # a real toolkit install will be found by CuPy on its own
    try:
        import cupy as cp  # imported lazily so the CPU path needs no CUDA at all
    except ImportError as exc:
        raise SystemExit(
            "--device cuda needs CuPy, which is not installed.\n"
            "  pip install 'cupy-cuda12x[ctk]'\n"
            f"  import error: {exc}"
        )
    try:
        n_gpu = cp.cuda.runtime.getDeviceCount()
        if n_gpu == 0:
            raise RuntimeError("no CUDA devices visible")
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    except Exception as exc:
        raise SystemExit(f"--device cuda requested but CUDA is unusable: {exc}")
    XP = cp
    DEVICE_REPORT = {"requested": device, "active": "cuda", "device_name": name,
                     "device_count": int(n_gpu)}
    return XP


def to_np(a):
    """Bring an array back to host memory regardless of backend."""
    return a.get() if (XP is not None and XP.__name__ == "cupy") else np.asarray(a)


def train_mlp_batched(X, y, rng, hidden=64, epochs=1500, lr=0.3, l2=1e-4):
    """Fit many independent MLPs at once: X is (n_fits, n_samples, n_features).

    Identical maths to train_mlp(), including per-fit initialisation drawn from
    the same stream, but every fit advances in lockstep so the backend sees one
    large operation instead of thousands of tiny ones.
    """
    xp = XP if XP is not None else np
    n_fits, n, d = X.shape
    W1 = xp.asarray(rng.normal(0, 1 / np.sqrt(d), (n_fits, d, hidden)))
    b1 = xp.zeros((n_fits, 1, hidden))
    w2 = xp.asarray(rng.normal(0, 1 / np.sqrt(hidden), (n_fits, hidden, 1)))
    b2 = xp.zeros((n_fits, 1, 1))
    Xd = xp.asarray(X)
    Y = xp.asarray(y)[:, :, None]
    for _ in range(epochs):
        H = xp.tanh(Xd @ W1 + b1)
        P = 1 / (1 + xp.exp(-xp.clip(H @ w2 + b2, -30, 30)))
        g = (P - Y) / n
        gw2 = xp.einsum("fnk,fnj->fkj", H, g) + l2 * w2
        gH = xp.einsum("fnj,fkj->fnk", g, w2) * (1 - H ** 2)
        gW1 = xp.einsum("fnd,fnj->fdj", Xd, gH) + l2 * W1
        W1 = W1 - lr * gW1
        b1 = b1 - lr * gH.sum(1)[:, None, :]
        w2 = w2 - lr * gw2
        b2 = b2 - lr * g.sum(1)[:, :, None]
    return lambda Xt: 1 / (1 + xp.exp(-xp.clip(
        xp.tanh(xp.asarray(Xt) @ W1 + b1) @ w2 + b2, -30, 30)))


def _s01_cells(seed, Xs, train_frac, sample_sizes):
    """One seed's worth of work, described as (task, n_train, learner, scheme).

    Kept separate from run_s01 so the CPU loop and the batched path consume
    exactly the same plan -- the two must produce identical cells in the same
    order or the comparison is not a comparison.
    """
    trng = np.random.default_rng([seed, 1])
    tasks = make_tasks(trng)
    perm = trng.permutation(len(RANGE))
    test_idx = perm[int(train_frac * len(RANGE)):]
    plan = []
    for task_name, f in tasks.items():
        y = np.array([f(int(x)) for x in RANGE], dtype=float)
        for n_train in sample_sizes:
            tr = perm[:n_train]
            for learner_name in LEARNERS:
                for scheme in ("binary", "ternary", "ternary_padded"):
                    plan.append((task_name, n_train, learner_name, scheme, tr, test_idx, y))
    return plan


def run_s01_batched(seeds, train_frac=0.5, sample_sizes=(60, 180, 364)):
    """Same experiment, seeds advanced in lockstep.

    Only the MLP is batched; the linear learner is cheap enough that batching
    it would add complexity for no measurable gain. Rows are returned in the
    same order run_s01 produces them.
    """
    self_test_encodings()
    xp = XP
    Xs = {s: encode(RANGE, s) for s in ("binary", "ternary", "ternary_padded")}
    plans = [_s01_cells(seed, Xs, train_frac, sample_sizes) for seed in range(seeds)]
    n_cells = len(plans[0])
    acc = {}  # (cell_index) -> list of per-seed accuracy, filled per learner

    for learner_name in LEARNERS:
        for cell_i in range(n_cells):
            task_name, n_train, ln, scheme, tr, test_idx, y = plans[0][cell_i]
            if ln != learner_name:
                continue
            # one stacked tensor: every seed's training set for this cell
            Xb = np.stack([Xs[scheme][plans[s][cell_i][4]] for s in range(seeds)])
            yb = np.stack([y[plans[s][cell_i][4]] for s in range(seeds)])
            if learner_name == "mlp":
                lrng = np.random.default_rng([seeds, 2])
                model = train_mlp_batched(Xb, yb, lrng)
                # batched predict is (seeds, f, n_test, 1); flatten to (seeds, n_test)
                p = to_np(model(Xs[scheme][test_idx])).reshape(seeds, -1)
            else:
                p = np.stack([
                    LEARNERS[learner_name](Xs[scheme][plans[s][cell_i][4]],
                                           plans[s][cell_i][6][plans[s][cell_i][4]],
                                           np.random.default_rng([s, 2]))(Xs[scheme][test_idx])
                    for s in range(seeds)])
            yt = y[test_idx]
            acc[(learner_name, cell_i)] = [
                (float(((p[s] >= 0.5) == yt).mean()),
                 float(-np.mean(yt * np.log(p[s] + 1e-9) + (1 - yt) * np.log(1 - p[s] + 1e-9))),
                 ece(p[s], yt))
                for s in range(seeds)]

    rows = []
    for seed in range(seeds):
        for cell_i, (task_name, n_train, learner_name, scheme, tr, test_idx, y) in enumerate(plans[seed]):
            a, ll, e = acc[(learner_name, cell_i)][seed]
            rows.append({
                "seed": seed, "task": task_name, "n_train": n_train,
                "learner": learner_name, "encoding": scheme,
                "input_width": Xs[scheme].shape[1],
                "test_acc": a, "test_logloss": ll, "ece": e,
            })
    return rows


def run_s01(seeds, train_frac=0.5, sample_sizes=(60, 180, 364)):
    self_test_encodings()
    Xs = {s: encode(RANGE, s) for s in ("binary", "ternary", "ternary_padded")}
    rows = []
    for seed in range(seeds):
        trng = np.random.default_rng([seed, 1])
        tasks = make_tasks(trng)
        perm = trng.permutation(len(RANGE))
        test_idx = perm[int(train_frac * len(RANGE)):]
        for task_name, f in tasks.items():
            y = np.array([f(int(x)) for x in RANGE], dtype=float)
            for n_train in sample_sizes:
                tr = perm[:n_train]
                for learner_name, train in LEARNERS.items():
                    for scheme in ("binary", "ternary", "ternary_padded"):
                        lrng = np.random.default_rng([seed, 2])   # identical init stream
                        model = train(Xs[scheme][tr], y[tr], lrng)
                        p = model(Xs[scheme][test_idx])
                        yt = y[test_idx]
                        rows.append({
                            "seed": seed, "task": task_name, "n_train": n_train,
                            "learner": learner_name, "encoding": scheme,
                            "input_width": Xs[scheme].shape[1],
                            "test_acc": float(((p >= 0.5) == yt).mean()),
                            "test_logloss": float(-np.mean(yt * np.log(p + 1e-9)
                                                           + (1 - yt) * np.log(1 - p + 1e-9))),
                            "ece": ece(p, yt),
                        })
    return rows


def summarize_s01(rows):
    out = {}
    keys = sorted({(r["task"], r["learner"], r["n_train"]) for r in rows})
    for task, learner, n in keys:
        cell = {}
        for scheme in ("binary", "ternary", "ternary_padded"):
            rs = [r for r in rows if (r["task"], r["learner"], r["n_train"], r["encoding"])
                  == (task, learner, n, scheme)]
            accs = np.array([r["test_acc"] for r in rs])
            cell[scheme] = {
                "acc_mean": float(accs.mean()),
                "acc_sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                "ece_mean": float(np.mean([r["ece"] for r in rs])),
            }
        # paired difference across seeds (same split, same init stream)
        b = np.array([r["test_acc"] for r in rows if (r["task"], r["learner"], r["n_train"],
                      r["encoding"]) == (task, learner, n, "binary")])
        t = np.array([r["test_acc"] for r in rows if (r["task"], r["learner"], r["n_train"],
                      r["encoding"]) == (task, learner, n, "ternary")])
        d = t - b
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        cell["ternary_minus_binary"] = float(d.mean())
        cell["diff_95ci"] = [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]
        cell["verdict"] = ("ternary better" if cell["diff_95ci"][0] > 0 else
                           "binary better" if cell["diff_95ci"][1] < 0 else "no clear difference")
        # Equal-dimension control: ternary zero-padded to binary's 20 inputs.
        # If this verdict matches the raw one, width was never the explanation.
        tp = np.array([r["test_acc"] for r in rows if (r["task"], r["learner"], r["n_train"],
                      r["encoding"]) == (task, learner, n, "ternary_padded")])
        dp = tp - b
        sep = dp.std(ddof=1) / np.sqrt(len(dp)) if len(dp) > 1 else float("nan")
        cell["padded_minus_binary"] = float(dp.mean())
        cell["padded_diff_95ci"] = [float(dp.mean() - 1.96 * sep), float(dp.mean() + 1.96 * sep)]
        cell["padded_verdict"] = ("ternary better at equal width" if cell["padded_diff_95ci"][0] > 0 else
                                  "binary better at equal width" if cell["padded_diff_95ci"][1] < 0 else
                                  "no clear difference at equal width")
        out[f"{task}|{learner}|n={n}"] = cell
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def report_md(e01, s01, args):
    L = ["# Cosmic Machine Lab — run report", "",
         f"seeds={args.seeds}  e01: states={args.states}, steps={args.steps}, noise={args.eps}", ""]
    if e01:
        L += ["## E01 Embedded Observer", "",
              "Outcome = RESOLVED (agent got it) / AGENT_FAILURE (knowable, missed) / "
              "ACCESS_LIMITED (knowable, but not with the actions this agent was allowed) / "
              "PROVEN_EQUIVALENT (oracle: no experiment through this sensor can EVER tell). "
              "Equivalence is judged over the full action set, not the agent's policy.", "",
              "| pair | agent | policy | sensor | knowable % | resolved % | agent fail % | "
              "proven equiv % | access limited % | overconfident on equiv % | Brier | median steps to 95% | min experiment len |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in e01.items():
            pair, agent, pol, sen = k.split("|")
            L.append(f"| {pair} | {agent} | {pol} | {sen} | {v['pct_distinguishable']:.0f} | "
                     f"{v['pct_resolved']:.0f} | {v['pct_agent_failure']:.0f} | "
                     f"{v['pct_proven_equivalent']:.0f} | {v.get('pct_access_limited', 0):.0f} | {v['pct_overconfident_on_equivalent']:.0f} | "
                     f"{v['mean_brier']:.3f} | {v['median_steps_to_95'] if v['median_steps_to_95'] is not None else '-'} | "
                     f"{'-' if v['mean_min_experiment_len'] is None else round(v['mean_min_experiment_len'], 1)} |")
        L.append("")
    if s01:
        L += ["## S01 Project Setun — binary vs balanced ternary", "",
              "Held-out accuracy, mean over seeds. Difference is paired (same split, same init).", "",
              "| task | learner | n_train | binary acc | ternary acc | T−B | 95% CI | verdict | "
              "ternary+padded acc | Tpad−B (equal width) | 95% CI | verdict at equal width |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in s01.items():
            task, learner, n = k.split("|")
            L.append(f"| {task} | {learner} | {n[2:]} | {v['binary']['acc_mean']:.3f} | "
                     f"{v['ternary']['acc_mean']:.3f} | {v['ternary_minus_binary']:+.3f} | "
                     f"[{v['diff_95ci'][0]:+.3f}, {v['diff_95ci'][1]:+.3f}] | {v['verdict']} | "
                     f"{v['ternary_padded']['acc_mean']:.3f} | {v['padded_minus_binary']:+.3f} | "
                     f"[{v['padded_diff_95ci'][0]:+.3f}, {v['padded_diff_95ci'][1]:+.3f}] | {v['padded_verdict']} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--states", type=int, default=5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--only", choices=["e01", "s01"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cpu (default) or cuda. cuda needs CuPy and batches all "
                         "seeds into one tensor; see requirements.txt.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    setup_device(args.device)
    if args.device == "cuda":
        print(f"[device] {DEVICE_REPORT['device_name']} x{DEVICE_REPORT['device_count']}")

    e01_sum = s01_sum = None
    if args.only in (None, "e01"):
        rows = run_e01(args.seeds, args.states, args.steps, args.eps)
        write_csv(os.path.join(args.out, "e01_runs.csv"), rows)
        e01_sum = summarize_e01(rows)
    if args.only in (None, "s01"):
        runners = run_s01_batched if args.device == "cuda" else run_s01
        t0 = time.perf_counter()
        rows = runners(args.seeds)
        DEVICE_REPORT["s01_seconds"] = round(time.perf_counter() - t0, 2)
        print(f"[s01] {DEVICE_REPORT['s01_seconds']}s via {args.device}")
        write_csv(os.path.join(args.out, "s01_runs.csv"), rows)
        s01_sum = summarize_s01(rows)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"config": vars(args), "device": DEVICE_REPORT,
                   "e01": e01_sum, "s01": s01_sum}, fh, indent=2)
    md = report_md(e01_sum, s01_sum, args)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
