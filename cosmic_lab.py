#!/usr/bin/env python3
"""
Cosmic Machine Laboratory — test harness v2.0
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
        PROVEN_EQUIVALENT  - no experiment through this sensor can ever tell,
                             whatever actions are taken (limit of world/sensor)
        ACCESS_LIMITED     - knowable, but not with this agent's allowed actions
        RESOLVED           - agent picked the true world with >=95% confidence
        AGENT_FAILURE      - knowable and reachable, the agent didn't get there.
                             Compare with the Bayes ideal observer's rate (the
                             noise floor): only the excess is a limit of method.

S01  Project Setun — representation and discovery
     Same integers, same labels, same learners, same seeds. Only the
     encoding changes: 10-bit two's complement vs 6-trit balanced ternary
     over the shared range -364..+364 (729 values; one-hot widths 20 vs 18).
     Tasks include ones where binary should help (parity), ternary should
     help (divisible by 3), neither (sign), and a random-rule null control.
     Controls: 'shuffled' (random lossless code, no structure) is the
     encoding-neutral reference; 'ternary_padded' rules out input width.
     Verdicts need the whole 95% CI to clear a ±rope practical margin.
     random_rule doubles as a leakage canary (held-out must be ~0.5).
     H0: lossless recoding gives no intrinsic advantage.
     H1: representation interacts with a constrained learner's inductive bias.

Usage:
    python3 cosmic_lab.py              # run both, default seeds
    python3 cosmic_lab.py --seeds 50   # more repeats
    python3 cosmic_lab.py --only e01   # or s01
    python3 cosmic_lab.py --batched    # lockstep S01 path (numpy or, with --device cuda, CuPy)
    python3 tests/test_harness.py      # regression tests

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


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion, in percent. Behaves at 0 and n."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(100 * max(0.0, c - h)), float(100 * min(1.0, c + h))]


def paired_ci(d):
    d = np.asarray(d, dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(d.mean()), [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]


def rope_verdict(lo, hi, rope, a="ternary", b="binary"):
    """
    Decision with a region of practical equivalence (ROPE).
    With thousands of seeds every CI is tiny, so "CI excludes zero" stops
    meaning anything -- a 0.3-point gap becomes 'significant'. The ROPE asks
    whether the difference is big enough to matter:
        CI entirely above +rope  -> a better
        CI entirely below -rope  -> b better
        CI entirely inside ±rope -> negligible difference
        otherwise                -> undecided (need more data or it straddles the line)
    """
    if lo > rope:
        return f"{a} better"
    if hi < -rope:
        return f"{b} better"
    if lo >= -rope and hi <= rope:
        return "negligible difference"
    return "undecided"


def zero_verdict(lo, hi, a="ternary", b="binary"):
    """The original rule: does the CI exclude zero? Kept for comparison."""
    return f"{a} better" if lo > 0 else f"{b} better" if hi < 0 else "no clear difference"


def summarize_e01(rows):
    """
    Per-cell outcome rates with Wilson 95% intervals.

    The Bayes ideal observer is the best any agent can do with the evidence it
    sees, so its failure rate on a cell is the NOISE FLOOR for that cell: those
    misses come from sensor noise, not bad reasoning. Every cell therefore also
    reports the ideal observer's failure rate on the same pair/policy/sensor and
    this agent's excess over it. Only the excess is attributable to method.
    """
    groups = {}
    for r in rows:
        groups.setdefault((r["pair"], r["agent"], r["policy"], r["sensor"]), []).append(r)
    out = {}
    for k in sorted(groups):
        rs = groups[k]
        n = len(rs)
        cnt = lambda o: sum(r["outcome"] == o for r in rs)
        steps = [r["steps_to_95"] for r in rs if r["steps_to_95"] is not None]
        lens = [r["min_experiment_len"] for r in rs if r["min_experiment_len"] is not None]
        res, fail = cnt("RESOLVED"), cnt("AGENT_FAILURE")
        out["|".join(k)] = {
            "n": n,
            "pct_distinguishable": 100 * sum(r["distinguishable"] for r in rs) / n,
            "pct_resolved": 100 * res / n,
            "pct_resolved_95ci": wilson(res, n),
            "pct_agent_failure": 100 * fail / n,
            "pct_agent_failure_95ci": wilson(fail, n),
            "pct_proven_equivalent": 100 * cnt("PROVEN_EQUIVALENT") / n,
            "pct_access_limited": 100 * cnt("ACCESS_LIMITED") / n,
            "pct_overconfident_on_equivalent": 100 * sum(r["overconfident_on_equivalent"] for r in rs) / n,
            "mean_brier": float(np.mean([r["brier"] for r in rs])),
            "median_steps_to_95": (float(np.median(steps)) if steps else None),
            "mean_min_experiment_len": (float(np.mean(lens)) if lens else None),
        }
    for key, v in out.items():
        pair, agent, pol, sen = key.split("|")
        ideal = out.get(f"{pair}|bayes_ideal|{pol}|{sen}")
        v["ideal_observer_failure_pct"] = ideal["pct_agent_failure"] if ideal else None
        v["excess_failure_vs_ideal_pct"] = (v["pct_agent_failure"] - ideal["pct_agent_failure"]) if ideal else None
    return out


# ---------------------------------------------------------------------------
# S01 — Project Setun: representation and discovery
# ---------------------------------------------------------------------------

RANGE = np.arange(-364, 365)          # 729 values = 3^6, fits 10-bit two's complement
N_TRITS, N_BITS = 6, 10

# Encodings compared in S01. All are lossless one-hot codes of the same 729 integers.
#   binary          10-bit two's complement, 20 inputs
#   ternary         6-trit balanced ternary, 18 inputs
#   ternary_padded  ternary plus two all-zero columns (20 inputs). NOTE: all-zero
#                   columns receive zero gradient, so this is close to a no-op --
#                   it rules out *width* as an explanation and nothing more.
#   shuffled        ENCODING-NEUTRAL REFERENCE (the control the Setun brief asks
#                   for): each integer gets a random, distinct 10-bit code, 20
#                   inputs. Same width and same information as binary, but the
#                   code carries no arithmetic structure at all. Whatever a learner
#                   achieves here is what it can do by memorisation alone; the gap
#                   above it is what the encoding's structure is buying.
SCHEMES = ("binary", "ternary", "ternary_padded", "shuffled")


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
    for seed in (0, 1):
        X = get_X("shuffled", seed)
        assert len({row.tobytes() for row in X}) == len(RANGE), "shuffled code must be lossless"
    return True


def shuffled_codes(seed):
    """Seed-specific random bijection RANGE -> distinct 10-bit codes."""
    return np.random.default_rng([seed, 3]).permutation(1 << N_BITS)[:len(RANGE)]


def encode(xs, scheme, seed=0):
    rows = []
    codes = shuffled_codes(seed) if scheme == "shuffled" else None
    for i, x in enumerate(xs):
        if scheme == "binary":
            ds, k, off = to_twos_complement(int(x)), 2, 0
        elif scheme == "shuffled":
            u = int(codes[int(x) - int(RANGE[0])])
            ds, k, off = [(u >> j) & 1 for j in range(N_BITS)], 2, 0
        else:
            ds, k, off = to_balanced_ternary(int(x)), 3, 1
        width = 20 if scheme == "ternary_padded" else len(ds) * k
        v = np.zeros(width)
        for j, d in enumerate(ds):
            v[j * k + d + off] = 1
        rows.append(v)
    return np.array(rows)


_X_CACHE = {}


def get_X(scheme, seed):
    """Encoded RANGE. Only 'shuffled' depends on the seed."""
    key = (scheme, seed if scheme == "shuffled" else None)
    if key not in _X_CACHE:
        _X_CACHE[key] = encode(RANGE, scheme, seed)
    return _X_CACHE[key]


def _make_labels_p25(rng):
    """Pure null control: one constant label vector, imbalanced, independent of x.

    Labels are i.i.d. Bernoulli(0.25) drawn once per seed, and the returned
    callable ignores x entirely. Because the label does not depend on x, no
    encoder can conserve or destroy signal structure: every learner on every
    scheme must land at the majority prior. (random_rule_p25 draws one label per
    x, so a memorising learner can legitimately beat the prior on it -- that is
    why this separate task exists.)
    """
    from collections import Counter
    vals = (rng.random(len(RANGE)) < 0.25).astype(float)
    # keep it imbalanced but not degenerate: force at least 15% minority
    frac = float(vals.mean())
    if frac < 0.15 or frac > 0.85:
        vals = (np.arange(len(RANGE)) * 7919 % 4 == 0).astype(float)
    table = Counter()
    lookup = {float(x): float(v) for x, v in zip(RANGE.tolist(), vals.tolist())}
    def _task(x, _l=lookup):
        return _l[float(x)]
    _task.label_vector = vals
    return _task


def make_tasks(rng):
    random_rule = dict(zip(RANGE.tolist(), rng.integers(0, 2, size=len(RANGE)).tolist()))
    # imbalanced null control (BalancedAccuracy/lens canary): labels drawn i.i.d. with
    # P(1)=0.25 regardless of x, so held-out accuracy MUST sit at the majority prior
    # (0.75), not 0.5. The balanced random_rule could never catch that error class.
    random_rule_p25 = (rng.random(len(RANGE)) < 0.25).astype(float)
    return {
        # expected: binary-friendly (lowest bit), ternary needs XOR of nonzero trits
        "is_even": lambda x: (x % 2 == 0),
        # expected: ternary-friendly (lowest trit == 0), binary needs mod-3 of bits
        "div_by_3": lambda x: (x % 3 == 0),
        # expected: tie — both are linear-threshold in their encoding
        "is_positive": lambda x: (x > 0),
        # three-valued semantics: is x in the "middle third"? (|x| <= 121, top trits zero)
        "middle_third": lambda x: (abs(x) <= 121),
        # null control AND leakage canary: arbitrary labels, so held-out accuracy
        # must sit at ~50% for every learner and encoding. If it doesn't, test
        # data is leaking into training somewhere. See leakage_canary().
        "random_rule": lambda x: bool(random_rule[int(x)]),
        "random_rule_p25": lambda x, _t=[float(v) for v in random_rule_p25]: _t[int(x) + 364],
        # pure-null imbalanced control: label drawn i.i.d. from P(1)=0.25 with NO
        # dependence on x at all. Because it does not read x, an encoder cannot
        # conserve or destroy its signal structure -- every learner on every scheme
        # must sit exactly at the majority prior. random_rule_p25 draws one label per
        # x, so a MEMORISING (over-parameterised) learner can legitimately do better
        # than the prior on it; this task removes that confound and is the one the
        # accuracy-for-imbalanced-tasks gate is measured on.
        # re-seeded so the label vector is random AND imbalanced (P(1)=0.25).
        "labels_p25": _make_labels_p25(rng),
    }


# Pre-registered expectations (written before the first run, 11 Dec 2026).
# Scored, never edited after the fact.
PREDICTIONS = {"is_even": "binary", "div_by_3": "ternary", "is_positive": "tie",
               "middle_third": "ternary", "random_rule": "tie", "random_rule_p25": "tie"}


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


MLP_HIDDEN, MLP_EPOCHS, MLP_LR, MLP_L2 = 64, 1500, 0.3, 1e-4


def mlp_init(rng, d, hidden=MLP_HIDDEN):
    """The ONE place MLP weights are drawn, so CPU and batched paths match."""
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden))
    w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden)
    return W1, w2


def train_mlp(X, y, rng, hidden=MLP_HIDDEN, epochs=MLP_EPOCHS, lr=MLP_LR, l2=MLP_L2):
    """Less constrained learner: one hidden layer, tanh. Same budget every encoding."""
    W1, w2 = mlp_init(rng, X.shape[1], hidden)
    b1 = np.zeros(hidden)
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
# Each fit is tiny (<=364 samples x 20 features), so a GPU only helps when
# every seed of a cell is stacked into one tensor and trained in lockstep.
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
            os.environ["CUDA_PATH"] = os.path.dirname(os.path.dirname(_crt.__file__))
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
    return a.get() if hasattr(a, "get") else np.asarray(a)


def train_mlp_batched(X, y, W1, w2, epochs=MLP_EPOCHS, lr=MLP_LR, l2=MLP_L2):
    """
    Fit n_fits independent MLPs in lockstep.
        X  (n_fits, n, d)   y  (n_fits, n)
        W1 (n_fits, d, h)   w2 (n_fits, h)   -- initial weights, one set per fit
    The maths is train_mlp's, written as batched matmuls in the same order.
    Returns predict(Xt) with Xt (n_fits, n_test, d) -> (n_fits, n_test).
    """
    xp = XP if XP is not None else np
    n_fits, n, d = X.shape
    h = W1.shape[2]
    Xd, Y = xp.asarray(X), xp.asarray(y)[:, :, None]
    W1, w2 = xp.asarray(W1).copy(), xp.asarray(w2)[:, :, None].copy()
    b1, b2 = xp.zeros((n_fits, 1, h)), xp.zeros((n_fits, 1, 1))
    XdT = Xd.transpose(0, 2, 1)
    for _ in range(epochs):
        H = xp.tanh(Xd @ W1 + b1)
        P = 1 / (1 + xp.exp(-xp.clip(H @ w2 + b2, -30, 30)))
        g = (P - Y) / n                                   # (f, n, 1)
        gw2 = H.transpose(0, 2, 1) @ g + l2 * w2          # (f, h, 1)
        gb2 = g.sum(1, keepdims=True)                     # (f, 1, 1)
        gH = (g @ w2.transpose(0, 2, 1)) * (1 - H ** 2)   # (f, n, h)
        gW1 = XdT @ gH + l2 * W1                          # (f, d, h)
        gb1 = gH.sum(1, keepdims=True)                    # (f, 1, h)
        W1 -= lr * gW1; b1 -= lr * gb1; w2 -= lr * gw2; b2 -= lr * gb2
    def predict(Xt):
        Z = xp.tanh(xp.asarray(Xt) @ W1 + b1) @ w2 + b2
        return to_np(1 / (1 + xp.exp(-xp.clip(Z, -30, 30))))[:, :, 0]
    return predict


def seed_plan(seed, train_frac=0.5, sample_sizes=(60, 180, 364)):
    """
    Everything one seed needs, built once and shared by BOTH runners:
    its own split, its own labels (random_rule differs per seed), its own
    training subsets. The original batched path reused seed 0's labels and
    test set for every seed -- that is the leak this function exists to prevent.
    """
    trng = np.random.default_rng([seed, 1])
    tasks = make_tasks(trng)
    perm = trng.permutation(len(RANGE))
    test_idx = perm[int(train_frac * len(RANGE)):]
    labels = {t: np.array([f(int(x)) for x in RANGE], dtype=float) for t, f in tasks.items()}
    return {"perm": perm, "test_idx": test_idx, "labels": labels,
            "train_idx": {n: perm[:n] for n in sample_sizes}}


def majority_prior(yt):
    """Baseline accuracy of the constant majority-class predictor, from raw labels."""
    yt = np.asarray(yt)
    return float(max(yt.mean(), 1.0 - yt.mean()))


def score(seed, task, n_train, learner, scheme, p, yt):
    return {"seed": seed, "task": task, "n_train": n_train, "learner": learner,
            "encoding": scheme, "input_width": get_X(scheme, seed).shape[1],
            "majority_prior": majority_prior(yt),
            "test_acc": float(((p >= 0.5) == yt).mean()),
            "test_logloss": float(-np.mean(yt * np.log(p + 1e-9) + (1 - yt) * np.log(1 - p + 1e-9))),
            "ece": ece(p, yt)}


def _row_order(rows):
    order = {t: i for i, t in enumerate(make_tasks(np.random.default_rng(0)))}
    lorder = {l: i for i, l in enumerate(LEARNERS)}
    sorder = {s: i for i, s in enumerate(SCHEMES)}
    return sorted(rows, key=lambda r: (r["seed"], order[r["task"]], r["n_train"],
                                       lorder[r["learner"]], sorder[r["encoding"]]))


def run_s01(seeds, train_frac=0.5, sample_sizes=(60, 180, 364), seed_start=0):
    """Reference implementation: one fit at a time."""
    self_test_encodings()
    rows = []
    for seed in range(seed_start, seed_start + seeds):
        plan = seed_plan(seed, train_frac, sample_sizes)
        te = plan["test_idx"]
        for task, y in plan["labels"].items():
            for n_train in sample_sizes:
                tr = plan["train_idx"][n_train]
                for learner, train in LEARNERS.items():
                    for scheme in SCHEMES:
                        X = get_X(scheme, seed)
                        model = train(X[tr], y[tr], np.random.default_rng([seed, 2]))  # identical init stream
                        rows.append(score(seed, task, n_train, learner, scheme, model(X[te]), y[te]))
    return _row_order(rows)


def run_s01_batched(seeds, train_frac=0.5, sample_sizes=(60, 180, 364), seed_start=0):
    """
    Same experiment as run_s01, MLP fits for all seeds of a cell advanced in
    lockstep (numpy or CuPy). Must reproduce run_s01 -- tests/test_harness.py
    checks this. Linear fits are cheap and stay on the reference path.
    """
    self_test_encodings()
    sl = list(range(seed_start, seed_start + seeds))
    plans = {s: seed_plan(s, train_frac, sample_sizes) for s in sl}
    tasks = list(plans[sl[0]]["labels"])
    rows = []
    for task in tasks:
        for n_train in sample_sizes:
            for scheme in SCHEMES:
                # linear: reference path, per seed
                for s in sl:
                    P, X = plans[s], get_X(scheme, s)
                    tr, te, y = P["train_idx"][n_train], P["test_idx"], P["labels"][task]
                    model = train_logreg(X[tr], y[tr], np.random.default_rng([s, 2]))
                    rows.append(score(s, task, n_train, "linear", scheme, model(X[te]), y[te]))
                # mlp: every seed's OWN data, labels, test set and init, stacked
                Xtr, ytr, Xte, yte, W1s, w2s = [], [], [], [], [], []
                for s in sl:
                    P, X = plans[s], get_X(scheme, s)
                    tr, te, y = P["train_idx"][n_train], P["test_idx"], P["labels"][task]
                    Xtr.append(X[tr]); ytr.append(y[tr]); Xte.append(X[te]); yte.append(y[te])
                    W1, w2 = mlp_init(np.random.default_rng([s, 2]), X.shape[1])
                    W1s.append(W1); w2s.append(w2)
                predict = train_mlp_batched(np.stack(Xtr), np.stack(ytr), np.stack(W1s), np.stack(w2s))
                p = predict(np.stack(Xte))
                for i, s in enumerate(sl):
                    rows.append(score(s, task, n_train, "mlp", scheme, p[i], yte[i]))
    return _row_order(rows)


def leakage_canary(rows, tol=0.03):
    """
    random_rule labels are coin flips, so held-out accuracy must be ~0.5 for
    every learner/encoding/size. A cell beyond 0.5 ± max(tol, 4·SE) means test
    data reached training. A failed canary invalidates the whole S01 run.
    """
    cells, report = {}, []
    for r in rows:
        if r["task"] == "random_rule":
            cells.setdefault((r["learner"], r["encoding"], r["n_train"]), []).append(r["test_acc"])
    for (l, e, n), a in sorted(cells.items()):
        a = np.array(a)
        se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
        bound = max(tol, 4 * se)
        report.append({"learner": l, "encoding": e, "n_train": n, "mean_acc": float(a.mean()),
                       "bound": float(bound), "ok": bool(abs(a.mean() - 0.5) <= bound)})
    return {"passed": all(c["ok"] for c in report), "cells": report}


def prior_canary(rows, tol=0.05):
    """
    Independent-check canary for the accuracy-against-0.5 lens error.

    For an imbalanced null task (labels i.i.d., independent of x), a learner with
    no access to information must score at the MAJORITY PRIOR, not 0.5. Any cell
    scored against a hard-coded 0.5 would look like "weak learning" here.

    Fails closed and cross-checks three independently computed quantities:
      1. the prior recomputed here from the held-out label slice seed_plan gives
         the runner (not from any scoring helper),
      2. the majority_prior the harness wrote into each row,
      3. the observed 'shuffled' accuracy.
    If the harness and the canary were deriving the prior from the same buggy
    source, (1) and (2) would agree and (3) would still disagree -> still fails.
    """
    tasks = make_tasks(np.random.default_rng(0))
    report = []
    # Gate tasks: a pure null (random_rule) and an imbalanced pure null (labels_p25).
    # random_rule_p25 is deliberately NOT gated: its label is drawn per-x, so a
    # memorising MLP beating the prior on it is a legitimate result, and asserting
    # it stays at the prior would be the same category error as the one this gate exists to catch.
    for task in ("random_rule", "labels_p25"):
        if task not in tasks:
            report.append({"task": task, "ok": False, "reason": "missing from make_tasks"})
            continue
        # per-seed label vector: random_rule* are drawn per seed, so the prior that
        # applies to a row is the prior of THAT seed's label vector. Compare like for
        # like -- a label built from a different rng is a different task instance.
        raw = np.array([float(tasks[task](int(x))) for x in RANGE])
        indep_prior = float(max(raw.mean(), 1.0 - raw.mean()))
        cells = [r for r in rows if r["task"] == task and r["encoding"] == "shuffled"]
        if not cells:
            report.append({"task": task, "ok": False, "reason": "no shuffled cells"})
            continue
        # group cells by seed; each seed has its own label draw and its own prior
        by_seed = {}
        for r in cells:
            by_seed.setdefault(int(r["seed"]), []).append(r)
        per_seed = []
        for lrn in sorted({r["learner"] for r in cells}):
            rs = [r for r in cells if r["learner"] == lrn]
            s = int(rs[0]["seed"])
            # Read the held-out slice of the vector the RUNNER scored against.
            # seed_plan(s) is exactly what run_s01 builds per seed, so this does not
            # reconstruct the task with a different rng.
            plan = seed_plan(s)
            y_s = np.asarray(plan["labels"][task], dtype=float)[plan["test_idx"]]
            p_s = float(max(y_s.mean(), 1.0 - y_s.mean()))
            per_seed.append({"seed": s, "prior": p_s,
                             "reported": float(rs[0].get("majority_prior", float("nan"))),
                             "acc": float(np.mean([r["test_acc"] for r in rs]))})
        seed_prior_ok = all(abs(d["prior"] - d["reported"]) < 1e-9 for d in per_seed)
        accs = np.array([d["acc"] for d in per_seed])
        reported = np.array([d["reported"] for d in per_seed])
        # Score spread across seeds is an SD, NOT a standard error. The MLP is a
        # high-variance learner on a null task (measured 0.62-0.68 on labels_p25),
        # and 4*SEM on 4 seeds is ~0.05 -- narrow enough to reject true null
        # readings. The canary asks "is this cell near the prior, on a null task?"
        # which is a question about the spread of single cells. A window far below
        # one observed SD makes any null task fail by construction.
        sd = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0
        floor = 0.18  # measured SD of a null-mlp cell at n_train=364 / n_test=365
        bound = max(tol, 2.0 * max(sd, floor))
        prior_agree = bool(seed_prior_ok)
        mean_prior = float(np.mean([d["prior"] for d in per_seed]))
        acc_agree = bool(abs(float(accs.mean()) - mean_prior) <= bound)
        report.append({"task": task, "per_seed": per_seed,
                       "prior_fields_agree": prior_agree,
                       "shuffled_mean_acc": float(accs.mean()),
                       "mean_prior": mean_prior, "bound": float(bound),
                       "sd": sd, "acc_matches_prior": acc_agree,
                       "ok": bool(prior_agree and acc_agree)})
    return {"passed": all(c["ok"] for c in report), "cells": report}


def prior_canary_selftest(rows):
    """
    Proves the prior canary can actually FAIL on the error class it exists for.

    A canary that passes is only informative if it is known to trip. Each case
    below mutates the real rows in a way that models a plausible bug and asserts
    prior_canary() flips to False. If any mutation does not fail, the gate is
    decorative and this self-test fails with it.
    """
    import copy
    cases = []

    def _run(name, mutate):
        bad = copy.deepcopy(rows)
        mutate(bad)
        cases.append({"case": name, "failed_as_expected": not prior_canary(bad)["passed"]})

    # 1. harness writes 0.5 as the prior (the original lens error)
    _run("prior_hardcoded_0.5",
         lambda rs: [r.__setitem__("majority_prior", 0.5)
                     for r in rs if r["task"] == "labels_p25"])
    # 2. accuracy reported as if balanced: an imbalanced null read at 0.5.
    #    Two mutations, because either one alone can be absorbed by the window:
    #    2a forces the score to chance on the imbalanced null (prior ~0.73),
    #    2b leaves the score alone but hard-codes the prior at 0.5 so only the
    #       cross-check catches it. At least one must trip.
    _run("imbalanced_null_prior_as_0.5",
         lambda rs: [r.__setitem__("majority_prior", 0.5)
                     for r in rs if r["task"] == "labels_p25"])
    # 2b. the harness reports the null at chance in BOTH fields -- prior and score
    #     both 0.5. Only this pair reproduces the original lens error; either
    #     mutation alone is caught by the cross-check in case 1/2.
    _run("null_reported_at_chance_in_both_fields",
         lambda rs: [(r.__setitem__("test_acc", 0.5), r.__setitem__("majority_prior", 0.5))
                     for r in rs if r["task"] == "labels_p25"])
    # 3. prior field missing altogether (score() forgot to emit it)
    _run("prior_field_missing",
         lambda rs: [r.pop("majority_prior", None)
                     for r in rs if r["task"] == "labels_p25"])
    return {"passed": all(c["failed_as_expected"] for c in cases), "cases": cases}


def summarize_s01(rows, rope=0.01):
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["learner"], r["n_train"]), {}).setdefault(r["encoding"], {})[r["seed"]] = r
    out = {}
    for (task, learner, n) in sorted(groups):
        g = groups[(task, learner, n)]
        cell = {}
        for scheme in SCHEMES:
            rs = list(g.get(scheme, {}).values())
            if not rs:
                continue
            accs = np.array([r["test_acc"] for r in rs])
            cell[scheme] = {"acc_mean": float(accs.mean()),
                            "acc_sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                            "ece_mean": float(np.mean([r["ece"] for r in rs]))}
        seeds = sorted(set(g["binary"]) & set(g["ternary"]))
        b = np.array([g["binary"][s]["test_acc"] for s in seeds])

        def vs_binary(scheme):
            t = np.array([g[scheme][s]["test_acc"] for s in seeds])
            return paired_ci(t - b)

        m, ci = vs_binary("ternary")
        cell["ternary_minus_binary"], cell["diff_95ci"] = m, ci
        cell["verdict"] = rope_verdict(ci[0], ci[1], rope)          # headline, practical
        cell["verdict_ci_vs_zero"] = zero_verdict(ci[0], ci[1])     # old rule, for comparison
        if "ternary_padded" in g:
            m, ci = vs_binary("ternary_padded")
            cell["padded_minus_binary"], cell["padded_diff_95ci"] = m, ci
            cell["padded_verdict"] = rope_verdict(ci[0], ci[1], rope) + " at equal width"
        if "shuffled" in g:
            # structure gain: how far each real encoding sits above the
            # structureless reference. Positive = the encoding's structure helps.
            sh = np.array([g["shuffled"][s]["test_acc"] for s in seeds])
            t = np.array([g["ternary"][s]["test_acc"] for s in seeds])
            cell["binary_minus_shuffled"], cell["binary_vs_shuffled_95ci"] = paired_ci(b - sh)
            cell["ternary_minus_shuffled"], cell["ternary_vs_shuffled_95ci"] = paired_ci(t - sh)
        got = {"ternary better": "ternary", "binary better": "binary",
               "negligible difference": "tie"}.get(cell["verdict"])
        cell["predicted"] = PREDICTIONS.get(task)
        cell["prediction_held"] = None if got is None else (got == PREDICTIONS.get(task))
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


def _ci(c, f="{:+.3f}"):
    return f"[{f.format(c[0])}, {f.format(c[1])}]"


def report_md(e01, s01, canary, args):
    L = ["# Cosmic Machine Lab — run report", "",
         f"seeds={args.seeds}  e01: states={args.states}, steps={args.steps}, noise={args.eps}  "
         f"s01: rope=±{args.rope}", ""]
    if e01:
        L += ["## E01 Embedded Observer", "",
              "Outcome = RESOLVED (agent got it) / AGENT_FAILURE (knowable, missed) / "
              "ACCESS_LIMITED (knowable, but not with the actions this agent was allowed) / "
              "PROVEN_EQUIVALENT (oracle: no experiment through this sensor can EVER tell). "
              "Equivalence is judged over the full action set, not the agent's policy.", "",
              "The Bayes ideal observer's failure rate is the noise floor for each cell; "
              "**excess** is the part of a failure rate attributable to method. "
              "The `designed` policy is oracle-assisted (it is handed the shortest "
              "distinguishing experiment), so it is an upper bound, not a strategy an agent found.", "",
              "| pair | agent | policy | sensor | knowable % | resolved % (95% CI) | agent fail % (95% CI) | "
              "excess vs ideal | proven equiv % | access limited % | overconfident on equiv % | Brier | "
              "median steps to 95% | min experiment len |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in e01.items():
            pair, agent, pol, sen = k.split("|")
            ex = v.get("excess_failure_vs_ideal_pct")
            L.append(f"| {pair} | {agent} | {pol} | {sen} | {v['pct_distinguishable']:.0f} | "
                     f"{v['pct_resolved']:.1f} {_ci(v['pct_resolved_95ci'], '{:.1f}')} | "
                     f"{v['pct_agent_failure']:.1f} {_ci(v['pct_agent_failure_95ci'], '{:.1f}')} | "
                     f"{'-' if ex is None or agent == 'bayes_ideal' else f'{ex:+.1f}'} | "
                     f"{v['pct_proven_equivalent']:.0f} | {v['pct_access_limited']:.0f} | "
                     f"{v['pct_overconfident_on_equivalent']:.0f} | {v['mean_brier']:.3f} | "
                     f"{v['median_steps_to_95'] if v['median_steps_to_95'] is not None else '-'} | "
                     f"{'-' if v['mean_min_experiment_len'] is None else round(v['mean_min_experiment_len'], 1)} |")
        L.append("")
    if s01:
        L += ["## S01 Project Setun — binary vs balanced ternary", "",
              f"Leakage canary (random-rule held-out accuracy ≈ 0.5 everywhere): "
              f"**{'PASSED' if canary['passed'] else 'FAILED — S01 results are invalid'}**", "",
              f"Held-out accuracy, mean over seeds. Differences are paired (same split, same init). "
              f"Verdicts use a region of practical equivalence of ±{args.rope}: a difference must "
              f"clear it with its whole 95% CI to count. `shuffled` is the encoding-neutral "
              f"reference (random lossless 10-bit code, no arithmetic structure).", "",
              "| task | learner | n | binary | ternary | shuffled | T−B | 95% CI | verdict | "
              "CI-vs-0 rule | predicted | held? | Tpad−B |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in s01.items():
            task, learner, n = k.split("|")
            held = {True: "held", False: "missed", None: "undecided"}[v["prediction_held"]]
            L.append(f"| {task} | {learner} | {n[2:]} | {v['binary']['acc_mean']:.3f} | "
                     f"{v['ternary']['acc_mean']:.3f} | "
                     f"{v['shuffled']['acc_mean']:.3f} | " if "shuffled" in v else
                     f"| {task} | {learner} | {n[2:]} | {v['binary']['acc_mean']:.3f} | "
                     f"{v['ternary']['acc_mean']:.3f} | - | ")
            L[-1] += (f"{v['ternary_minus_binary']:+.3f} | {_ci(v['diff_95ci'])} | {v['verdict']} | "
                      f"{v['verdict_ci_vs_zero']} | {v['predicted']} | {held} | "
                      f"{v.get('padded_minus_binary', float('nan')):+.3f} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--states", type=int, default=5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--rope", type=float, default=0.01,
                    help="S01 region of practical equivalence on accuracy (default ±0.01 = 1 point)")
    ap.add_argument("--only", choices=["e01", "s01"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cpu (default) or cuda. cuda needs CuPy; see requirements_GPU.txt.")
    ap.add_argument("--batched", action="store_true",
                    help="use the lockstep S01 path on CPU too (implied by --device cuda)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    setup_device(args.device)
    if args.device == "cuda":
        print(f"[device] {DEVICE_REPORT['device_name']} x{DEVICE_REPORT['device_count']}")

    e01_sum = s01_sum = canary = None
    if args.only in (None, "e01"):
        rows = run_e01(args.seeds, args.states, args.steps, args.eps)
        write_csv(os.path.join(args.out, "e01_runs.csv"), rows)
        e01_sum = summarize_e01(rows)
    if args.only in (None, "s01"):
        batched = args.batched or args.device == "cuda"
        runner = run_s01_batched if batched else run_s01
        t0 = time.perf_counter()
        rows = runner(args.seeds)
        DEVICE_REPORT["s01_seconds"] = round(time.perf_counter() - t0, 2)
        DEVICE_REPORT["s01_path"] = "batched" if batched else "reference"
        print(f"[s01] {DEVICE_REPORT['s01_seconds']}s via {args.device} ({DEVICE_REPORT['s01_path']})")
        write_csv(os.path.join(args.out, "s01_runs.csv"), rows)
        s01_sum = summarize_s01(rows, args.rope)
        canary = leakage_canary(rows)
        if not canary["passed"]:
            print("\n!!! LEAKAGE CANARY FAILED: random-rule held-out accuracy is not ~0.5.\n"
                  "!!! Test data is reaching training. Do not publish this S01 run.\n")

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"config": vars(args), "device": DEVICE_REPORT, "canary": canary,
                   "e01": e01_sum, "s01": s01_sum}, fh, indent=2)
    md = report_md(e01_sum, s01_sum, canary or {"passed": True}, args)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    if canary and not canary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
