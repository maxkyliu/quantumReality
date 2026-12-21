"""Throwaway spike: does observer consensus track redundancy?

Exact (no sampling) statevector calculation for 1 system qubit + N env qubits.
Three observers with disjoint fragments measure each qubit locally in a chosen
basis (optional readout flip). Posteriors are exact Bayes from the joint Born
distribution. Not production code: it exists to inform IMPLEMENTATION_PLAN.md.
"""
from __future__ import annotations

import itertools
import numpy as np

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
TRUST = 0.9  # posterior on the true value needed to count as "knows"


def apply_1q(psi, gate, q, n):
    t = np.moveaxis(psi.reshape([2] * n), q, 0)
    t = np.tensordot(gate, t, axes=1)
    return np.moveaxis(t, 0, q).reshape(-1)


def apply_cry(psi, ctrl, tgt, theta, n):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    ry = np.array([[c, -s], [s, c]])
    t = psi.reshape([2] * n).copy()
    idx = [slice(None)] * n
    idx[ctrl] = 1
    sub = np.moveaxis(t[tuple(idx)], tgt if tgt < ctrl else tgt - 1, 0)
    sub = np.tensordot(ry, sub, axes=1)
    t[tuple(idx)] = np.moveaxis(sub, 0, tgt if tgt < ctrl else tgt - 1)
    return t.reshape(-1)


def initial_state(n):
    psi = np.zeros(2**n)
    psi[0] = 1.0
    return apply_1q(psi, H, 0, n)  # system qubit 0 in |+>


def joint_distribution(psi, n, basis, eps):
    """P(x, bits of env qubits) with env measured in `basis`, readout flip eps."""
    if basis == "X":
        for q in range(1, n):
            psi = apply_1q(psi, H, q, n)
    p = (np.abs(psi) ** 2).reshape([2] * n)
    flip = np.array([[1 - eps, eps], [eps, 1 - eps]])
    for q in range(1, n):
        p = np.moveaxis(np.tensordot(flip, np.moveaxis(p, q, 0), axes=1), 0, q)
    return p  # axis 0 = system pointer outcome x


def consensus_metrics(p, fragments):
    """Exact expectations over the joint distribution."""
    n = p.ndim
    tv_sum, know_sum, informed, all_know = 0.0, 0.0, 0.0, 0.0
    pairs = list(itertools.combinations(range(len(fragments)), 2))
    for outcome in itertools.product([0, 1], repeat=n):
        w = p[outcome]
        if w < 1e-15:
            continue
        x = outcome[0]
        posts = []
        for frag in fragments:
            # P(x' , d_F) marginal, evaluated at this record d_F
            keep = [0] + list(frag)
            other = tuple(a for a in range(n) if a not in keep)
            marg = p.sum(axis=other) if other else p
            rec = tuple(outcome[q] for q in frag)
            joint = np.array([marg[(xx,) + rec] for xx in (0, 1)])
            posts.append(joint / joint.sum())
        tv = np.mean([0.5 * np.abs(posts[a] - posts[b]).sum() for a, b in pairs])
        knows = [post[x] >= TRUST for post in posts]
        tv_sum += w * tv
        know_sum += w * np.mean([post[x] for post in posts])
        all_know += w * all(knows)
        informed += w * np.mean(knows)
    return {
        "agreement": 1 - tv_sum,  # 1 - mean pairwise TV (decided headline)
        "mean_P_true": know_sum,  # knowledge: avg posterior on true value
        "frac_knowing": informed,  # avg fraction of observers that know
        "P_all_know": all_know,  # informed consensus probability
    }


def h2(p):
    return -sum(v * np.log2(v) for v in (p, 1 - p) if v > 1e-15)


def i_acc_pure(overlap):
    """Accessible info, two equiprobable pure states (optimal projective meas.)."""
    return 1 - h2((1 + np.sqrt(1 - overlap**2)) / 2)


def show(title, rows, header):
    print(f"\n## {title}")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")


KEYS = ["agreement", "mean_P_true", "frac_knowing", "P_all_know"]


def stages_experiment():
    """Observer Consensus Formation: records spread A -> B -> C."""
    n, frags = 7, [(1, 2), (3, 4), (5, 6)]
    stages = {
        "Initial": [],
        "After interaction": [(0, 1), (0, 2)],
        "Information spreads": [(0, 1), (0, 2), (1, 3), (1, 4)],
        "Information distributed": [(0, 1), (0, 2), (1, 3), (1, 4), (3, 5), (3, 6)],
    }
    rows = []
    for name, cnots in stages.items():
        psi = initial_state(n)
        for c, t in cnots:  # env->env copying models information spreading
            psi = apply_cry(psi, c, t, np.pi, n)
        m = consensus_metrics(joint_distribution(psi, n, "Z", 0.0), frags)
        rows.append([name] + [m[k] for k in KEYS])
    show("Observer Consensus Formation (ideal CNOT copying, Z readout)", rows, ["Stage"] + KEYS)


def coupling_sweep(basis="Z", eps=0.0):
    n, frags = 7, [(1, 2), (3, 4), (5, 6)]
    rows = []
    for theta in [0, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]:
        psi = initial_state(n)
        for q in range(1, n):
            psi = apply_cry(psi, 0, q, theta, n)
        c = np.cos(theta / 2)
        iacc = [i_acc_pure(c**m) for m in range(1, 7)]
        m_d = next((m + 1 for m, v in enumerate(iacc) if v >= 0.9), None)
        r01 = f"{6 / m_d:.1f}" if m_d else "<1"
        m = consensus_metrics(joint_distribution(psi, n, basis, eps), frags)
        rows.append([f"{theta / np.pi:.3f}π", abs(c**6) / 2, r01] + [m[k] for k in KEYS])
    show(f"Coupling sweep, N=6, basis={basis}, readout eps={eps}", rows,
         ["θ", "|ρ01|", "R_0.1"] + KEYS)


def parity_control():
    """Full decoherence, no redundancy: S encoded in the parity of all 6 env qubits."""
    n, frags = 7, [(1, 2), (3, 4), (5, 6)]
    psi = initial_state(n)
    for q in range(1, 6):
        psi = apply_1q(psi, H, q, n)
    for q in range(1, 6):
        psi = apply_cry(psi, q, 6, np.pi, n)
    psi = apply_cry(psi, 0, 6, np.pi, n)
    rho_s = psi.reshape(2, -1) @ psi.reshape(2, -1).conj().T
    m = consensus_metrics(joint_distribution(psi, n, "Z", 0.0), frags)
    show("Negative control: parity encoding (decoherence without redundancy)",
         [[abs(rho_s[0, 1])] + [m[k] for k in KEYS]], ["|ρ01|"] + KEYS)


def fragment_size_sweep():
    """Fixed weak coupling; enlarge each observer's fragment (N = 3k)."""
    theta = np.pi / 4
    rows = []
    for k in [1, 2, 3]:
        n = 1 + 3 * k
        frags = [tuple(range(1 + i * k, 1 + (i + 1) * k)) for i in range(3)]
        psi = initial_state(n)
        for q in range(1, n):
            psi = apply_cry(psi, 0, q, theta, n)
        m = consensus_metrics(joint_distribution(psi, n, "Z", 0.0), frags)
        rows.append([k, i_acc_pure(np.cos(theta / 2) ** k)] + [m[kk] for kk in KEYS])
    show("Fragment-size sweep, θ=π/4 (weak records)", rows, ["qubits/observer", "I_acc(F)"] + KEYS)


if __name__ == "__main__":
    stages_experiment()
    coupling_sweep()
    coupling_sweep(basis="X")
    coupling_sweep(eps=0.2)
    parity_control()
    fragment_size_sweep()
