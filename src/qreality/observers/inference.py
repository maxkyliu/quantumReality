"""Likelihoods from the physical model (D5) and Bayesian posteriors.

The likelihood P(d | x) is the probability of record ``d`` given pointer value ``x``,
read off the joint Born-rule table: P(x, d) / P(x). It equals Tr[M_d ρ_F|x] for the
observer's (noisy) measurement M, so it comes from the conditional fragment states, not
from a hard-coded model. When P(x) = 0 the conditional state is undefined; the
likelihood is then uniform over records, which carries no evidence either way.
"""

from __future__ import annotations

import numpy as np

from qreality.observers.joint import FloatArray, JointTable

ZERO_TOL = 1e-15


def observer_marginal(table: JointTable, index: int) -> FloatArray:
    """P(x, d) for observer ``index``: rows are pointer values, columns records."""
    others = tuple(a for a in range(1, table.probs.ndim) if a != index + 1)
    return table.probs.sum(axis=others) if others else table.probs


def likelihoods(table: JointTable) -> list[FloatArray]:
    """P(d | x) per observer, shape (pointer values, records)."""
    found = []
    for index in range(len(table.observers)):
        joint = observer_marginal(table, index)
        p_x = joint.sum(axis=1, keepdims=True)
        uniform = np.full_like(joint, 1.0 / joint.shape[1])
        safe = np.where(p_x > ZERO_TOL, p_x, 1.0)
        found.append(np.where(p_x > ZERO_TOL, joint / safe, uniform))
    return found


def posterior_table(prior: FloatArray, likelihood: FloatArray) -> FloatArray:
    """Posterior P(x | d), shape (records, pointer values). Rows for records the prior
    rules out entirely fall back to the prior (they never occur in expectations)."""
    weighted = prior[:, None] * likelihood  # (x, d)
    norm = weighted.sum(axis=0, keepdims=True)
    post = np.where(
        norm > ZERO_TOL, weighted / np.where(norm > ZERO_TOL, norm, 1.0), prior[:, None]
    )
    return np.ascontiguousarray(post.T)


def expected_posterior_on_truth(joint: FloatArray, post: FloatArray) -> float:
    """E[P(x | d)] under the joint (x, d) distribution; ``post`` is (records, values)."""
    return float((joint * post.T).sum())


def prior_posteriors(prior: FloatArray, n_records: int) -> FloatArray:
    """The posterior table of an observer that has not received its record yet."""
    return np.tile(prior, (n_records, 1))
