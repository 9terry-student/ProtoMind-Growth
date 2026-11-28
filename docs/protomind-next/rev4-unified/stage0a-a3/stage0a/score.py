"""Observable factual effect scores. INFORMATION BOUNDARY: this module receives only
model predictions, the factual action/outcome of the last query row, the h-measurable baseline,
and the known action-law quadrature weights. It never receives evaluator targets.

Continuous-action estimand (Addendum A2 §B): for A,B iid nu(.|h) independent of Y given (h,A),
  g(h,a) = mu_hat(h,a) - E_{B~nu} mu_hat(h,B) = E_{B~nu}[ d_hat(h,a,B) ],   d_hat = mu_hat(a)-mu_hat(b)
  S      = 2 g(h,A)^2 - 4 g(h,A) (Y - b0(h))
  S_gh   = d_hat(h,A,B)^2 - 4 d_hat(h,A,B) (Y - b0(h))       (Neon ghost form, B = realised alt)
  E[S | h] = E_{nu x nu}[(d_hat - Delta)^2 | h] - E_{nu x nu}[Delta^2 | h]   for both forms.
S_rb / score_rb are archived field names for S. The exact conditional expectation of S_gh
is g(h,A)^2 + E_nu[g(h,B)^2] - 4 g(h,A)(Y-b0(h)). Neither spelling changes the score.
"""
import numpy as np


def g_from_nodes(dhat_nodes, node_w):
    """dhat_nodes [..., P, K] predicted effects d_hat(h, A_fact, b_k); node_w [P, K] -> g [..., P]."""
    assert dhat_nodes.shape[-2:] == node_w.shape, (dhat_nodes.shape, node_w.shape)
    assert np.allclose(node_w.sum(-1), 1.0, atol=1e-14)
    return np.einsum("...pk,pk->...p", dhat_nodes, node_w)


def score_rb(dhat_nodes, node_w, y_fact, b0):
    g = g_from_nodes(dhat_nodes, node_w)
    r = y_fact - b0
    return 2.0 * g * g - 4.0 * g * r


def score_ghost(dhat_real, y_fact, b0):
    r = y_fact - b0
    return dhat_real * dhat_real - 4.0 * dhat_real * r
