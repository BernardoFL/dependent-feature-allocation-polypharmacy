"""
Scaled BYM2 priors for the row (patient) and column (condition) effects,
replacing the unscaled tau_s/tau_u ICAR and the ad hoc rho/xi delta
correlation prior in run_model.py::bym_model. See bym2_spec.md.

Graph precomputation (scaling, disconnected-component handling, PC-prior
tabulation) lives in precompute.py; this module only builds the NumPyro
model from precomputed graph data.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro import handlers

from precompute import sd_exponential_rate


@dataclass
class GraphData:
    """BYM2-ready graph, as produced by precompute.precompute_bym2_graph."""
    n: int
    edge_index: jnp.ndarray       # (2, E)
    edge_weight: jnp.ndarray      # (E,)
    comp_id: np.ndarray           # (n,) int, static (not traced)
    n_components: int
    comp_size: np.ndarray         # (n_components,) int, static
    nonsingleton_comp: np.ndarray  # (n_components,) bool, static
    singleton_mask: jnp.ndarray   # (n,) bool
    lambda_grid: jnp.ndarray      # (grid_size,)
    log_pi_grid: jnp.ndarray      # (grid_size,)

    @classmethod
    def from_precomputed(cls, d):
        comp_id = np.asarray(d["comp_id"]).astype(np.int64)
        n_components = int(comp_id.max()) + 1 if comp_id.size else 0
        comp_size = np.bincount(comp_id, minlength=n_components)
        return cls(
            n=int(d["n"]),
            edge_index=jnp.asarray(d["edge_index"]),
            edge_weight=jnp.asarray(d["edge_weight"]),
            comp_id=comp_id,
            n_components=n_components,
            comp_size=comp_size,
            nonsingleton_comp=comp_size >= 2,
            singleton_mask=jnp.asarray(d["singleton_mask"]),
            lambda_grid=jnp.asarray(d["lambda_grid"]),
            log_pi_grid=jnp.asarray(d["log_pi_grid"]),
        )


def icar_log_prob(u, edge_index, edge_weight):
    """Scaled ICAR at unit precision: -0.5 * sum_{i~j} w_ij (u_i - u_j)^2."""
    diff = u[edge_index[0]] - u[edge_index[1]]
    return -0.5 * jnp.sum(edge_weight * diff ** 2)


def bym2_effect(name, graph: GraphData, sd_U=1.0, sd_alpha=0.01, hyper_scale=1.0, field_scale=1.0):
    """
    One BYM2-mixed effect vector (used for both phi over patients/G_I and
    delta over conditions/G_F). Returns the assembled effect, exposed as a
    numpyro.deterministic under `name`.

    hyper_scale / field_scale multiply the log prior of (sd, lambda) and of
    the field (v, u) respectively. They implement the fractional prior
    p^{1/M} of consensus Monte Carlo for whichever parts are global across
    shards; the soft sum-to-zero constraints are identification devices,
    not prior information, and are never scaled.
    """
    n = graph.n
    theta_U = sd_exponential_rate(sd_alpha, sd_U)

    with handlers.scale(scale=hyper_scale):
        sd = numpyro.sample(f"sd_{name}", dist.Exponential(theta_U))
        lam = numpyro.sample(f"lambda_{name}", dist.Uniform(0.0, 1.0))
        numpyro.factor(f"lambda_{name}_pc", jnp.interp(lam, graph.lambda_grid, graph.log_pi_grid))

    with handlers.scale(scale=field_scale):
        v = numpyro.sample(f"v_{name}", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = numpyro.sample(f"u_{name}", dist.ImproperUniform(dist.constraints.real, (), (n,)))
        numpyro.factor(f"u_{name}_icar", icar_log_prob(u, graph.edge_index, graph.edge_weight))

    # Singletons carry no structured information (5.2 / precompute 4.2 item 4):
    # zero them out and let the iid v component account for them.
    u = jnp.where(graph.singleton_mask, 0.0, u)

    # Sum-to-zero within each connected component separately (4.2 item 3),
    # skipping singleton "components" (already exactly 0, nothing to constrain).
    comp_sum = jax.ops.segment_sum(u, graph.comp_id, num_segments=graph.n_components)
    comp_tol = 0.001 * jnp.asarray(np.maximum(graph.comp_size, 1), dtype=jnp.float32)
    comp_logprob = dist.Normal(0.0, comp_tol).log_prob(comp_sum)
    comp_logprob = jnp.where(jnp.asarray(graph.nonsingleton_comp), comp_logprob, 0.0)
    numpyro.factor(f"u_{name}_soft_sum_to_zero_per_component", jnp.sum(comp_logprob))

    eff = sd * (jnp.sqrt(1.0 - lam) * v + jnp.sqrt(lam) * u)

    # Sum-to-zero on the *assembled* effect (not just u) so mu is identified.
    # This slightly perturbs eff's marginal variance relative to the exact
    # 1/tau (spec 5.2) - negligible for n in the hundreds+, standard practice.
    numpyro.factor(f"{name}_soft_sum_to_zero",
                    dist.Normal(0.0, 0.001 * n).log_prob(jnp.sum(eff)))

    return numpyro.deterministic(name, eff)


def bym2_interaction(I, C, K=5, sd_U=1.0, sd_alpha=0.01, sd_scale=1.0):
    """
    Low-rank patient-condition interaction eta_i' theta_c (K latent factors,
    K=5 by default), added on top of the additive mu + phi[i] + delta[c]
    BYM2 fields. Unlike phi/delta, eta/theta carry no graph structure - this
    is a plain bilinear (PPCA/AMMI-style) term.

    Identifiability - two distinct issues, only the first of which is fixed
    here:

    1. Aliasing with the additive fields: a nonzero mean of theta (over c)
       would shift every phi[i] by eta[i]' theta_bar, and symmetrically for
       eta's mean and delta. Fixed exactly by demeaning eta and theta per
       factor (sum_i eta[i,k] = 0, sum_c theta[c,k] = 0 for every k), the
       same double-centering used in AMMI models. Done here by hard
       subtraction of the sample mean rather than the soft numpyro.factor
       constraints bym2_effect uses for u_phi/u_delta - there's no
       per-connected-component structure to complicate it here, so an exact
       deterministic transform of the raw iid-Normal draw is simpler and
       needs no extra tolerance hyperparameter.
    2. Rotational invariance: eta @ theta.T is unchanged under any joint
       K x K orthogonal rotation of (eta, theta) (R eta)(R theta)' = eta
       theta' for orthogonal R. This is NOT resolved - individual columns of
       eta/theta are only identified up to a shared rotation, so they are
       not directly interpretable or comparable across posterior draws/
       chains without a post-hoc alignment (e.g. Procrustes). The
       reconstructed interaction matrix eta @ theta.T, and therefore Lambda,
       is fully identified regardless.

    A single scale sd_inter multiplies the whole term (dividing eta @
    theta.T by sqrt(K) so its marginal variance is ~1 before scaling,
    independent of K - the same "make hyperparameters mean the same thing
    across configurations" reasoning as the graph scaling in bym2_spec.md
    section 2a). Giving eta and theta their own separate scales would leave
    only the product sd_eta * sd_theta identified, not each individually.

    Returns (sd_inter, eta, theta), each exposed as a numpyro.deterministic/
    sample site under those names. Deliberately does NOT assemble or expose
    the full (I, C) interaction matrix as a site - see the memory-cost note
    on Lambda in bym2_static_model.
    """
    theta_U = sd_exponential_rate(sd_alpha, sd_U)
    with handlers.scale(scale=sd_scale):
        sd_inter = numpyro.sample("sd_inter", dist.Exponential(theta_U))

    eta_raw = numpyro.sample("eta_raw", dist.Normal(0.0, 1.0).expand([I, K]).to_event(2))
    theta_raw = numpyro.sample("theta_raw", dist.Normal(0.0, 1.0).expand([C, K]).to_event(2))

    eta = numpyro.deterministic("eta", eta_raw - jnp.mean(eta_raw, axis=0, keepdims=True))
    theta = numpyro.deterministic("theta", theta_raw - jnp.mean(theta_raw, axis=0, keepdims=True))

    return sd_inter, eta, theta


def bym2_static_model(graph_I: GraphData, graph_F: GraphData, y, sd_U=1.0, sd_alpha=0.01, K=5,
                      global_prior_scale=1.0):
    """
    Lambda[i, c] = mu + phi[i] + delta[c] + eta[i]' theta[c]
    A[i, c] ~ Bernoulli(sigmoid(Lambda[i, c]))

    phi, delta are BYM2 mixtures over the patient graph G_I and condition
    graph G_F respectively (spec section 3 / 5.6). eta, theta are a K-factor
    low-rank patient-condition interaction (see bym2_interaction). The
    likelihood line is copied verbatim from run_model.py::bym_model -
    unchanged per spec section 8.

    global_prior_scale = 1/M fits one of M consensus Monte Carlo shards: the
    prior of the global parameters theta_0 = (mu, sd_phi, lambda_phi, delta
    and its hyperparameters, sd_inter) is raised to the power 1/M, while the
    shard-specific phi field and the interaction loadings keep their full
    prior (Supplement, Section S.6). The default 1.0 is the unsharded model.
    """
    g = global_prior_scale
    with handlers.scale(scale=g):
        mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    phi = bym2_effect("phi", graph_I, sd_U=sd_U, sd_alpha=sd_alpha, hyper_scale=g)
    delta = bym2_effect("delta", graph_F, sd_U=sd_U, sd_alpha=sd_alpha, hyper_scale=g, field_scale=g)

    # Deliberately NOT a numpyro.deterministic: at full data scale (I~6491,
    # C~43) tracking a per-draw (I, C) site here - on top of the extra
    # v_phi/u_phi/phi arrays BYM2 already carries relative to the old model -
    # multiplies MCMC memory several-fold and was observed to OOM-kill a real
    # run silently. Lambda is trivially reconstructed post hoc from the (much
    # smaller) mu/phi/delta[/sd_inter/eta/theta] draws:
    # mu + phi[:, None] + delta[None, :] [+ (sd_inter / sqrt(K)) * (eta @ theta.T)].
    Lambda = mu + phi[:, None] + delta[None, :]
    if K > 0:
        sd_inter, eta, theta = bym2_interaction(graph_I.n, graph_F.n, K=K, sd_U=sd_U, sd_alpha=sd_alpha,
                                                sd_scale=g)
        Lambda = Lambda + (sd_inter / jnp.sqrt(K)) * (eta @ theta.T)
    numpyro.sample("obs", dist.Bernoulli(logits=Lambda), obs=y)
