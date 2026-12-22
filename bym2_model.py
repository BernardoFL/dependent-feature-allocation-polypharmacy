"""
BYM2 building blocks for the dependent feature allocation model:
scaled BYM2 priors for the row (patient) and column (condition) effects
plus a double-centered low-rank interaction.

Graph precomputation (scaling, disconnected-component handling, PC-prior
tabulation) lives in precompute.py. The observational drug-level likelihood
(main text, Equations (1)-(2)) lives in drug_likelihood.py.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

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


def bym2_effect(name, graph: GraphData, sd_U=1.0, sd_alpha=0.01):
    """
    One scaled BYM2 effect vector (used for both phi over patients/G_I and
    delta over conditions/G_F). Returns the assembled effect, exposed as a
    numpyro.deterministic under `name`.
    """
    n = graph.n
    theta_U = sd_exponential_rate(sd_alpha, sd_U)

    sd = numpyro.sample(f"sd_{name}", dist.Exponential(theta_U))
    lam = numpyro.sample(f"lambda_{name}", dist.Uniform(0.0, 1.0))
    numpyro.factor(f"lambda_{name}_pc", jnp.interp(lam, graph.lambda_grid, graph.log_pi_grid))

    v = numpyro.sample(f"v_{name}", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
    u = numpyro.sample(f"u_{name}", dist.ImproperUniform(dist.constraints.real, (), (n,)))
    numpyro.factor(f"u_{name}_icar", icar_log_prob(u, graph.edge_index, graph.edge_weight))

    # Isolated vertices carry no structured information; absorb into iid v.
    u = jnp.where(graph.singleton_mask, 0.0, u)

    # Componentwise soft sum-to-zero constraint on u (Freni-Sterrantino et al., 2018).
    comp_sum = jax.ops.segment_sum(u, graph.comp_id, num_segments=graph.n_components)
    comp_tol = 0.001 * jnp.asarray(np.maximum(graph.comp_size, 1), dtype=jnp.float32)
    comp_logprob = dist.Normal(0.0, comp_tol).log_prob(comp_sum)
    comp_logprob = jnp.where(jnp.asarray(graph.nonsingleton_comp), comp_logprob, 0.0)
    numpyro.factor(f"u_{name}_soft_sum_to_zero_per_component", jnp.sum(comp_logprob))

    eff = sd * (jnp.sqrt(1.0 - lam) * v + jnp.sqrt(lam) * u)

    # Soft sum-to-zero on the assembled effect so the intercept mu is identified.
    numpyro.factor(
        f"{name}_soft_sum_to_zero",
        dist.Normal(0.0, 0.001 * n).log_prob(jnp.sum(eff)),
    )

    return numpyro.deterministic(name, eff)


def bym2_interaction(I, C, K=5, sd_U=1.0, sd_alpha=0.01):
    """
    Double-centered rank-K patient-condition interaction (sigma_eta / sqrt(K)) * eta_i' zeta_c.

    Each column of eta and theta (zeta in the paper) is centered to zero mean so
    the interaction cannot alias into the additive effects phi and delta.
    Individual factors are identified only up to a joint K x K orthogonal rotation;
    all downstream summaries use rotation-invariant quantities (norms, cosines,
    and reconstructed inner products eta @ theta.T).
    """
    theta_U = sd_exponential_rate(sd_alpha, sd_U)
    sd_inter = numpyro.sample("sd_inter", dist.Exponential(theta_U))

    eta_raw = numpyro.sample("eta_raw", dist.Normal(0.0, 1.0).expand([I, K]).to_event(2))
    theta_raw = numpyro.sample("theta_raw", dist.Normal(0.0, 1.0).expand([C, K]).to_event(2))

    eta = numpyro.deterministic("eta", eta_raw - jnp.mean(eta_raw, axis=0, keepdims=True))
    theta = numpyro.deterministic("theta", theta_raw - jnp.mean(theta_raw, axis=0, keepdims=True))

    return sd_inter, eta, theta
