# Spec: convert a BYM/ICAR feature-allocation model to scaled BYM2 in NumPyro

You are modifying an existing NumPyro model. Read this whole spec before writing code.
Do not change the likelihood, the data loading, or the latent binary matrix sampling.
Only change the priors on the row and column effects, add an intercept and identifiability
constraints, and add the precomputation those priors require.

---

## 1. Context: what the current model is

A Bayesian feature-allocation model for polypharmacy data.

- `N` patients (items, "rows"), indexed `i`. In the full data `N = 6632`.
- `C` conditions (features, "columns"), indexed `c`. `C` is on the order of 12-45.
- `A[i, c] in {0,1}` is a **latent** binary indicator that patient `i` has condition `c`.
- Observed data is a set of prescribed drugs `D_i` per patient, plus a known binary
  drug-indication matrix `B[d, c]` (drug `d` is indicated for condition `c`).

The current generative model is:

```
logit(p[i, c]) = Lambda[i, c] = phi[i] + delta[c]
A[i, c] ~ Bernoulli(sigmoid(Lambda[i, c]))

phi   ~ BYM(tau_s, tau_u; G_I)      # phi[i] = u[i] + v[i]
                                    #   u ~ ICAR(tau_s, G_I)   (structured)
                                    #   v ~ Normal(0, 1/tau_u) (unstructured, iid)
delta ~ ICAR(tau_delta; G_F)

tau_s, tau_u, tau_delta ~ HalfCauchy(2)

P(d in D_i | A[i, :]) = eps + (1 - eps) * min(1, sum_c A[i,c] * B[d,c] / N_c)
   with eps = 0.01 and N_c = sum_d B[d, c]
```

`G_I` is a k-nearest-neighbour graph over patients (k = 10) built from baseline covariates
and a drug-similarity kernel. `G_F` is a k-NN graph over conditions built from a drug kernel.

Inference is **sharded**: patients are split into `M` disjoint shards (currently 14 shards of
500 patients), an independent NUTS chain is run per shard, and the shard posteriors are
combined with a Wasserstein barycenter. Global parameters shared across shards are
`(tau_s, tau_u, tau_delta, delta)`. Shard-specific parameters are `(u[i], v[i])` for the
patients in that shard.

---

## 2. Why it is being changed (read this, it determines correctness)

Three defects, all fixed by the same change.

**(a) `tau` is not a variance parameter for an ICAR.** An intrinsic CAR has precision
`Q = D - W`, which is singular (`Q @ ones = 0`). Marginal variances are
`tau^-1 * [Q^-]_ii` where `Q^-` is a generalized inverse, and those diagonal entries depend
entirely on the graph's size and topology. Concretely, at `tau = 1` the geometric mean
marginal variance is about 0.29 for a 12-node graph and about 4.78 for a 3111-node graph.
So `HalfCauchy(2)` on `tau_delta` encodes a *different* prior belief at every `C` and every
`k`. The fix is to rescale `Q` so that the geometric mean of the marginal variances is
exactly 1; then `tau^-1` is a real marginal variance, comparable across graphs.

**(b) `tau_s` and `tau_u` are only weakly identified.** In the classic BYM parametrization
only their ratio is learnable, and the two components are on incomparable scales because
one is scaled by graph topology and the other is not. BYM2 reparametrizes to a single
marginal precision plus a mixing weight, which are interpretable and near-orthogonal.

**(c) The sharding is currently combining incommensurable quantities.** Each shard's ICAR
lives on the *induced subgraph* of `G_I` over that shard's 500 patients. Different shards
have different subgraph topologies, so unscaled `tau_s` means something different in every
shard - and those `tau_s` draws are then averaged by the barycenter. Also, a k-NN graph
restricted to 500 of 6632 patients will be **disconnected**, often with isolated vertices,
so each shard's ICAR has a different-dimensional null space. After scaling, `tau_phi` and
`lambda_phi` are graph-free, so the barycenter combines like with like.

There is also an identifiability nuisance: with `Lambda = phi + delta` and no intercept,
the overall level floats, the intrinsic priors soft-center it toward zero, and estimated
condition prevalences come out biased low. Adding an explicit intercept plus hard
sum-to-zero constraints on both effect vectors fixes this.

---

## 3. Target model

```
Lambda[i, c] = mu + phi[i] + delta[c]
A[i, c] ~ Bernoulli(sigmoid(Lambda[i, c]))

phi   = (1 / sqrt(tau_phi))   * ( sqrt(1 - lambda_phi)   * v_phi   + sqrt(lambda_phi)   * u_phi   )
delta = (1 / sqrt(tau_delta)) * ( sqrt(1 - lambda_delta) * v_delta + sqrt(lambda_delta) * u_delta )

v_phi   ~ Normal(0, 1)^N        (iid)
u_phi   ~ scaled ICAR(G_I)      (scaled so geometric-mean marginal variance = 1)
v_delta ~ Normal(0, 1)^C        (iid)
u_delta ~ scaled ICAR(G_F)

1/sqrt(tau_phi), 1/sqrt(tau_delta) ~ Exponential, parametrized by P(sd > U) = alpha
lambda_phi, lambda_delta ~ PC prior on [0, 1], base model lambda = 0

mu ~ Normal(0, 5)

constraints: sum_i phi[i] = 0,  sum_c delta[c] = 0
             sum(u) = 0 within each connected component of each graph
```

Interpretation, which is the whole point:
- `1 / tau_phi` is the **total** marginal variance of the patient effects.
- `lambda_phi in [0,1]` is the **fraction of that variance that is spatially structured**.
  `lambda = 0` means pure unstructured heterogeneity, `lambda = 1` means pure smoothing.
- Same for `tau_delta` / `lambda_delta` on the condition side.

Note that BYM2 is applied to **both** `phi` and `delta`. The original model used a plain
ICAR for `delta`. Using BYM2 there too is deliberate: `lambda_delta` near 0 would be an
informative finding (the drug-kernel condition graph carries no signal), and it lets the
model degrade gracefully to independence rather than forcing the graph on the data.

---

## 4. Precomputation (do this outside the model, once, in NumPy)

### 4.1 Scaling factor for an ICAR precision

```python
import numpy as np
import scipy.sparse.csgraph as csgraph

def icar_scaling_factor(Q):
    """
    Q: (n, n) dense array, Q = D - W for ONE CONNECTED COMPONENT with n >= 2.
    Returns s such that s * Q has geometric-mean marginal variance 1.
    """
    n = Q.shape[0]
    J = np.ones((n, n)) / n
    Q_inv = np.linalg.inv(Q + J) - J     # generalized inverse on 1-perp
    return float(np.exp(np.mean(np.log(np.diag(Q_inv)))))
```

The `+ J` / `- J` trick inverts the singular `Q` on the subspace orthogonal to the constant
vector. `np.linalg.pinv(Q)` gives the same answer and is fine at these sizes; use whichever,
but assert the two agree to ~1e-8 in a unit test.

### 4.2 Handle disconnected graphs

Required, not optional - the shard subgraphs will be disconnected. Follow
Freni-Sterrantino, Ventrucci & Rue (2018):

1. Find connected components with `csgraph.connected_components` on the adjacency matrix `W`.
2. For each component of size >= 2: build that component's `Q_comp = D_comp - W_comp`,
   compute `s_comp = icar_scaling_factor(Q_comp)`, and store `s_comp * Q_comp`.
3. Impose sum-to-zero **within each component separately**.
4. For singleton components (isolated vertices): they carry no structured information.
   Set their `u` entry to exactly 0 and let the iid `v` component account for them.
   Do not attempt to scale them.
5. Assemble the per-component scaled blocks back into one block-diagonal scaled `Q_star`,
   in the original node ordering.

Write this as a function that returns, per graph:
- `edge_index`: `(2, E)` int array of the edges of the scaled graph (i < j, each edge once)
- `edge_weight`: `(E,)` float array, the scaled edge weights (`s_comp` for edges in that
  component)
- `comp_id`: `(n,)` int array of component labels
- `n_comp_nonsingleton`: int
- `singleton_mask`: `(n,)` bool

### 4.3 PC prior for lambda (tabulate numerically)

There is no closed form. Compute it once on a grid and pass the log-density table into the
model.

Let `Q_star` be the scaled precision and let `gamma_1..gamma_n` be the eigenvalues of its
generalized inverse `Q_star^-` (drop the null-space directions - there are
`n_comp_nonsingleton` of them). The covariance of the BYM2 mixture at mixing weight
`lambda` is `Sigma(lambda) = (1 - lambda) I + lambda Q_star^-`, which shares eigenvectors
with `I`, so its eigenvalues are `(1 - lambda) + lambda * gamma_j`.

The KLD from the base model (`lambda = 0`, i.e. `Sigma = I`) is

```
KLD(lambda) = 0.5 * sum_j [ (1 - lambda + lambda*gamma_j) - 1 - log(1 - lambda + lambda*gamma_j) ]
d(lambda)   = sqrt(2 * KLD(lambda))
```

The PC prior is exponential on `d` with rate `theta`, pushed back to `lambda`:

```
log pi(lambda) = log(theta) - theta * d(lambda) + log|d'(lambda)|
```

Compute `d(lambda)` on a grid (e.g. 1001 points on `[0, 1)`, stopping at 0.9999 to avoid the
endpoint), get `d'` by `np.gradient`, then solve for `theta` by 1-D root finding so that
`P(lambda < 0.5) = 2/3` under the normalized grid density. Normalize the log-density on the
grid by trapezoid rule. Return `(lambda_grid, log_pi_grid)`.

Sanity checks for this routine:
- `d(0) == 0` and `d` is strictly increasing.
- The tabulated density integrates to 1.
- `P(lambda < 0.5)` is 2/3 to within grid tolerance.

If this routine turns out to be a time sink, fall back to `lambda ~ Beta(1, 1)` (uniform)
and leave a clearly marked `TODO`, but make the PC prior the default path. Expose the choice
as a config flag `lambda_prior in {"pc", "uniform", "beta_half"}` so prior sensitivity can be
reported.

---

## 5. Model code

Use these building blocks.

### 5.1 Scaled ICAR log-density

ICAR is improper; its log-density up to a constant is the pairwise-difference form. With
scaled edge weights:

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

def icar_log_prob(u, edge_index, edge_weight):
    """Scaled ICAR at unit precision: -0.5 * sum_{i~j} w_ij (u_i - u_j)^2."""
    diff = u[edge_index[0]] - u[edge_index[1]]
    return -0.5 * jnp.sum(edge_weight * diff ** 2)
```

Sample `u` as an unconstrained latent with `dist.ImproperUniform` (support real, event
shape `(n,)`), then add `numpyro.factor("u_icar", icar_log_prob(...))`.

### 5.2 Sum-to-zero

Use the standard soft constraint, which is well behaved under NUTS:

```python
numpyro.factor("u_soft_sum_to_zero",
               dist.Normal(0.0, 0.001 * n).log_prob(jnp.sum(u)))
```

Apply it **per connected component** for `u` (use `jax.ops.segment_sum` over `comp_id`).
Apply it once to the *final* `phi` vector and once to the final `delta` vector, so that `mu`
is identified. Note the mild consequence: constraining the assembled `phi` slightly perturbs
its marginal variance relative to the exact `1/tau_phi`; this is negligible for `N` in the
hundreds and is standard practice, but mention it in a code comment.

A hard QR-based sum-to-zero transform is an acceptable alternative if you prefer it; if you
use it, apply it consistently and document the Jacobian.

### 5.3 Tabulated log-prior for lambda

```python
lam = numpyro.sample("lambda_phi", dist.Uniform(0.0, 1.0))
numpyro.factor("lambda_phi_pc", jnp.interp(lam, lambda_grid, log_pi_grid))
```

(The `Uniform` supplies the support and the transform; the `factor` supplies the PC
reweighting. Do not double-count - `log_pi_grid` should be the full target log-density, and
the `Uniform` contributes a constant.)

### 5.4 Prior on the standard deviations

PC prior on the SD is exponential: `P(sd > U) = alpha` gives rate `theta_U = -log(alpha) / U`.

```python
sd_phi = numpyro.sample("sd_phi", dist.Exponential(theta_U))
tau_phi = 1.0 / sd_phi ** 2
```

Defaults: `U = 1.0`, `alpha = 0.01`. Expose both as config.

### 5.5 Assembling an effect vector

Write one reusable helper, called twice (once for `phi` with `G_I`, once for `delta` with
`G_F`):

```python
def bym2_effect(name, n, graph, lambda_grid, log_pi_grid, sd_U, sd_alpha):
    theta_U = -jnp.log(sd_alpha) / sd_U
    sd  = numpyro.sample(f"sd_{name}", dist.Exponential(theta_U))
    lam = numpyro.sample(f"lambda_{name}", dist.Uniform(0.0, 1.0))
    numpyro.factor(f"lambda_{name}_pc", jnp.interp(lam, lambda_grid, log_pi_grid))

    v = numpyro.sample(f"v_{name}", dist.Normal(0., 1.).expand([n]).to_event(1))
    u = numpyro.sample(f"u_{name}", dist.ImproperUniform(
            dist.constraints.real, (), (n,)))
    numpyro.factor(f"u_{name}_icar",
                   icar_log_prob(u, graph.edge_index, graph.edge_weight))
    # zero out singletons, sum-to-zero per component  (see 4.2, 5.2)
    ...
    eff = sd * (jnp.sqrt(1. - lam) * v + jnp.sqrt(lam) * u)
    numpyro.factor(f"{name}_soft_sum_to_zero",
                   dist.Normal(0., 0.001 * n).log_prob(jnp.sum(eff)))
    return numpyro.deterministic(name, eff)
```

### 5.6 Wiring it up

```python
mu    = numpyro.sample("mu", dist.Normal(0., 5.))
phi   = bym2_effect("phi",   N, graph_I, ...)
delta = bym2_effect("delta", C, graph_F, ...)
Lambda = mu + phi[:, None] + delta[None, :]
# ... existing A sampling and drug likelihood, UNCHANGED ...
```

---

## 6. Changes to the sharded inference

- Compute the scaling factor **per shard**, from that shard's induced subgraph of `G_I` -
  not from the full-data graph. This is the point of the exercise: after per-shard scaling,
  `tau_phi` and `lambda_phi` mean the same thing in every shard.
- The set of global parameters changes. It was
  `theta_0 = (tau_s, tau_u, tau_delta, delta)`. It becomes
  `theta_0 = (mu, sd_delta, lambda_delta, delta, sd_phi, lambda_phi)`.
  Note `sd_phi` and `lambda_phi` are now legitimately global (they were not before), and
  `mu` is new and global.
- Shard-specific parameters become `(v_phi[i], u_phi[i])` for patients in the shard.
- The fractional prior `p_m(theta_0) â p(theta_0)^(1/M)` must be applied to the *new* global
  parameter set, including the tabulated PC log-densities and `mu`. Scale every global prior
  log-density term by `1/M`. Do not scale the shard-specific `v_phi` / `u_phi` terms.
- `lambda_phi` is bounded in `[0,1]`, so barycentering it directly is questionable. Combine
  it on the logit scale and transform back, or document the choice.

---

## 7. Deliverables

1. `precompute.py` - graph scaling, component handling, PC-prior tabulation. Pure NumPy/SciPy,
   no JAX. Cache results to disk keyed by a hash of the adjacency matrix.
2. Updated model module with `bym2_effect` and the new model function. Keep the old model
   function available behind a flag (`prior="bym"` vs `prior="bym2"`) so the two can be
   compared on the same data.
3. Unit tests:
   - `icar_scaling_factor` agrees with `pinv`-based computation.
   - After scaling, the geometric mean of `diag(Q_star^-)` is 1.0 to within 1e-8.
   - Scaling factor is invariant to node permutation.
   - A disconnected graph is handled: per-component scaling gives geometric-mean marginal
     variance 1 within each component.
   - PC-prior table integrates to 1 and gives `P(lambda < 0.5) = 2/3`.
   - **Prior predictive check**: with the likelihood detached, simulate from the prior at
     `lambda = 0` and `lambda = 1` and confirm the marginal SD of `phi` is close to
     `1/sqrt(tau_phi)` in both cases. This is the single most important test - it is exactly
     the property that plain BYM lacks.
4. A short script reproducing the identifiability fix: fit both `prior="bym"` and
   `prior="bym2"` on the same data and plot posterior mean `delta_c` against empirical
   condition prevalence. The BYM2 fit is expected to track the empirical prevalences more
   closely; the old fit is expected to shrink them toward zero.

## 8. Things not to change

- The drug likelihood `P(d in D_i | A)` and `eps = 0.01`.
- How `A` is sampled or marginalized.
- The construction of the graphs `G_I` and `G_F` themselves (the ATC string kernel, the k-NN
  step, `k = 10`). Only the *precision matrix built from* those graphs is rescaled.
- The number of shards or how patients are assigned to shards.

## 9. References

- Sørbye & Rue (2014), "Scaling intrinsic Gaussian Markov random field priors in spatial
  modelling", Spatial Statistics 8:39-51.
- Riebler, Sørbye, Simpson & Rue (2016), "An intuitive Bayesian spatial model for disease
  mapping that accounts for scaling", SMMR 25(4):1145-1165. (This is the BYM2 paper.)
- Freni-Sterrantino, Ventrucci & Rue (2018), "A note on intrinsic conditional autoregressive
  models for disconnected graphs", Spatial and Spatio-temporal Epidemiology 26:25-34.
- Simpson, Rue, Riebler, Martins & Sørbye (2017), "Penalising model component complexity",
  Statistical Science 32(1):1-28. (PC priors.)
- Reference implementation of scaled ICAR / BYM2 with disconnected graphs, in Stan:
  https://github.com/ConnorDonegan/Stan-IAR/

## 10. Addendum: low-rank patient-condition interaction

Added after the initial BYM2 conversion above. The target model (section 3) becomes:

```
Lambda[i, c] = mu + phi[i] + delta[c] + eta[i]' theta[c]
```

`eta[i]`, `theta[c]` are length-`K` vectors (`K = 5` by default, configurable), giving a
plain bilinear (PPCA/AMMI-style) interaction term with no graph structure of its own.

```
eta_raw   ~ Normal(0, 1), shape (I, K), iid
theta_raw ~ Normal(0, 1), shape (C, K), iid
eta[:, k]   = eta_raw[:, k]   - mean_i(eta_raw[:, k])     for every k   (exact, by subtraction)
theta[:, k] = theta_raw[:, k] - mean_c(theta_raw[:, k])   for every k
sd_inter ~ Exponential(theta_U)   (same PC-style SD prior as sd_phi/sd_delta, section 5.4)
interaction[i, c] = (sd_inter / sqrt(K)) * (eta[i]' theta[c])
```

**Identifiability.** Two distinct issues:

1. *Aliasing with the additive fields* - a nonzero mean of `theta` over `c` would shift every
   `phi[i]` by `eta[i]' theta_bar`, and symmetrically for `eta`'s mean against `delta`. Fixed
   exactly by the per-factor double-centering above (`sum_i eta[i,k] = 0`, `sum_c theta[c,k] = 0`
   for every `k`), the same device AMMI models use for genotype-environment interaction. Unlike
   `u_phi`/`u_delta`'s sum-to-zero (section 5.2), this is done by hard subtraction of the sample
   mean rather than a soft `numpyro.factor` penalty: there's no per-connected-component structure
   to complicate it here, so the deterministic transform is exact and needs no extra tolerance
   hyperparameter.
2. *Rotational invariance* - `eta @ theta.T` is unchanged under any joint `K x K` orthogonal
   rotation of `(eta, theta)`. This is **not** resolved. Individual factors/columns of `eta`/
   `theta` are only identified up to a shared rotation and are not directly interpretable or
   comparable across posterior draws or chains without a post-hoc alignment (e.g. Procrustes).
   The reconstructed interaction matrix `eta @ theta.T`, and therefore `Lambda`, is fully
   identified regardless - this is what MCMC diagnostics (r_hat on `Lambda`/held-out predictive
   metrics) should be judged on, not r_hat on `eta`/`theta` themselves.

**Scale.** A single `sd_inter` multiplies the whole term rather than giving `eta` and `theta`
separate scales, which would leave only their product identified. Dividing `eta @ theta.T` by
`sqrt(K)` keeps its marginal variance ~1 (for centered near-unit-variance factors) independent of
`K`, so `sd_inter` means roughly the same thing - a total interaction SD, comparable in scale to
`sd_phi`/`sd_delta` - regardless of how many factors `K` are used (same "hyperparameters should
mean the same thing across configurations" reasoning as the graph scaling in section 2a).

**What's exposed.** `sd_inter`, `eta` (I x K), `theta` (C x K) are `numpyro.deterministic`/sample
sites. The assembled `(I, C)` interaction matrix, like `Lambda` itself, is deliberately **not** a
site (same OOM concern as section 5.6's `Lambda` note) - reconstruct it post hoc as
`(sd_inter / sqrt(K)) * (eta @ theta.T)`.

**Ground truth.** Per section 8, data-generating truth is unchanged (still the legacy
`tau_s/tau_u/rho/xi` generator, no true interaction term). Fitting the interaction-augmented model
against that truth is therefore also a check that the added flexibility doesn't hurt phi/delta
recovery when no interaction is actually present - `sd_inter` should shrink toward 0 in that case.

`K = 0` disables the interaction term entirely (falls back to the pre-addendum model).

