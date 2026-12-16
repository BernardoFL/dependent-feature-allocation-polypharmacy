"""
Unit tests for the sharded (consensus Monte Carlo) BYM2 fit: the fractional
prior in bym2_static_model and the combination in combine_shard_results.py.

Run with: pytest test_bym2_shards.py -v
"""

import json

import numpy as np
import jax
import jax.numpy as jnp
from numpyro import handlers

from bym2_model import bym2_static_model
from combine_shard_results import combine
from test_bym2_interaction import _small_graph_data, _run_tiny_mcmc

GLOBAL_SITES = {'mu', 'sd_phi', 'lambda_phi', 'lambda_phi_pc', 'sd_delta', 'lambda_delta',
                'lambda_delta_pc', 'v_delta', 'u_delta', 'u_delta_icar', 'sd_inter'}
SHARD_SITES = {'v_phi', 'u_phi', 'u_phi_icar', 'eta_raw', 'theta_raw', 'obs',
               'phi_soft_sum_to_zero', 'delta_soft_sum_to_zero',
               'u_phi_soft_sum_to_zero_per_component', 'u_delta_soft_sum_to_zero_per_component'}


def _site_scales(global_prior_scale):
    graph_I = _small_graph_data(10, seed=0)
    graph_F = _small_graph_data(6, seed=1)
    y = jnp.zeros((10, 6))
    params = {k: v[0] for k, v in _run_tiny_mcmc(bym2_static_model, graph_I, graph_F, y, K=2).items()}
    model = handlers.substitute(handlers.seed(bym2_static_model, jax.random.PRNGKey(0)), data=params)
    tr = handlers.trace(model).get_trace(graph_I, graph_F, y, K=2, global_prior_scale=global_prior_scale)
    return {name: (1.0 if site.get('scale') is None else float(site['scale']))
            for name, site in tr.items() if site['type'] == 'sample'}


def test_fractional_prior_scales_only_global_sites():
    scales = _site_scales(0.25)
    assert GLOBAL_SITES | SHARD_SITES <= set(scales)
    for name in GLOBAL_SITES:
        assert scales[name] == 0.25, name
    for name in SHARD_SITES:
        assert scales[name] == 1.0, name


def test_default_is_unsharded():
    assert all(s == 1.0 for s in _site_scales(1.0).values())


def _fake_shard(path, rng, start, end, offset, draws=400, C=6, K=2):
    n = end - start
    smp = {
        'mu': rng.normal(-6.5 + offset, 0.1, draws),
        'sd_phi': np.abs(rng.normal(0.9, 0.05, draws)),
        'lambda_phi': rng.uniform(0.6, 0.9, draws),
        'sd_delta': np.abs(rng.normal(2.5, 0.2, draws)),
        'lambda_delta': rng.uniform(0.2, 0.5, draws),
        'sd_inter': np.abs(rng.normal(1.6, 0.1, draws)),
        'delta': rng.normal(offset, 1.0, (draws, C)),
        'phi': rng.normal(0, 1, (draws, n)),
        'eta': rng.normal(0, 1, (draws, n, K)),
        'theta': rng.normal(0, 1, (draws, C, K)),
    }
    path.mkdir()
    np.save(path / 'mcmc_samples.npy', smp)
    return smp


def test_combine_shapes_and_barycenter(tmp_path):
    rng = np.random.default_rng(0)
    bounds, offsets = [(0, 7), (7, 12), (12, 20)], [-0.3, 0.0, 0.3]
    shards = []
    for m, ((s, e), off) in enumerate(zip(bounds, offsets)):
        d = tmp_path / f'shard_{m:02d}'
        _fake_shard(d, rng, s, e, off)
        shards.append({'shard_id': m, 'start_idx': s, 'end_idx': e, 'dir': str(d)})
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'shards': shards}))

    out = combine(str(manifest), n_support=200)

    assert out['phi'].shape == (200, 20)
    assert out['eta'].shape == (200, 20, 2)
    assert out['theta_shard'].shape == (200, 3, 6, 2)
    assert out['delta'].shape == (200, 6)
    assert np.array_equal(out['shard_of_patient'], np.repeat([0, 1, 2], [7, 5, 8]))
    assert np.all((out['lambda_phi'] > 0) & (out['lambda_phi'] < 1))
    # W2 barycenter of location-shifted measures sits at the mean location
    assert abs(out['mu'].mean() - (-6.5)) < 0.05
    assert abs(out['delta'].mean()) < 0.1
    assert (tmp_path / 'mcmc_samples.npy').exists()
    assert (tmp_path / 'combine_info.json').exists()
