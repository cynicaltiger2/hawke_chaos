"""
M5 Chaos Forecasting — Fault Injection Testing (Systematic) + Hawkes Process
==============================================================================

Defines parameterized, reproducible experiments for chaos engineering
with full Hawkes process integration.

Each experiment is formally defined as:

    E_k = (model, failure_type, intensity, seed, μ, α, β)

This module:
1. Enumerates all experiment combinations including Hawkes parameter grid
2. Uses fixed random seeds for reproducibility
3. Instantiates a HawkesProcess per experiment and threads it through chaos
4. Returns perturbed data ready for model evaluation

When USE_HAWKES is False (config), the Hawkes parameters are omitted
and the pipeline reduces to the original Bernoulli-based experiments:
    E_k = (model, failure_type, intensity, seed)
"""

import numpy as np
import pandas as pd
from itertools import product
from typing import List, Dict, Tuple, Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    FAILURE_TYPES, FAILURE_INTENSITIES, RANDOM_SEEDS, DEMAND_SPIKE_FRAC,
    USE_HAWKES, HAWKES_MU_VALUES, HAWKES_ALPHA_VALUES, HAWKES_BETA_VALUES,
)
from src.chaos.chaos_monkey import apply_chaos_monkey
from src.chaos.chaos_kong import (
    apply_store_removal, apply_temporal_outage, apply_demand_spike
)
from src.chaos.hawkes_process import HawkesProcess, HawkesParams


def enumerate_experiments(
    models: List[str] = None,
    failure_types: List[str] = None,
    seeds: List[int] = None,
    use_hawkes: bool = None,
) -> List[Dict]:
    """
    Enumerate all experiment configurations.

    E_k = (model, failure_type, intensity, seed, μ, α, β)

    When use_hawkes is True, the full Hawkes parameter grid is crossed
    with the existing failure × intensity × seed grid.

    When use_hawkes is False, Hawkes columns are set to 0 and the
    experiment count matches the original pipeline exactly.

    Parameters
    ----------
    models : list of str
        Model names (e.g., ['lgbm', 'mlp']).
    failure_types : list of str
        Chaos types to test. Default: all.
    seeds : list of int
        Random seeds. Default: from config.
    use_hawkes : bool
        Whether to include Hawkes parameter sweep.
        Default: USE_HAWKES from config.

    Returns
    -------
    list of dicts, each with keys:
        'model', 'failure_type', 'intensity', 'seed',
        'mu', 'alpha', 'beta', 'experiment_id'
    """
    models = models or ['lgbm']
    failure_types = failure_types or FAILURE_TYPES
    seeds = seeds or RANDOM_SEEDS
    if use_hawkes is None:
        use_hawkes = USE_HAWKES

    # Hawkes parameter grid
    if use_hawkes:
        hawkes_grid = list(product(
            HAWKES_MU_VALUES, HAWKES_ALPHA_VALUES, HAWKES_BETA_VALUES
        ))
    else:
        hawkes_grid = [(0.0, 0.0, 1.0)]  # α=0 → Bernoulli equivalent

    experiments = []
    exp_id = 0

    # Baseline (no chaos) — one per model × seed × hawkes config
    for model in models:
        for seed in seeds:
            # Baselines don't use Hawkes (no perturbation to drive)
            experiments.append({
                'experiment_id': exp_id,
                'model': model,
                'failure_type': 'baseline',
                'intensity': 0.0,
                'seed': seed,
                'mu': 0.0,
                'alpha': 0.0,
                'beta': 1.0,
            })
            exp_id += 1

    # Chaos experiments with Hawkes grid
    for model in models:
        for ft in failure_types:
            intensities = FAILURE_INTENSITIES.get(ft, [0.0])
            for intensity in intensities:
                for seed in seeds:
                    for (mu, alpha, beta) in hawkes_grid:
                        experiments.append({
                            'experiment_id': exp_id,
                            'model': model,
                            'failure_type': ft,
                            'intensity': intensity,
                            'seed': seed,
                            'mu': mu,
                            'alpha': alpha,
                            'beta': beta,
                        })
                        exp_id += 1

    n_hawkes = len(hawkes_grid)
    n_ft_intensities = sum(
        len(FAILURE_INTENSITIES.get(ft, [0])) for ft in failure_types
    )

    print(f"[FaultInjection] Enumerated {len(experiments)} experiments "
          f"({len(models)} models × {len(failure_types)} failures × "
          f"{n_ft_intensities} intensities × {len(seeds)} seeds × "
          f"{n_hawkes} Hawkes configs + baselines)")

    return experiments


def _create_hawkes_for_experiment(
    experiment: Dict,
) -> Optional[HawkesProcess]:
    """
    Create a HawkesProcess instance from experiment specification.

    Returns None if alpha == 0 (Bernoulli fallback) or if
    it's a baseline experiment.

    Parameters
    ----------
    experiment : dict
        Must contain 'mu', 'alpha', 'beta', 'seed'.

    Returns
    -------
    HawkesProcess or None
    """
    alpha = experiment.get('alpha', 0.0)
    mu = experiment.get('mu', 0.0)
    beta = experiment.get('beta', 1.0)

    if alpha == 0.0 or experiment['failure_type'] == 'baseline':
        return None

    params = HawkesParams(mu=mu, alpha=alpha, beta=beta)
    return HawkesProcess(params=params, seed=experiment['seed'])


def inject_fault(
    experiment: Dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list,
    df_full: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, np.ndarray, Optional[HawkesProcess]]:
    """
    Apply the specified fault injection to test data.

    Now returns a 3-tuple including the HawkesProcess instance
    (for intensity trace logging).

    Parameters
    ----------
    experiment : dict
        Experiment specification with 'failure_type', 'intensity',
        'seed', 'mu', 'alpha', 'beta'.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : np.ndarray
        Test target values.
    feature_cols : list
        Numeric feature columns.
    df_full : pd.DataFrame, optional
        Full dataset (needed for Chaos Kong store removal).

    Returns
    -------
    (X_perturbed, y_perturbed, hawkes_process) : tuple
        hawkes_process is None for baseline or when Hawkes is disabled.
    """
    ft = experiment['failure_type']
    intensity = experiment['intensity']
    seed = experiment['seed']

    if ft == 'baseline':
        return X_test, y_test, None

    # Create Hawkes process for this experiment
    hawkes = _create_hawkes_for_experiment(experiment)

    # ─── Chaos Monkey perturbations ─────────────────────────────────

    if ft == 'missing_data':
        lag_roll_cols = [c for c in feature_cols if any(
            c.startswith(p) for p in ('lag_', 'rmean_', 'rstd_')
        )]
        from src.chaos.chaos_monkey import apply_feature_dropout
        X_out = apply_feature_dropout(
            X_test, lag_roll_cols, p=intensity, seed=seed, hawkes=hawkes
        )
        return X_out, y_test, hawkes

    if ft in ('noise_injection', 'feature_dropout', 'batch_corruption'):
        X_out, y_out = apply_chaos_monkey(
            chaos_type=ft,
            X=X_test,
            y=y_test,
            feature_cols=feature_cols,
            intensity=intensity,
            seed=seed,
            hawkes=hawkes,
        )
        return X_out, y_out, hawkes

    # ─── Chaos Kong perturbations ───────────────────────────────────

    if ft == 'demand_spike':
        y_spiked, _ = apply_demand_spike(
            y=y_test,
            alpha=intensity,
            spike_fraction=DEMAND_SPIKE_FRAC,
            seed=seed,
            hawkes=hawkes,
        )
        return X_test, y_spiked, hawkes

    if ft == 'temporal_outage':
        n = len(y_test)
        rng = np.random.RandomState(seed)
        n_zero = min(int(intensity / 28 * n), n)
        zero_idx = rng.choice(n, size=n_zero, replace=False)
        y_out = y_test.copy()
        y_out[zero_idx] = 0

        # Record these outage events in Hawkes history
        if hawkes is not None:
            for idx in sorted(zero_idx):
                hawkes.record_event(float(idx))

        return X_test, y_out, hawkes

    if ft == 'store_removal':
        if 'store_id' in X_test.columns:
            rng = np.random.RandomState(seed)
            all_stores = X_test['store_id'].unique()
            n_remove = min(int(intensity), len(all_stores) - 1)
            removed = rng.choice(all_stores, size=n_remove, replace=False)

            # Hawkes cascading: additional stores may be removed
            if hawkes is not None:
                remaining = [s for s in all_stores if s not in removed]
                extra_removed = []
                for step, store in enumerate(remaining):
                    hawkes.record_event(float(step))  # base removals excite
                    p = hawkes.failure_probability(float(n_remove + step))
                    if rng.uniform() < p:
                        extra_removed.append(store)
                        hawkes.record_event(float(n_remove + step))
                    else:
                        break
                removed = list(removed) + extra_removed

            keep_mask = ~X_test['store_id'].isin(removed)
            return X_test[keep_mask].copy(), y_test[keep_mask.values], hawkes

        elif 'store_id_enc' in X_test.columns:
            rng = np.random.RandomState(seed)
            all_stores = X_test['store_id_enc'].unique()
            n_remove = min(int(intensity), len(all_stores) - 1)
            removed = rng.choice(all_stores, size=n_remove, replace=False)

            if hawkes is not None:
                remaining = [s for s in all_stores if s not in removed]
                extra_removed = []
                for step, store in enumerate(remaining):
                    hawkes.record_event(float(step))
                    p = hawkes.failure_probability(float(n_remove + step))
                    if rng.uniform() < p:
                        extra_removed.append(store)
                        hawkes.record_event(float(n_remove + step))
                    else:
                        break
                removed = list(removed) + extra_removed

            keep_mask = ~X_test['store_id_enc'].isin(removed)
            return X_test[keep_mask].copy(), y_test[keep_mask.values], hawkes
        else:
            print(f"[FaultInjection] WARNING: store_id not in test data, "
                  f"skipping store_removal")
            return X_test, y_test, hawkes

    raise ValueError(f"Unknown failure_type: {ft}")


def get_experiment_label(experiment: Dict) -> str:
    """
    Get a human-readable label for an experiment.

    Includes Hawkes parameters when they are non-zero.
    """
    ft = experiment['failure_type']
    intensity = experiment['intensity']
    alpha = experiment.get('alpha', 0.0)
    beta = experiment.get('beta', 1.0)
    mu = experiment.get('mu', 0.0)

    labels = {
        'baseline': 'Baseline (no chaos)',
        'missing_data': f'Missing Data (p={intensity})',
        'noise_injection': f'Noise (σ={intensity})',
        'feature_dropout': f'Feature Dropout (p={intensity})',
        'batch_corruption': f'Batch Corruption (f={intensity})',
        'store_removal': f'Store Removal (n={int(intensity)})',
        'temporal_outage': f'Temporal Outage (Δ={int(intensity)}d)',
        'demand_spike': f'Demand Spike (α={intensity})',
    }

    label = labels.get(ft, f'{ft}({intensity})')

    # Append Hawkes params if active
    if alpha > 0:
        label += f' [H: μ={mu}, α={alpha}, β={beta}]'

    return label
