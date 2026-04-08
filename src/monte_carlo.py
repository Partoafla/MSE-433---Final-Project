"""
Monte Carlo Simulation Module – Hotel Overbooking Optimization
MSE 433 Individual Project

Reusable module for simulating arrival uncertainty and computing
optimal overbooking levels based on per-booking cancellation probabilities.

This directly addresses the professor's feedback:
"Where will you obtain the probability distributions from?"
→ Answer: Bernoulli trials on each booking's LR-predicted cancel probability.
"""

import numpy as np
import pandas as pd


def simulate_arrivals(cancel_probs, n_sims=1000, seed=42):
    """
    Simulate arrival counts via independent Bernoulli trials.

    For each simulation, every booking independently shows up with
    probability (1 - cancel_prob). The sum of all show-ups is one
    simulated arrival count. Running n_sims gives a full distribution.

    Parameters
    ----------
    cancel_probs : array-like
        Per-booking predicted cancellation probability (0-1).
    n_sims : int
        Number of Monte Carlo simulation runs.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    arrivals : np.ndarray of shape (n_sims,)
        Simulated total arrival counts.
    stats : dict
        Summary statistics: mean, std, and percentiles.

    Example
    -------
    >>> probs = np.array([0.3, 0.5, 0.1, 0.7, 0.2])
    >>> arrivals, stats = simulate_arrivals(probs, n_sims=500)
    >>> print(f"Mean arrivals: {stats['mean']:.1f}")
    """
    rng = np.random.default_rng(seed)
    cancel_probs = np.asarray(cancel_probs, dtype=float)
    n_bookings = len(cancel_probs)

    # Shape: (n_sims, n_bookings) – each row is one simulation
    rand_matrix = rng.random((n_sims, n_bookings))
    show_up_matrix = rand_matrix > cancel_probs   # True = guest arrives
    arrivals = show_up_matrix.sum(axis=1)         # shape: (n_sims,)

    stats = {
        'mean':  arrivals.mean(),
        'std':   arrivals.std(),
        'p5':    np.percentile(arrivals, 5),
        'p25':   np.percentile(arrivals, 25),
        'p50':   np.percentile(arrivals, 50),
        'p75':   np.percentile(arrivals, 75),
        'p95':   np.percentile(arrivals, 95),
        'min':   arrivals.min(),
        'max':   arrivals.max(),
        'n_bookings': n_bookings,
        'expected_cancel': cancel_probs.mean(),
    }
    return arrivals, stats


def calculate_expected_profit(arrivals, capacity, overbooking_level,
                               adr=100.0, penalty_cost=300.0):
    """
    Calculate expected profit across simulated arrivals for a given overbooking level.

    Revenue model:
        Revenue       = min(actual_arrivals, capacity) × adr
        Bumped guests = max(0, actual_arrivals - (capacity + overbooking_level))
        Penalty       = bumped_guests × penalty_cost
        Profit        = Revenue - Penalty

    Parameters
    ----------
    arrivals : np.ndarray
        Simulated arrival counts from simulate_arrivals().
    capacity : int
        Hotel room capacity.
    overbooking_level : int
        Number of extra bookings accepted beyond capacity.
    adr : float
        Average Daily Rate per room per night.
    penalty_cost : float
        Cost per bumped guest (compensation, relocation, reputation).

    Returns
    -------
    dict with keys: mean_profit, std_profit, pct_oversell, mean_bumped,
                    mean_revenue, mean_penalty, occupancy_rate
    """
    arrivals = np.asarray(arrivals)
    total_accepted = capacity + overbooking_level

    revenue   = np.minimum(arrivals, capacity) * adr
    bumped    = np.maximum(0, arrivals - total_accepted)
    penalty   = bumped * penalty_cost
    profit    = revenue - penalty

    return {
        'mean_profit':    profit.mean(),
        'std_profit':     profit.std(),
        'pct_oversell':   (arrivals > total_accepted).mean() * 100,
        'mean_bumped':    bumped.mean(),
        'mean_revenue':   revenue.mean(),
        'mean_penalty':   penalty.mean(),
        'occupancy_rate': (np.minimum(arrivals, capacity) / capacity).mean() * 100,
    }


def find_optimal_overbooking(cancel_probs, capacity, adr=100.0,
                              penalty_cost=300.0, max_overbooking=30,
                              n_sims=1000, seed=42):
    """
    Find the overbooking level that maximises expected profit.

    Parameters
    ----------
    cancel_probs : array-like
        Per-booking cancellation probabilities.
    capacity : int
        Hotel capacity.
    adr : float
        Average Daily Rate.
    penalty_cost : float
        Cost per bumped guest.
    max_overbooking : int
        Maximum overbooking level to test.
    n_sims : int
        Number of simulation runs.
    seed : int
        Random seed.

    Returns
    -------
    results_df : pd.DataFrame
        Table of (overbooking_level, expected_profit, pct_oversell, …)
    optimal_level : int
        Overbooking level with highest expected profit.
    optimal_profit : float
        Expected profit at the optimal level.
    """
    arrivals, _ = simulate_arrivals(cancel_probs, n_sims=n_sims, seed=seed)

    rows = []
    for ob in range(0, max_overbooking + 1):
        res = calculate_expected_profit(arrivals, capacity, ob, adr, penalty_cost)
        rows.append({'overbooking_level': ob, **res})

    df = pd.DataFrame(rows)
    best_idx   = df['mean_profit'].idxmax()
    optimal_level  = int(df.loc[best_idx, 'overbooking_level'])
    optimal_profit = df.loc[best_idx, 'mean_profit']

    return df, optimal_level, optimal_profit
