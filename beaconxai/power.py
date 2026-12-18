"""Simple paired-effect power helpers for study planning (no TEST access)."""
from __future__ import annotations

from scipy.stats import norm


def two_sided_power(effect: float, standard_error: float, alpha: float = 0.05) -> float:
    """Normal-approximation two-sided power for a paired effect estimate."""
    if standard_error <= 0.0:
        raise ValueError("standard_error must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    zcrit = float(norm.ppf(1.0 - alpha / 2.0))
    z = abs(float(effect)) / float(standard_error)
    return float(norm.sf(zcrit - z) + norm.cdf(-zcrit - z))


def sample_multiplier_for_power(
    observed_standard_error: float,
    target_effect: float,
    *,
    target_power: float = 0.8,
    alpha: float = 0.05,
) -> float:
    """Approximate multiplier of n needed to reach target power for effect."""
    if observed_standard_error <= 0.0:
        raise ValueError("observed_standard_error must be positive")
    if target_effect == 0.0:
        raise ValueError("target_effect must be non-zero")
    if not 0.0 < target_power < 1.0:
        raise ValueError("target_power must be in (0, 1)")
    zcrit = float(norm.ppf(1.0 - alpha / 2.0))
    zpow = float(norm.ppf(target_power))
    required_se = abs(float(target_effect)) / (zcrit + zpow)
    return float((observed_standard_error / required_se) ** 2)
