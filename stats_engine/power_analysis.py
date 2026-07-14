"""
Power analysis module for PulseMetrics.
Given a baseline conversion rate and a minimum detectable effect (MDE),
compute the required sample size per group to achieve a target power.

Also supports the inverse: given a sample size, compute achieved power.

Wraps statsmodels' NormalIndPower for the underlying math (using the
established, peer-reviewed implementation rather than reinventing it --
the differentiator here is packaging this into a usable "experiment
designer" workflow, not re-deriving power analysis from scratch).
"""
import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def required_sample_size(baseline_rate, mde_absolute, alpha=0.05, power=0.8):
    """
    baseline_rate: current conversion rate (e.g. 0.05 for 5%)
    mde_absolute: minimum detectable *absolute* effect you want to be able to detect
                  (e.g. 0.005 for a 0.5 percentage point lift)
    Returns required sample size PER GROUP.
    """
    target_rate = baseline_rate + mde_absolute
    effect_size = proportion_effectsize(baseline_rate, target_rate)

    analysis = NormalIndPower()
    n_per_group = analysis.solve_power(
        effect_size=effect_size, alpha=alpha, power=power, ratio=1.0, alternative="two-sided"
    )
    return {
        "baseline_rate": baseline_rate,
        "target_rate": target_rate,
        "mde_absolute": mde_absolute,
        "mde_relative": mde_absolute / baseline_rate if baseline_rate > 0 else float("nan"),
        "effect_size_h": effect_size,
        "alpha": alpha,
        "power": power,
        "required_n_per_group": int(np.ceil(n_per_group)),
        "required_n_total": int(np.ceil(n_per_group)) * 2,
    }


def achieved_power(baseline_rate, mde_absolute, n_per_group, alpha=0.05):
    """Given a fixed sample size, what power do we actually achieve to detect the MDE?"""
    target_rate = baseline_rate + mde_absolute
    effect_size = proportion_effectsize(baseline_rate, target_rate)

    analysis = NormalIndPower()
    power = analysis.solve_power(
        effect_size=effect_size, alpha=alpha, nobs1=n_per_group, ratio=1.0, alternative="two-sided"
    )
    return {
        "baseline_rate": baseline_rate,
        "mde_absolute": mde_absolute,
        "n_per_group": n_per_group,
        "alpha": alpha,
        "achieved_power": power,
    }


def estimate_duration_days(required_n_total, daily_traffic):
    """Simple duration estimate given expected total daily traffic across both groups."""
    if daily_traffic <= 0:
        return float("inf")
    return int(np.ceil(required_n_total / daily_traffic))
