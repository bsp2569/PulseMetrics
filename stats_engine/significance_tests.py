"""
Significance testing module for PulseMetrics.
Implements a two-proportion z-test (for conversion-rate style binary metrics)
and Welch's t-test (for continuous metrics like AOV, session duration).
"""
import numpy as np
from scipy import stats


def two_proportion_z_test(conversions_a, n_a, conversions_b, n_b, alpha=0.05):
    """
    Two-proportion z-test for comparing conversion rates between two groups.

    conversions_a, n_a: successes and total sample size for group A (control)
    conversions_b, n_b: successes and total sample size for group B (treatment)

    Returns a dict with rates, absolute/relative lift, z-stat, p-value,
    confidence interval on the difference, and a significance verdict.
    """
    p_a = conversions_a / n_a
    p_b = conversions_b / n_b

    p_pool = (conversions_a + conversions_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))

    if se_pool == 0:
        z_stat = 0.0
        p_value = 1.0
    else:
        z_stat = (p_b - p_a) / se_pool
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # CI on the difference (unpooled SE, standard approach for a CI)
    se_diff = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    diff = p_b - p_a
    ci_low = diff - z_crit * se_diff
    ci_high = diff + z_crit * se_diff

    relative_lift = (p_b - p_a) / p_a if p_a > 0 else float("nan")

    return {
        "rate_a": float(p_a),
        "rate_b": float(p_b),
        "absolute_lift": float(diff),
        "relative_lift": float(relative_lift),
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "ci_95": (float(ci_low), float(ci_high)),
        "significant": bool(p_value < alpha),
        "alpha": alpha,
    }


def welch_t_test(sample_a, sample_b, alpha=0.05):
    """
    Welch's t-test for comparing means of a continuous metric between two groups
    (does not assume equal variances -- the safer default vs. Student's t-test).
    """
    sample_a = np.asarray(sample_a, dtype=float)
    sample_b = np.asarray(sample_b, dtype=float)

    t_stat, p_value = stats.ttest_ind(sample_b, sample_a, equal_var=False)

    mean_a, mean_b = sample_a.mean(), sample_b.mean()
    diff = mean_b - mean_a

    se_a = sample_a.std(ddof=1) / np.sqrt(len(sample_a))
    se_b = sample_b.std(ddof=1) / np.sqrt(len(sample_b))
    se_diff = np.sqrt(se_a**2 + se_b**2)

    # Welch-Satterthwaite degrees of freedom
    df = (se_a**2 + se_b**2) ** 2 / (
        (se_a**4) / (len(sample_a) - 1) + (se_b**4) / (len(sample_b) - 1)
    )
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    ci_low = diff - t_crit * se_diff
    ci_high = diff + t_crit * se_diff

    return {
        "mean_a": float(mean_a),
        "mean_b": float(mean_b),
        "absolute_lift": float(diff),
        "relative_lift": float(diff / mean_a) if mean_a != 0 else float("nan"),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci_95": (float(ci_low), float(ci_high)),
        "significant": bool(p_value < alpha),
        "alpha": alpha,
        "degrees_of_freedom": float(df),
    }
