"""
Validate our significance test implementations against statsmodels'
reference implementations. This is the ground-truth validation story:
we don't just trust our math, we prove it matches an established library.
"""
import numpy as np
from statsmodels.stats.proportion import proportions_ztest
from stats_engine.significance_tests import two_proportion_z_test, welch_t_test


def test_two_proportion_z_test_matches_statsmodels():
    conv_a, n_a = 250, 5000
    conv_b, n_b = 300, 5000

    ours = two_proportion_z_test(conv_a, n_a, conv_b, n_b)

    z_stat_ref, p_value_ref = proportions_ztest(
        count=[conv_b, conv_a], nobs=[n_b, n_a]
    )

    assert abs(ours["z_stat"] - z_stat_ref) < 1e-6, f"{ours['z_stat']} vs {z_stat_ref}"
    assert abs(ours["p_value"] - p_value_ref) < 1e-6, f"{ours['p_value']} vs {p_value_ref}"
    print(f"PASS: two_proportion_z_test matches statsmodels (z={z_stat_ref:.4f}, p={p_value_ref:.4f})")


def test_welch_t_test_matches_scipy():
    from scipy import stats as scipy_stats
    rng = np.random.default_rng(42)
    sample_a = rng.normal(50, 10, 500)
    sample_b = rng.normal(52, 10, 500)

    ours = welch_t_test(sample_a, sample_b)
    t_ref, p_ref = scipy_stats.ttest_ind(sample_b, sample_a, equal_var=False)

    assert abs(ours["t_stat"] - t_ref) < 1e-6, f"{ours['t_stat']} vs {t_ref}"
    assert abs(ours["p_value"] - p_ref) < 1e-6, f"{ours['p_value']} vs {p_ref}"
    print(f"PASS: welch_t_test matches scipy.stats (t={t_ref:.4f}, p={p_ref:.4f})")


def test_known_significant_case():
    """Sanity check: a huge, obvious effect should be flagged significant."""
    result = two_proportion_z_test(conversions_a=100, n_a=10000, conversions_b=500, n_b=10000)
    assert bool(result["significant"]) is True
    assert result["relative_lift"] > 3  # 5% vs 1% is a massive relative lift
    print(f"PASS: obvious effect correctly flagged significant (p={result['p_value']:.2e})")


def test_known_null_case():
    """Sanity check: identical conversion rates should NOT be flagged significant."""
    result = two_proportion_z_test(conversions_a=250, n_a=5000, conversions_b=250, n_b=5000)
    assert bool(result["significant"]) is False
    assert abs(result["absolute_lift"]) < 1e-9
    print(f"PASS: null effect correctly not flagged significant (p={result['p_value']:.4f})")


if __name__ == "__main__":
    test_two_proportion_z_test_matches_statsmodels()
    test_welch_t_test_matches_scipy()
    test_known_significant_case()
    test_known_null_case()
    print("\nAll significance test validations passed.")
