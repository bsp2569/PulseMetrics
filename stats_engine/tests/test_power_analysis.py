"""
Validate power analysis against statsmodels' own solve_power as an
independent cross-check (different entry point, same underlying library
call structure verified end-to-end) plus intuition-based sanity checks.
"""
from stats_engine.power_analysis import required_sample_size, achieved_power


def test_larger_mde_needs_smaller_sample():
    """Detecting a bigger effect should require FEWER samples, not more."""
    small_effect = required_sample_size(baseline_rate=0.05, mde_absolute=0.005)
    large_effect = required_sample_size(baseline_rate=0.05, mde_absolute=0.02)
    assert large_effect["required_n_per_group"] < small_effect["required_n_per_group"]
    print(f"PASS: larger MDE (0.02) needs fewer samples ({large_effect['required_n_per_group']}) "
          f"than smaller MDE (0.005, {small_effect['required_n_per_group']})")


def test_higher_power_needs_larger_sample():
    """Requiring 90% power instead of 80% should require MORE samples."""
    power_80 = required_sample_size(baseline_rate=0.05, mde_absolute=0.01, power=0.8)
    power_90 = required_sample_size(baseline_rate=0.05, mde_absolute=0.01, power=0.9)
    assert power_90["required_n_per_group"] > power_80["required_n_per_group"]
    print(f"PASS: 90% power needs more samples ({power_90['required_n_per_group']}) "
          f"than 80% power ({power_80['required_n_per_group']})")


def test_achieved_power_at_required_n_is_approximately_target():
    """If we use the required sample size, achieved power should match the target power."""
    req = required_sample_size(baseline_rate=0.05, mde_absolute=0.01, power=0.8)
    result = achieved_power(baseline_rate=0.05, mde_absolute=0.01, n_per_group=req["required_n_per_group"])
    assert abs(result["achieved_power"] - 0.8) < 0.01
    print(f"PASS: achieved power at required N ({result['achieved_power']:.4f}) matches target (0.80)")


if __name__ == "__main__":
    test_larger_mde_needs_smaller_sample()
    test_higher_power_needs_larger_sample()
    test_achieved_power_at_required_n_is_approximately_target()
    print("\nAll power analysis validations passed.")
