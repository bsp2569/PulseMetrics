"""
SYNTHETIC MODULE — clearly separated from the real-data analysis above.

Purpose: prove the significance-testing engine actually works by
simulating an experiment with a KNOWN true effect size, then confirming
the engine recovers it. This is not possible with real data (we never
know the true effect in the real world) -- it's a controlled validation
exercise, and is disclosed as such throughout the README/UI.

Also demonstrates the "peeking problem": checking for significance every
day instead of waiting for the pre-computed sample size inflates the
false-positive rate well above the nominal alpha (5%).
"""
import numpy as np
from stats_engine.significance_tests import two_proportion_z_test

rng = np.random.default_rng(42)


def simulate_experiment(baseline_rate, true_effect_absolute, n_per_group):
    """Simulate one A/B test with a known true effect size."""
    control = rng.binomial(1, baseline_rate, n_per_group)
    treatment = rng.binomial(1, baseline_rate + true_effect_absolute, n_per_group)
    return control, treatment


def validate_effect_recovery(baseline_rate=0.05, true_effect_absolute=0.015,
                              n_per_group=4000, n_simulations=200, alpha=0.05):
    """
    Run many simulated experiments with a KNOWN true effect and check:
    1. What fraction of experiments correctly detect significance (empirical power)
    2. How close the average estimated lift is to the true injected effect
    """
    detected = 0
    estimated_lifts = []

    for _ in range(n_simulations):
        control, treatment = simulate_experiment(baseline_rate, true_effect_absolute, n_per_group)
        result = two_proportion_z_test(control.sum(), len(control), treatment.sum(), len(treatment))
        if result["significant"]:
            detected += 1
        estimated_lifts.append(result["absolute_lift"])

    empirical_power = detected / n_simulations
    mean_estimated_lift = np.mean(estimated_lifts)

    return {
        "true_effect_absolute": true_effect_absolute,
        "mean_estimated_lift": mean_estimated_lift,
        "recovery_error": abs(mean_estimated_lift - true_effect_absolute),
        "empirical_power": empirical_power,
        "n_simulations": n_simulations,
        "n_per_group": n_per_group,
    }


def demonstrate_peeking_problem(baseline_rate=0.05, n_per_group_final=4000,
                                 check_every_n=200, n_simulations=500, alpha=0.05):
    """
    Simulate NULL experiments (true effect = 0) and check significance
    every `check_every_n` users added, stopping and declaring a "win" the
    moment p < alpha is seen. Compare the resulting false-positive rate
    against the nominal alpha (should be much higher than 5% if peeking).
    """
    false_positives_peeking = 0
    false_positives_fixed_n = 0

    for _ in range(n_simulations):
        control_full = rng.binomial(1, baseline_rate, n_per_group_final)
        treatment_full = rng.binomial(1, baseline_rate, n_per_group_final)  # true effect = 0 (null)

        # --- Peeking: check at every checkpoint, stop early on first significant result ---
        peeked_significant = False
        for checkpoint in range(check_every_n, n_per_group_final + 1, check_every_n):
            c = control_full[:checkpoint]
            t = treatment_full[:checkpoint]
            result = two_proportion_z_test(c.sum(), len(c), t.sum(), len(t), alpha=alpha)
            if result["significant"]:
                peeked_significant = True
                break
        if peeked_significant:
            false_positives_peeking += 1

        # --- Fixed sample size: check ONCE at the end ---
        result_fixed = two_proportion_z_test(
            control_full.sum(), n_per_group_final, treatment_full.sum(), n_per_group_final, alpha=alpha
        )
        if result_fixed["significant"]:
            false_positives_fixed_n += 1

    return {
        "nominal_alpha": alpha,
        "false_positive_rate_peeking": false_positives_peeking / n_simulations,
        "false_positive_rate_fixed_n": false_positives_fixed_n / n_simulations,
        "n_simulations": n_simulations,
        "n_checkpoints": n_per_group_final // check_every_n,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("GROUND-TRUTH RECOVERY VALIDATION (synthetic, known effect)")
    print("=" * 70)
    recovery = validate_effect_recovery(
        baseline_rate=0.05, true_effect_absolute=0.015, n_per_group=4000, n_simulations=200
    )
    for k, v in recovery.items():
        print(f"  {k}: {v}")

    print()
    print("=" * 70)
    print("THE PEEKING PROBLEM (synthetic, true effect = 0 / null)")
    print("=" * 70)
    peeking = demonstrate_peeking_problem(n_simulations=500)
    for k, v in peeking.items():
        print(f"  {k}: {v}")
