"""
Guardrail metrics module.
A primary metric win (e.g. conversion) is not sufficient to ship an experiment
if it comes at the cost of a guardrail metric getting worse (e.g. latency,
refund rate, ad load / annoyance).

This module runs the same statistical rigor (Welch's t-test) on one or more
guardrail metrics and flags any that moved in the wrong direction significantly.
"""
from stats_engine.significance_tests import welch_t_test


def check_guardrail(control_values, treatment_values, metric_name, higher_is_worse=True, alpha=0.05):
    """
    control_values, treatment_values: arrays of the guardrail metric per user/session
    higher_is_worse: True if an increase in this metric is bad (e.g. latency, ad exposure)
                      False if a decrease is bad (e.g. satisfaction score)
    """
    result = welch_t_test(control_values, treatment_values, alpha=alpha)

    if higher_is_worse:
        guardrail_violated = result["significant"] and result["absolute_lift"] > 0
    else:
        guardrail_violated = result["significant"] and result["absolute_lift"] < 0

    return {
        "metric_name": metric_name,
        "control_mean": result["mean_a"],
        "treatment_mean": result["mean_b"],
        "absolute_change": result["absolute_lift"],
        "relative_change": result["relative_lift"],
        "p_value": result["p_value"],
        "significant_change": result["significant"],
        "guardrail_violated": bool(guardrail_violated),
        "higher_is_worse": higher_is_worse,
    }


def run_guardrail_suite(guardrail_specs):
    """
    guardrail_specs: list of dicts, each with keys
      {name, control_values, treatment_values, higher_is_worse}
    Returns a list of guardrail check results plus an overall pass/fail.
    """
    results = [
        check_guardrail(
            spec["control_values"], spec["treatment_values"],
            spec["name"], spec.get("higher_is_worse", True)
        )
        for spec in guardrail_specs
    ]
    any_violated = any(r["guardrail_violated"] for r in results)
    return {"guardrails": results, "any_violated": any_violated}
