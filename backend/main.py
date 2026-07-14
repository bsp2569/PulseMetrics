"""
PulseMetrics API - FastAPI backend serving experiment analysis, power analysis,
and guardrail checks. Built on the real Marketing A/B Testing dataset (588K users)
plus a synthetic validation module (clearly labeled) for ground-truth recovery
and the peeking-problem demonstration.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stats_engine.significance_tests import two_proportion_z_test, welch_t_test
from stats_engine.power_analysis import required_sample_size, achieved_power, estimate_duration_days
from stats_engine.guardrails import check_guardrail
from simulator.ground_truth_validation import validate_effect_recovery, demonstrate_peeking_problem

app = FastAPI(title="PulseMetrics API", description="Product analytics & A/B testing platform")

DATA_PATH = "data/raw/marketing_AB.csv"
_df = pd.read_csv(DATA_PATH, index_col=0)


class PowerAnalysisRequest(BaseModel):
    baseline_rate: float
    mde_absolute: float
    alpha: float = 0.05
    power: float = 0.8
    daily_traffic: Optional[int] = None


class GuardrailRequest(BaseModel):
    metric_name: str
    higher_is_worse: bool = True


@app.get("/")
def root():
    return {"status": "ok", "service": "PulseMetrics API"}


@app.get("/experiment/summary")
def experiment_summary():
    """Real-data analysis: primary conversion metric + guardrail on the Marketing A/B dataset."""
    control = _df[_df["test group"] == "psa"]
    treatment = _df[_df["test group"] == "ad"]

    primary = two_proportion_z_test(
        control["converted"].sum(), len(control),
        treatment["converted"].sum(), len(treatment),
    )
    guardrail = check_guardrail(
        control["total ads"].values, treatment["total ads"].values,
        metric_name="total_ads_shown", higher_is_worse=True,
    )

    return {
        "data_source": "Real data: Marketing A/B Testing dataset (Kaggle, 588,101 users)",
        "groups": {"control": "psa", "treatment": "ad",
                   "n_control": int(len(control)), "n_treatment": int(len(treatment))},
        "primary_metric": {"name": "conversion_rate", **primary},
        "guardrails": [guardrail],
        "recommendation": "ship" if primary["significant"] and not guardrail["guardrail_violated"] else "hold",
    }


@app.post("/power-analysis/sample-size")
def sample_size(req: PowerAnalysisRequest):
    result = required_sample_size(req.baseline_rate, req.mde_absolute, req.alpha, req.power)
    if req.daily_traffic:
        result["estimated_duration_days"] = estimate_duration_days(result["required_n_total"], req.daily_traffic)
    return result


@app.get("/power-analysis/achieved-power")
def achieved_power_endpoint(baseline_rate: float, mde_absolute: float, n_per_group: int, alpha: float = 0.05):
    return achieved_power(baseline_rate, mde_absolute, n_per_group, alpha)


@app.get("/validation/ground-truth-recovery")
def ground_truth_recovery(baseline_rate: float = 0.05, true_effect_absolute: float = 0.015,
                            n_per_group: int = 4000, n_simulations: int = 200):
    """SYNTHETIC validation: proves the engine recovers a known injected effect size."""
    result = validate_effect_recovery(baseline_rate, true_effect_absolute, n_per_group, n_simulations)
    result["_note"] = "This endpoint uses SYNTHETIC simulated data to validate engine correctness, not real user data."
    return result


@app.get("/validation/peeking-problem")
def peeking_problem(n_simulations: int = 500):
    """SYNTHETIC validation: demonstrates false-positive inflation from repeated significance checking."""
    result = demonstrate_peeking_problem(n_simulations=n_simulations)
    result["_note"] = "This endpoint uses SYNTHETIC simulated null experiments to demonstrate the peeking problem, not real user data."
    return result
