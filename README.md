# PulseMetrics — Product Analytics & A/B Testing Platform

A statistically rigorous experimentation platform combining real-data A/B
test analysis with a synthetic validation layer that proves the underlying
statistical engine is mathematically correct.

## Data sources (be precise about this — two distinct layers)

1. **Real data**: [Marketing A/B Testing dataset](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing)
   (Kaggle) — 588,101 real users, split into a treatment group who saw ads
   and a control group who saw public service announcements (PSAs), with
   real conversion outcomes and ad-exposure counts. This is a genuine,
   already-completed real-world experiment.

2. **Synthetic validation module** (clearly labeled throughout the code,
   API, and UI): simulated experiments with a *known* true effect size,
   used only to prove the significance-testing and power-analysis engine
   is mathematically correct. This is necessary because real experiments
   never reveal their true underlying effect — you can't validate
   correctness against data where the ground truth is itself unknown.

**These two layers are never mixed.** The real-data analysis and the
synthetic validation are separate API endpoints, separate UI tabs, and
separately labeled in all outputs.

## Real-data finding (headline result)

| Metric | Control (PSA) | Treatment (Ad) | Result |
|---|---|---|---|
| Conversion rate | 1.79% | 2.55% | **+43.1% relative lift**, p = 1.7×10⁻¹³ |
| Ad exposure (guardrail) | 24.76 ads | 24.82 ads | No significant change (p = 0.83) |

**Recommendation: ship.** The treatment shows a highly significant
conversion lift with no guardrail violation on ad-exposure/annoyance.

## Synthetic validation findings

**Ground-truth effect recovery**: 200 simulated experiments with a known
true effect of +1.5 percentage points. The engine's mean estimated effect
was +1.5015pp (recovery error: 0.0015pp) — essentially exact — with 80%
empirical power, matching the target power used in the sample-size
calculation.

**The peeking problem**: simulating 500 *null* experiments (true effect =
0) and checking significance at 20 checkpoints instead of waiting for the
pre-computed sample size:

| Testing approach | False-positive rate |
|---|---|
| Fixed sample size (check once) | 4.6% (≈ nominal 5% alpha) |
| Peeking at 20 checkpoints | **24.4%** |

Peeking inflates the false-positive rate roughly **5x** over the nominal
alpha — a concrete, quantified demonstration of why sequential testing
without correction is dangerous.

## Architecture

```
Marketing A/B Testing CSV (588K real users)
        ↓
stats_engine/
  significance_tests.py   — two-proportion z-test, Welch's t-test
                             (validated against statsmodels/scipy reference impls)
  power_analysis.py        — sample size & power calculations (statsmodels NormalIndPower)
  guardrails.py            — guardrail metric checks using the same significance engine
        ↓
simulator/
  ground_truth_validation.py  — SYNTHETIC: known-effect recovery + peeking-problem demo
        ↓
backend/main.py  (FastAPI)
  /experiment/summary              — real-data analysis
  /power-analysis/sample-size      — experiment designer
  /power-analysis/achieved-power
  /validation/ground-truth-recovery  — SYNTHETIC, clearly labeled
  /validation/peeking-problem         — SYNTHETIC, clearly labeled
        ↓
frontend/app.py  (Streamlit, 3 tabs)
  1. Experiment Results   — real data
  2. Experiment Designer  — power/sample-size calculator
  3. Engine Validation    — synthetic, with an explicit on-screen warning banner
```

## Testing

`stats_engine/tests/` validates every statistical function against an
independent reference implementation (statsmodels' `proportions_ztest`,
scipy's `ttest_ind`), plus intuition-based sanity checks (larger effects
need fewer samples, higher power needs more samples, obvious effects are
flagged significant, null effects are not). Run with:

```bash
python -m stats_engine.tests.test_significance_tests
python -m stats_engine.tests.test_power_analysis
```

## Tech stack

Python, pandas, NumPy, SciPy, statsmodels, FastAPI, Streamlit, requests, pydantic

## Running it locally

```bash
pip install -r requirements.txt

# Run stats engine tests (validates against statsmodels/scipy)
python -m stats_engine.tests.test_significance_tests
python -m stats_engine.tests.test_power_analysis

# Start the API
uvicorn backend.main:app --reload --port 8001

# In a separate terminal, start the demo UI
streamlit run frontend/app.py
```

## Project structure

```
pulsemetrics/
├── data/raw/marketing_AB.csv        # real Instacart-style A/B test data (not committed, see below)
├── stats_engine/
│   ├── significance_tests.py
│   ├── power_analysis.py
│   ├── guardrails.py
│   └── tests/
│       ├── test_significance_tests.py
│       └── test_power_analysis.py
├── simulator/
│   └── ground_truth_validation.py    # SYNTHETIC validation module
├── backend/main.py                     # FastAPI app
├── frontend/app.py                      # Streamlit demo UI
└── requirements.txt
```

## Data note

The raw CSV is not committed (large file, 22MB). Download the
"Marketing A/B Testing" dataset from Kaggle and place it at
`data/raw/marketing_AB.csv` before running the pipeline.
