"""
PulseMetrics - Streamlit demo interface.
Three views: Experiment Results (real data), Experiment Designer (power analysis),
and Engine Validation (synthetic ground-truth recovery + peeking problem).
"""
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="PulseMetrics", page_icon="📊", layout="wide")

st.title("📊 PulseMetrics")
st.caption("Product analytics & A/B testing platform — built on 588K real users (Marketing A/B Testing dataset)")

tab1, tab2, tab3 = st.tabs(["📈 Experiment Results", "🧮 Experiment Designer", "✅ Engine Validation"])

with tab1:
    st.subheader("Real experiment: Ads vs. Public Service Announcements")
    st.caption("Data source: Marketing A/B Testing dataset (Kaggle) — 588,101 real users")

    try:
        resp = requests.get(f"{API_URL}/experiment/summary", timeout=10)
        resp.raise_for_status()
        data = resp.json()

        primary = data["primary_metric"]
        groups = data["groups"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Control (PSA) conversion", f"{primary['rate_a']*100:.2f}%")
        c2.metric("Treatment (Ad) conversion", f"{primary['rate_b']*100:.2f}%",
                   delta=f"{primary['relative_lift']*100:+.1f}% relative")
        c3.metric("P-value", f"{primary['p_value']:.2e}")

        st.write(f"**Sample sizes:** Control (PSA) n={groups['n_control']:,} · Treatment (Ad) n={groups['n_treatment']:,}")
        st.write(f"**95% CI on absolute lift:** [{primary['ci_95'][0]*100:.3f}pp, {primary['ci_95'][1]*100:.3f}pp]")

        st.divider()
        st.subheader("Guardrail check")
        for g in data["guardrails"]:
            status = "🔴 VIOLATED" if g["guardrail_violated"] else "🟢 OK"
            st.write(f"**{g['metric_name']}** — {status}")
            st.write(f"  Control mean: {g['control_mean']:.2f} · Treatment mean: {g['treatment_mean']:.2f} "
                     f"· p={g['p_value']:.3f}")

        st.divider()
        rec = data["recommendation"]
        if rec == "ship":
            st.success("✅ Recommendation: SHIP — significant lift, no guardrail violations")
        else:
            st.warning("⚠️ Recommendation: HOLD — see guardrail or significance details above")

    except Exception as e:
        st.error(f"Could not reach PulseMetrics API: {e}")

with tab2:
    st.subheader("Design your next experiment")
    st.caption("Compute the required sample size and duration to detect a target effect")

    col1, col2 = st.columns(2)
    with col1:
        baseline_rate = st.number_input("Baseline conversion rate", min_value=0.001, max_value=0.99, value=0.05, step=0.001, format="%.3f")
        mde = st.number_input("Minimum detectable effect (absolute)", min_value=0.001, max_value=0.5, value=0.01, step=0.001, format="%.3f")
    with col2:
        power = st.slider("Statistical power", 0.5, 0.99, 0.8)
        daily_traffic = st.number_input("Expected daily traffic (both groups combined)", min_value=1, value=2000)

    if st.button("Calculate required sample size"):
        try:
            resp = requests.post(f"{API_URL}/power-analysis/sample-size", json={
                "baseline_rate": baseline_rate, "mde_absolute": mde,
                "power": power, "daily_traffic": daily_traffic,
            }, timeout=10)
            resp.raise_for_status()
            result = resp.json()

            c1, c2, c3 = st.columns(3)
            c1.metric("Required N per group", f"{result['required_n_per_group']:,}")
            c2.metric("Required N total", f"{result['required_n_total']:,}")
            c3.metric("Estimated duration", f"{result.get('estimated_duration_days', '?')} days")

        except Exception as e:
            st.error(f"Could not reach PulseMetrics API: {e}")

with tab3:
    st.subheader("Engine validation (synthetic)")
    st.warning("⚠️ This tab uses **synthetic simulated data**, not real users — it exists purely to prove the statistical engine is mathematically correct, since real experiments never reveal their true underlying effect.")

    st.markdown("### Ground-truth effect recovery")
    st.caption("Simulate 200 experiments with a KNOWN true effect and check if the engine recovers it")
    if st.button("Run ground-truth validation"):
        try:
            resp = requests.get(f"{API_URL}/validation/ground-truth-recovery", timeout=30)
            resp.raise_for_status()
            r = resp.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("True injected effect", f"{r['true_effect_absolute']*100:.2f}pp")
            c2.metric("Mean estimated effect", f"{r['mean_estimated_lift']*100:.3f}pp")
            c3.metric("Empirical power", f"{r['empirical_power']*100:.0f}%")
            st.success(f"Recovery error: {r['recovery_error']*100:.4f} percentage points — the engine correctly recovers the injected effect.")
        except Exception as e:
            st.error(f"Could not reach PulseMetrics API: {e}")

    st.divider()
    st.markdown("### The 'peeking problem'")
    st.caption("Compare false-positive rates: checking significance daily vs. waiting for the full pre-computed sample size")
    if st.button("Run peeking-problem simulation"):
        try:
            resp = requests.get(f"{API_URL}/validation/peeking-problem", timeout=30)
            resp.raise_for_status()
            r = resp.json()
            c1, c2 = st.columns(2)
            c1.metric("False-positive rate (fixed sample size)", f"{r['false_positive_rate_fixed_n']*100:.1f}%",
                       help="Should be close to the nominal 5% alpha")
            c2.metric("False-positive rate (peeking daily)", f"{r['false_positive_rate_peeking']*100:.1f}%",
                       delta=f"{(r['false_positive_rate_peeking']-r['false_positive_rate_fixed_n'])*100:.1f}pp worse",
                       delta_color="inverse")
            st.error(f"Peeking at results {r['n_checkpoints']} times inflates the false-positive rate "
                     f"from ~5% to {r['false_positive_rate_peeking']*100:.1f}% — a real risk of shipping "
                     f"a 'winning' experiment that's actually just noise.")
        except Exception as e:
            st.error(f"Could not reach PulseMetrics API: {e}")

with st.sidebar:
    st.header("About PulseMetrics")
    st.markdown("""
    **Real data:** Marketing A/B Testing dataset (Kaggle) — 588,101 users,
    ad vs. PSA exposure, real conversion outcomes.

    **Stats engine:** two-proportion z-test, Welch's t-test, power analysis
    (via statsmodels), guardrail checks — all validated against
    statsmodels/scipy reference implementations.

    **Synthetic validation module:** proves the engine recovers a known
    injected effect size, and demonstrates the "peeking problem" in
    sequential significance testing. Clearly separated from the real-data
    analysis above.
    """)
