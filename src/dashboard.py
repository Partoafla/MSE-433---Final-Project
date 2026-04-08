"""
Hotel Overbooking Optimizer – Streamlit Dashboard
MSE 433 Individual Project

Run from project root:
    streamlit run src/dashboard.py
"""

import os, sys
# Allow imports from src/ regardless of working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from monte_carlo import simulate_arrivals, find_optimal_overbooking, calculate_expected_profit

# ── Resolve paths relative to this file so the app works from any cwd ──────
_HERE    = os.path.dirname(os.path.abspath(__file__))
_ROOT    = os.path.dirname(_HERE)
SEG_PATH = os.path.join(_ROOT, 'outputs', 'model', 'segment_summary.csv')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Hotel Overbooking Optimizer",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal custom styling ──────────────────────────────────────────────────
st.markdown("""
<style>
    /* Recommendation card: dark-blue gradient with white text */
    .metric-card {
        background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
        color: #ffffff !important;
        padding: 20px 24px; border-radius: 12px; margin-bottom: 8px;
    }
    .metric-card h1 { font-size: 2.8rem; margin: 4px 0; font-weight: 700; color: #ffffff !important; }
    .metric-card p  { margin: 2px 0; font-size: 0.95rem; color: #ffffff !important; }
    .metric-card strong { color: #ffffff !important; }

    /* Risk boxes: light pastel backgrounds with explicit dark text */
    .risk-green {
        background: #e8f5e9; border-left: 4px solid #2e7d32;
        padding: 12px 16px; border-radius: 6px;
        color: #1b5e20 !important;
    }
    .risk-yellow {
        background: #fffde7; border-left: 4px solid #f9a825;
        padding: 12px 16px; border-radius: 6px;
        color: #5f4500 !important;
    }
    .risk-red {
        background: #ffebee; border-left: 4px solid #c62828;
        padding: 12px 16px; border-radius: 6px;
        color: #7f0000 !important;
    }
    .risk-green strong, .risk-yellow strong, .risk-red strong { color: inherit !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER: LOAD SEGMENT DATA (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_segments():
    return pd.read_csv(SEG_PATH)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER: MAP BOOKING MIX → CANCEL PROBABILITY ARRAY
# ══════════════════════════════════════════════════════════════════════════════
def compute_cancel_probs(n_reservations, pct_refundable, pct_business,
                          pct_weekend, pct_short_lead, pct_long_lead,
                          seg_df, seed=42):
    """
    Convert aggregate booking-mix percentages into a per-booking cancel-
    probability array for simulation.

    Strategy (scenario simulator, NOT individual predictions):
      1. Start from the empirical base cancel rate across No-Deposit bookings
         (≈ 26.9% – the majority segment).
      2. Apply additive adjustments from literature and the EDA findings:
           - Refundable deposits  → +0.15 per 100%  (low commitment)
           - Business travelers   → −0.10 per 100%  (corporate commitment)
           - Weekend arrivals     → +0.05 per 100%  (leisure signal)
           - Short lead time      → −0.12 per 100%  (last-minute is firm)
           - Long lead time       → +0.18 per 100%  (plans change over months)
      3. Clip to [0.05, 0.95] for numerical safety.
      4. Sample each booking's probability from N(mean, 0.07) to capture
         within-scenario heterogeneity (some bookings are always riskier).
    """
    # Base rate: No-Deposit segment (covers ~99% of real bookings)
    base = seg_df.loc[
        (seg_df['segment_name'] == 'deposit_type') &
        (seg_df['segment_value'] == 'No Deposit'), 'mean_cancel_prob'
    ].values
    base_rate = float(base[0]) if len(base) else 0.27

    # Additive effects (each slider value is 0-100)
    adjusted = (
        base_rate
        + (pct_refundable / 100) * 0.15
        - (pct_business   / 100) * 0.10
        + (pct_weekend    / 100) * 0.05
        - (pct_short_lead / 100) * 0.12
        + (pct_long_lead  / 100) * 0.18
    )
    adjusted = float(np.clip(adjusted, 0.05, 0.95))

    # Per-booking heterogeneity: N(mean, 0.07) clipped to [0.01, 0.99]
    rng = np.random.default_rng(seed)
    probs = rng.normal(loc=adjusted, scale=0.07, size=n_reservations).clip(0.01, 0.99)

    return probs, adjusted

# ══════════════════════════════════════════════════════════════════════════════
# PRESET SCENARIOS
# ══════════════════════════════════════════════════════════════════════════════
PRESETS = {
    "Custom": dict(
        n_reservations=100, capacity=80, adr=100, penalty=300,
        pct_refundable=40, pct_business=30, pct_weekend=35,
        pct_short_lead=20, pct_long_lead=15,
        n_sims=500, max_ob=25,
    ),
    "High-Risk Weekend": dict(
        n_reservations=100, capacity=80, adr=100, penalty=300,
        pct_refundable=60, pct_business=20, pct_weekend=50,
        pct_short_lead=10, pct_long_lead=30,
        n_sims=500, max_ob=25,
    ),
    "Low-Risk Weekday": dict(
        n_reservations=100, capacity=80, adr=100, penalty=300,
        pct_refundable=20, pct_business=60, pct_weekend=20,
        pct_short_lead=40, pct_long_lead=5,
        n_sims=500, max_ob=25,
    ),
    "Balanced Mix": dict(
        n_reservations=100, capacity=80, adr=100, penalty=300,
        pct_refundable=40, pct_business=30, pct_weekend=35,
        pct_short_lead=25, pct_long_lead=15,
        n_sims=500, max_ob=25,
    ),
}

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🏨 Configuration")

# ── Scenario selector ──
scenario = st.sidebar.selectbox(
    "Quick Scenario",
    options=list(PRESETS.keys()),
    index=0,
    help="Select a preset to reset ALL inputs to standard baseline values.",
)

# When a non-Custom preset is selected (or changes), push all preset values
# into session state so every widget below renders with the correct value.
if scenario != "Custom" and st.session_state.get("_last_scenario") != scenario:
    p = PRESETS[scenario]
    for k, v in p.items():
        st.session_state[f"inp_{k}"] = v
st.session_state["_last_scenario"] = scenario

st.sidebar.markdown("---")
st.sidebar.subheader("🏗 Hotel Configuration")

capacity = st.sidebar.number_input(
    "Room Capacity", min_value=1, max_value=5000, value=80, step=1,
    key="inp_capacity",
)
adr = st.sidebar.number_input(
    "Average Daily Rate (ADR) $", min_value=1, max_value=10000, value=100, step=5,
    key="inp_adr",
)
penalty = st.sidebar.slider(
    "Penalty per Bumped Guest $", min_value=100, max_value=1000,
    value=300, step=50,
    help="Cost of relocating one guest: compensation + hotel voucher + reputation damage.",
    key="inp_penalty",
)

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Current Reservations")

import datetime
n_reservations = st.sidebar.number_input(
    "Number of Reservations on Hand", min_value=1, max_value=10000,
    value=100, step=1, key="inp_n_reservations",
)
arrival_date = st.sidebar.date_input("Arrival Date", value=datetime.date.today())

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Booking Mix Assumptions")
st.sidebar.caption(
    "These sliders describe your booking portfolio's risk profile. "
    "Percentages are independent — they do not need to sum to 100."
)

pct_refundable = st.sidebar.slider(
    "% Refundable Deposits (guests can cancel easily)", 0, 100,
    value=40, step=5, key="inp_pct_refundable",
    help="Bookings where guests can get a refund if they cancel. Higher % raises cancellation risk."
)
pct_business = st.sidebar.slider(
    "% Business Travelers", 0, 100,
    value=30, step=5, key="inp_pct_business",
    help="Work-related trips (more reliable). Higher % lowers cancellation risk."
)
pct_weekend = st.sidebar.slider(
    "% Weekend Arrivals (Friday/Saturday)", 0, 100,
    value=35, step=5, key="inp_pct_weekend",
    help="Leisure travelers arriving for the weekend. Slightly more cancellation-prone."
)
pct_short_lead = st.sidebar.slider(
    "% Booked Last-Minute (within 7 days)", 0, 100,
    value=20, step=5, key="inp_pct_short_lead",
    help="Reservations made less than a week ago (very reliable). Only 8.7% cancel historically."
)
pct_long_lead = st.sidebar.slider(
    "% Booked Far in Advance (6+ months ago)", 0, 100,
    value=15, step=5, key="inp_pct_long_lead",
    help="Reservations made more than 6 months ahead (plans may change). ~40% cancel historically."
)

# ── Input validation ──
errors = []
for label, val in [
    ("Refundable %", pct_refundable), ("Business %", pct_business),
    ("Weekend %", pct_weekend), ("Short lead %", pct_short_lead),
    ("Long lead %", pct_long_lead),
]:
    if not (0 <= val <= 100):
        errors.append(f"{label} must be between 0 and 100.")
if capacity < 1:
    errors.append("Capacity must be at least 1.")
if n_reservations < 1:
    errors.append("Number of reservations must be at least 1.")

for e in errors:
    st.sidebar.error(e)

st.sidebar.markdown("---")
with st.sidebar.expander("⚙️ Advanced Options"):
    n_sims = st.slider(
        "Number of Simulations", min_value=100, max_value=5000,
        value=500, step=100, key="inp_n_sims",
        help=(
            "How many times to run the simulation. Higher = more accurate but slower. "
            "Recommended: 300–500 for quick results, 1000 for high accuracy."
        )
    )
    max_ob = st.slider(
        "Max Overbooking to Test", min_value=0, max_value=50,
        value=25, step=1, key="inp_max_ob",
        help=(
            "Highest overbooking level to consider. The system tests from 0 up to this number. "
            "Recommended: 25–30 to explore the full range of options."
        )
    )

st.sidebar.markdown("---")
run_btn = st.sidebar.button("▶ Calculate Recommendation", type="primary",
                             use_container_width=True, disabled=bool(errors))

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PANEL – HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.title("🏨 Hotel Overbooking Optimizer")
st.caption(
    f"Arrival date: **{arrival_date.strftime('%A, %d %B %Y')}**  ·  "
    f"Scenario: **{scenario}**  ·  "
    f"Capacity: **{capacity} rooms**  ·  "
    f"Reservations: **{n_reservations}**"
)

if not run_btn:
    # ── Welcome / instructions ──────────────────────────────────────────────
    st.info(
        "👈 Configure your hotel parameters in the sidebar, then click "
        "**Calculate Recommendation** to run the Monte Carlo simulation."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("📅 Arrival Date", arrival_date.strftime("%d %b %Y"))
    col2.metric("🏨 Capacity", f"{capacity} rooms")
    col3.metric("📋 Reservations", f"{n_reservations}")

    st.markdown("---")
    st.subheader("💡 Sample Scenarios")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**🔴 High-Risk Weekend**\n- 60% refundable deposits\n- 50% weekend arrivals\n- 30% long lead time\n- → Lower overbooking")
    c2.markdown("**🟢 Low-Risk Weekday**\n- 60% business travelers\n- 40% short lead time\n- 20% weekend arrivals\n- → Higher overbooking")
    c3.markdown("**🟡 Balanced Mix**\n- Typical hotel portfolio\n- Mixed booking channels\n- Moderate risk profile\n- → Moderate overbooking")

    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# CALCULATION (runs when button is clicked)
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Running Monte Carlo simulation…"):
    seg_df = load_segments()
    
    # 1. Simulate arrivals from the user's current n_reservations bookings
    cancel_probs, mean_cancel_rate = compute_cancel_probs(
        n_reservations, pct_refundable, pct_business,
        pct_weekend, pct_short_lead, pct_long_lead, seg_df
    )
    arrivals, arr_stats = simulate_arrivals(cancel_probs, n_sims=n_sims, seed=42)

    # 2. Original optimization: find the overbooking BUFFER (ob) that maximises
    #    E[Profit] = E[Revenue] - E[Penalty], where:
    #      Revenue = min(arrivals, capacity) × adr
    #      Penalty = max(0, arrivals - (capacity + ob)) × penalty_cost
    #    ob=0 means bump anyone above capacity; ob>0 means you can absorb ob
    #    extra arrivals before bumping starts.  For high-cancel scenarios where
    #    arrivals rarely exceed capacity, ob=0 is already optimal.
    results_df, opt_level, opt_profit = find_optimal_overbooking(
        cancel_probs, capacity, adr, penalty,
        max_overbooking=max_ob, n_sims=n_sims, seed=42
    )

    # Build opt_curve_df for the profit chart (same shape as before)
    opt_curve_df = results_df.rename(columns={'overbooking_level': 'additional'})[
        ['additional', 'mean_profit', 'pct_oversell']
    ]

    # 3. Profit results at baseline (ob=0) and recommended level
    base_res = calculate_expected_profit(arrivals, capacity, 0, adr, penalty)
    opt_res  = calculate_expected_profit(arrivals, capacity, opt_level, adr, penalty)

    profit_gain     = opt_profit - base_res['mean_profit']
    profit_gain_pct = profit_gain / max(base_res['mean_profit'], 1) * 100
    oversell_risk   = opt_res['pct_oversell']

    # opt_additional: additional bookings to ACCEPT beyond current reservations.
    # When expected arrivals already exceed capacity, the hotel is already
    # overselling — recommending more bookings would only make things worse.
    # In that case we always recommend 0 additional, regardless of the OB buffer.
    already_overselling = arr_stats['mean'] > capacity
    opt_additional = 0 if already_overselling else opt_level
    opt_total_res  = n_reservations

    # For profit display: use ob=0 (no extra buffer) when overselling so the
    # card honestly shows the current negative-profit situation.
    if already_overselling:
        opt_res = base_res
    oversell_risk = opt_res['pct_oversell']
    profit_gain   = opt_res['mean_profit'] - base_res['mean_profit']
    profit_gain_pct = profit_gain / max(abs(base_res['mean_profit']), 1) * 100

    # ========== NEW CODE ==========
    # Recalculate arrivals for TARGET bookings (current + recommended additional)
    target_total_bookings = n_reservations + opt_additional
    target_cancel_probs, _ = compute_cancel_probs(
        target_total_bookings, pct_refundable, pct_business,
        pct_weekend, pct_short_lead, pct_long_lead, seg_df, seed=42
    )
    target_arrivals, target_arr_stats = simulate_arrivals(
        target_cancel_probs, n_sims=n_sims, seed=42
    )
    target_opt_res = calculate_expected_profit(target_arrivals, capacity, opt_level, adr, penalty)
    # ========== END NEW CODE ==========

# ── Risk level classification ──────────────────────────────────────────────
if oversell_risk < 5:
    risk_class, risk_emoji, risk_label = "risk-green",  "🟢", "LOW RISK"
elif oversell_risk < 15:
    risk_class, risk_emoji, risk_label = "risk-yellow", "🟡", "MEDIUM RISK"
else:
    risk_class, risk_emoji, risk_label = "risk-red",    "🔴", "HIGH RISK"
# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 – RECOMMENDATION CARD
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")

col_rec, col_metrics = st.columns([1, 2])

with col_rec:
    target_total = n_reservations + opt_additional

    exp_arrivals = int(round(target_arr_stats['mean']))
    occupancy_pct = round((target_arr_stats['mean'] / capacity) * 100, 1)
    cancel_pct    = round(mean_cancel_rate * 100, 0)

    if already_overselling:
        excess = exp_arrivals - capacity
        insight = (
            f"⚠️ Current bookings will result in overselling. "
            f"Expected arrivals (~{exp_arrivals}) exceed capacity ({capacity}) "
            f"by {excess} guest{'s' if excess != 1 else ''}. "
            f"This will incur significant penalties. "
            f"Optimal strategy: Do not accept additional bookings."
        )
    elif opt_additional == 0:
        insight = (
            f"💡 Your {n_reservations} bookings will result in ~{exp_arrivals} arrivals "
            f"due to {cancel_pct:.0f}% cancellations. "
            f"Expected occupancy: {occupancy_pct}% ({exp_arrivals}/{capacity} rooms). "
            f"You already have sufficient bookings — accepting more would not "
            f"improve profit given the high cancellation risk."
        )
    else:
        insight = (
            f"💡 Your {target_total} bookings ({n_reservations} current + {opt_additional} additional) will result in ~{exp_arrivals} arrivals "
            f"due to {cancel_pct:.0f}% cancellations. "
            f"Expected occupancy: {occupancy_pct}% ({exp_arrivals}/{capacity} rooms). "
            f"This helps fill unused rooms while keeping oversell risk at {oversell_risk:.1f}%."
        )

    st.markdown(f"""
    <div class="metric-card">
        <p style="font-size:0.85rem; letter-spacing:0.05em">📊 RECOMMENDATION</p>
        <table style="width:100%; border-collapse:collapse; margin:10px 0;">
            <tr>
                <td style="color:#ffffff; padding:4px 0; font-size:0.95rem;">Current Reservations</td>
                <td style="color:#ffffff; text-align:right; font-size:1.1rem; font-weight:600;">{n_reservations}</td>
            </tr>
            <tr>
                <td style="color:#ffffff; padding:4px 0; font-size:0.95rem;">Recommended Additional</td>
                <td style="color:#ffffff; text-align:right; font-size:1.4rem; font-weight:700;">+{opt_additional} rooms</td>
            </tr>
            <tr style="border-top:1px solid rgba(255,255,255,0.4);">
                <td style="color:#ffffff; padding:6px 0 4px; font-size:0.95rem;">Target Total Bookings</td>
                <td style="color:#ffffff; text-align:right; font-size:1.4rem; font-weight:700;">{target_total}</td>
            </tr>
        </table>
        <p style="color:#ffffff; margin:6px 0 2px;">Expected arrivals: <strong>{target_arr_stats['mean']:.0f} ± {target_arr_stats['std']:.1f}</strong> guests</p>
        <p style="color:#ffffff; margin:2px 0;">Expected profit: <strong>${target_opt_res['mean_profit']:,.0f}</strong></p>
    </div>
    <div class="{risk_class}" style="margin-top:8px">
        <strong>{risk_emoji} {risk_label}</strong> &nbsp;·&nbsp; Oversell probability: <strong>{oversell_risk:.1f}%</strong><br>
        <span style="font-size:0.9rem; margin-top:6px; display:block;">{insight}</span>
    </div>
    """, unsafe_allow_html=True)

with col_metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean Cancel Rate",  f"{mean_cancel_rate*100:.1f}%",
              help="Adjusted from historical data based on your booking mix.")
    m2.metric("Expected Arrivals", f"{target_arr_stats['mean']:.0f}",
              delta=f"±{target_arr_stats['std']:.1f} SD")
    m3.metric("90% CI",            f"{target_arr_stats['p5']:.0f}–{target_arr_stats['p95']:.0f}")
    m4.metric("Occupancy Rate",    f"{(target_arr_stats['mean']/capacity)*100:.1f}%")

    st.markdown("&nbsp;")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("ADR",                  f"${adr}")
    m6.metric("Penalty/Guest",        f"${penalty}")
    m7.metric("Current Reservations", f"{n_reservations}")
    m8.metric("OB Buffer",            f"+{opt_additional} rooms",
              delta="no extra buffer needed" if opt_additional == 0 else f"absorb up to {capacity+opt_additional} arrivals")
# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 – VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("📈 Simulation Results")

tab_dist, tab_profit = st.tabs(["Arrival Distribution", "Profit vs Overbooking"])

# ── Tab 1: Arrival Distribution ────────────────────────────────────────────
with tab_dist:
    fig_dist = go.Figure()

    # Histogram
    fig_dist.add_trace(go.Histogram(
        x=arrivals, nbinsx=35,
        marker_color="steelblue", opacity=0.75,
        name="Simulated arrivals",
    ))

    # CI shading (approximate with rectangle shapes)
    fig_dist.add_vrect(
        x0=arr_stats['p5'], x1=arr_stats['p95'],
        fillcolor="steelblue", opacity=0.08,
        layer="below", line_width=0,
        annotation_text="90% CI", annotation_position="top left",
    )

    # Capacity line
    fig_dist.add_vline(
        x=capacity, line_color="red", line_dash="dash", line_width=2.5,
        annotation_text=f"Capacity ({capacity})",
        annotation_position="top right",
        annotation_font_color="red",
    )

    # Capacity + OB line
    if opt_level > 0:
        fig_dist.add_vline(
            x=capacity + opt_level, line_color="green", line_dash="solid", line_width=2.5,
            annotation_text=f"Cap + OB ({capacity + opt_level})",
            annotation_position="top left",
            annotation_font_color="green",
        )

    # Mean line
    fig_dist.add_vline(
        x=arr_stats['mean'], line_color="navy", line_dash="dot", line_width=2,
        annotation_text=f"Mean ({arr_stats['mean']:.0f})",
        annotation_position="bottom right",
        annotation_font_color="navy",
    )

    fig_dist.update_layout(
        title=dict(text="Monte Carlo Arrival Distribution", font_size=16,
                   font_color="#1f1f1f"),
        xaxis_title="Number of Guest Arrivals",
        yaxis_title=f"Frequency (out of {n_sims:,} simulations)",
        font=dict(color="#1f1f1f", size=12),
        showlegend=False,
        height=420,
        margin=dict(l=50, r=30, t=50, b=50),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig_dist.update_xaxes(showgrid=True, gridcolor="#eee",
                           title_font_color="#1f1f1f", tickfont_color="#1f1f1f")
    fig_dist.update_yaxes(showgrid=True, gridcolor="#eee",
                           title_font_color="#1f1f1f", tickfont_color="#1f1f1f")

    st.plotly_chart(fig_dist, use_container_width=True)

    p_exceed_cap = (arrivals > capacity).mean() * 100
    p_exceed_ob  = (arrivals > capacity + opt_level).mean() * 100
    st.caption(
        f"P(arrivals > {capacity}) = **{p_exceed_cap:.1f}%**  ·  "
        f"P(arrivals > {capacity + opt_level}) = **{p_exceed_ob:.1f}%**  ·  "
        f"Range: [{arrivals.min():.0f}, {arrivals.max():.0f}]"
    )

# ── Tab 2: Profit vs Overbooking ───────────────────────────────────────────
with tab_profit:
    fig_profit = make_subplots(specs=[[{"secondary_y": True}]])

    # Profit line
    fig_profit.add_trace(
        go.Scatter(
            x=opt_curve_df['additional'],
            y=opt_curve_df['mean_profit'],
            mode='lines+markers',
            marker=dict(size=6, color='steelblue'),
            line=dict(color='steelblue', width=2.5),
            name="Expected Profit ($)",
        ),
        secondary_y=False,
    )

    # Oversell risk line
    fig_profit.add_trace(
        go.Scatter(
            x=opt_curve_df['additional'],
            y=opt_curve_df['pct_oversell'],
            mode='lines+markers',
            marker=dict(size=5, color='#e74c3c', symbol='square'),
            line=dict(color='#e74c3c', width=2, dash='dot'),
            name="Oversell Risk (%)",
        ),
        secondary_y=True,
    )

    # Optimal star
    opt_profit_star = opt_curve_df.loc[opt_curve_df['additional']==opt_additional, 'mean_profit'].values[0]
    fig_profit.add_trace(
        go.Scatter(
            x=[opt_additional], y=[opt_profit_star],
            mode='markers',
            marker=dict(size=16, color='gold', symbol='star',
                        line=dict(color='darkorange', width=2)),
            name=f"Optimal (+{opt_additional} more)",
        ),
        secondary_y=False,
    )

    # Baseline reference (strict capacity, no buffer)
    fig_profit.add_hline(
        y=base_res['mean_profit'], line_dash='dash', line_color='gray',
        annotation_text="Strict capacity (no buffer)", annotation_position="bottom right",
        secondary_y=False,
    )

    fig_profit.update_layout(
        title=dict(text="Expected Profit & Oversell Risk by Overbooking Buffer Size",
                   font_size=16, font_color="#1f1f1f"),
        xaxis_title="Overbooking buffer (extra arrivals absorbed before bumping)",
        font=dict(color="#1f1f1f", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color="#1f1f1f")),
        height=420,
        margin=dict(l=50, r=60, t=60, b=50),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig_profit.update_yaxes(title_text="Expected Profit ($)", secondary_y=False,
                             gridcolor="#eee", title_font_color="#1f1f1f",
                             tickfont_color="#1f1f1f")
    fig_profit.update_yaxes(title_text="Oversell Risk (%)", secondary_y=True,
                             range=[0, max(results_df['pct_oversell'].max() * 1.2, 10)],
                             title_font_color="#c0392b", tickfont_color="#c0392b")
    fig_profit.update_xaxes(showgrid=True, gridcolor="#eee",
                             title_font_color="#1f1f1f", tickfont_color="#1f1f1f")

    st.plotly_chart(fig_profit, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TASK 6 – STRATEGY COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("📊 Strategy Comparison")
st.caption(
    f"Each strategy represents accepting a **different total number of bookings**. "
    f"More bookings → more expected arrivals → higher revenue, but also higher oversell risk. "
    f"Simulated using the same cancellation rates as your booking mix."
)

# Each strategy accepts a different TOTAL number of bookings (n_reservations + additional).
# For each total booking count we re-simulate arrivals from that many bookings,
# then compute profit at strict capacity (ob=0) — any arrivals above capacity get bumped.
strategies = [
    ("No Additional OB",                     0),
    ("Conservative (+5)",                    5),
    (f"⭐ Recommended (+{opt_additional})",  opt_additional),
    ("Aggressive (+20)",                     20),
]

rows = []
base_profit_tbl = None
for label, additional in strategies:
    total_res = n_reservations + additional
    c_probs_strat, _ = compute_cancel_probs(
        total_res, pct_refundable, pct_business,
        pct_weekend, pct_short_lead, pct_long_lead,
        seg_df, seed=42,
    )
    arr_strat, stats_strat = simulate_arrivals(c_probs_strat, n_sims=n_sims, seed=42)
    # Calculate profit with this strategy's overbooking buffer
    r = calculate_expected_profit(arr_strat, capacity, additional, adr, penalty)  # ← FIXED!

    if base_profit_tbl is None:
        base_profit_tbl = r['mean_profit']

    vs_baseline = (
        "—" if additional == 0
        else f"+${r['mean_profit'] - base_profit_tbl:,.0f}"
        if r['mean_profit'] >= base_profit_tbl
        else f"-${base_profit_tbl - r['mean_profit']:,.0f}"
    )

    rows.append({
        "Strategy":         label,
        "Total Res.":       total_res,
        "Exp. Arrivals":    f"{stats_strat['mean']:.0f} ± {stats_strat['std']:.1f}",
        "Exp. Profit":      f"${r['mean_profit']:,.0f}",
        "vs Baseline":      vs_baseline,
        "Oversell Risk":    f"{r['pct_oversell']:.1f}%",
        "Avg Bumped":       f"{r['mean_bumped']:.2f}",
        "Occupancy":        f"{r['occupancy_rate']:.1f}%",
    })

tbl = pd.DataFrame(rows)

def style_table(row):
    if "Recommended" in row["Strategy"]:
        return ["background-color: #bbdefb; color: #0d47a1; font-weight: bold"] * len(row)
    return ["background-color: #37474f; color: #eceff1"] * len(row)

st.dataframe(
    tbl.style.apply(style_table, axis=1),
    use_container_width=True, hide_index=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# TASK 7 – METHODOLOGY EXPLAINER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
with st.expander("🔍 How This Works — Methodology"):
    st.markdown(f"""
**Step 1 — Probability Estimation**

Your booking mix inputs are mapped to cancellation probabilities using patterns
from **86,638 historical bookings** (Hotel Booking Demand dataset, 2015–2017).

Starting from the empirical base cancel rate (≈ 26.9% for standard bookings),
adjustments are applied:

| Factor | Direction | Effect |
|---|---|---|
| Refundable/no-deposit | Increases cancel risk | +15% per 100% of mix |
| Business travelers | Decreases cancel risk | −10% per 100% of mix |
| Weekend arrivals | Slightly increases | +5% per 100% of mix |
| Short lead time (0–7d) | Decreases cancel risk | −12% per 100% of mix |
| Long lead time (181+d) | Increases cancel risk | +18% per 100% of mix |

**Estimated cancel rate for this scenario: {mean_cancel_rate*100:.1f}%**

Each of the {n_reservations} bookings is then assigned an individual probability
drawn from N({mean_cancel_rate*100:.1f}%, 7%) to reflect natural within-portfolio variation.

---

**Step 2 — Monte Carlo Simulation**

For each of the **{n_sims:,}** simulation runs:
```
for each booking i:
    u ~ Uniform(0, 1)
    shows_up = (u > cancel_prob_i)    # Bernoulli trial
total_arrivals = sum(shows_up)
```

This produces a **complete distribution** of possible arrival counts — not just a
point estimate — capturing the uncertainty a revenue manager actually faces.

---

**Step 3 — Expected Value Optimization**

For each overbooking level *k* ∈ [0, {max_ob}]:
```
Revenue = min(arrivals, capacity) × ADR
Bumped  = max(0, arrivals − (capacity + k))
Penalty = Bumped × penalty_cost
Profit  = Revenue − Penalty
```
Expected profit = mean profit across all {n_sims:,} simulations.

**Optimal additional bookings = argmax(Expected Profit) = +{opt_additional}**

---

**Why Monte Carlo beats simple expected value**

A naive calculation uses E[arrivals] = {arr_stats['mean']:.0f}
and ignores variance (σ = {arr_stats['std']:.1f}). Monte Carlo captures the full
distribution, letting you reason about **risk** (P(oversell)) separately from
**return** (expected profit).
""")

# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.caption(
    "MSE 433 Individual Project  ·  Hotel Overbooking Optimizer  ·  "
    "Based on 86,638 bookings from the Hotel Booking Demand dataset  ·  "
    f"Simulation seed: 42  ·  {n_sims:,} Monte Carlo runs"
)
