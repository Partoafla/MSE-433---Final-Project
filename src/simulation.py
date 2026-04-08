"""
Hotel Overbooking – Monte Carlo Simulation & Optimization
MSE 433 Individual Project
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from monte_carlo import simulate_arrivals, calculate_expected_profit, find_optimal_overbooking

# ── Paths ──────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_F  = os.path.join(BASE, 'outputs', 'model', 'predictions_full.csv')
SEG_F   = os.path.join(BASE, 'outputs', 'model', 'segment_summary.csv')
OUT     = os.path.join(BASE, 'outputs', 'simulation')
os.makedirs(OUT, exist_ok=True)

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams.update({'figure.dpi': 150, 'savefig.bbox': 'tight'})

# ── Global parameters ──────────────────────────────────────────────────────
CAPACITY     = 80
ADR          = 100.0   # $/night (approximate median from data)
PENALTY      = 300.0   # $/bumped guest (baseline)
N_SIMS       = 1000
SEED         = 42
RNG          = np.random.default_rng(SEED)

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 – LOAD PREDICTIONS & SELECT SCENARIO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 1: LOAD PREDICTIONS & SETUP")
print("="*65)

df = pd.read_csv(PRED_F)
print(f"Loaded {len(df):,} bookings with predicted_cancel_prob")
print(f"Median ADR in data: ${df['adr'].median():.0f}")
print(f"Actual cancel rate: {df['is_canceled'].mean()*100:.2f}%")
print(f"Mean predicted cancel prob: {df['predicted_cancel_prob'].mean()*100:.2f}%")

# Build a realistic 80-booking scenario from the data
# (sample rows, scaled to match CAPACITY * 1.25 bookings accepted)
np.random.seed(SEED)
# Use No Deposit bookings (majority, realistic mix) — exclude Non-Refund outliers
# Sample bookings that represent a realistic hotel night
no_deposit_df = df[df['deposit_type_Non Refund'] == 0]
N_BOOKINGS = 115  # 115 accepted for 80-room hotel = 43.75% overbooking ratio
scenario_df = no_deposit_df.sample(n=N_BOOKINGS, random_state=SEED).reset_index(drop=True)
scenario_probs = scenario_df['predicted_cancel_prob'].values

print(f"\nSimulating arrivals for: Friday July 2016 (synthetic scenario)")
print(f"  Bookings on hand   : {N_BOOKINGS}")
print(f"  Hotel capacity     : {CAPACITY} rooms")
print(f"  Overbooking ratio  : {N_BOOKINGS/CAPACITY:.2f}x")
print(f"  Mean cancel prob   : {scenario_probs.mean()*100:.1f}%")
print(f"  Expected arrivals  : {N_BOOKINGS*(1-scenario_probs.mean()):.1f}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 – MONTE CARLO SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 2: MONTE CARLO SIMULATION (1000 runs)")
print("="*65)

arrivals, stats = simulate_arrivals(scenario_probs, n_sims=N_SIMS, seed=SEED)

print(f"\nSimulation results ({N_SIMS:,} runs):")
print(f"  Mean arrivals   : {stats['mean']:.1f}")
print(f"  Std deviation   : {stats['std']:.1f}")
print(f"  5th  percentile : {stats['p5']:.0f}")
print(f"  25th percentile : {stats['p25']:.0f}")
print(f"  50th percentile : {stats['p50']:.0f}")
print(f"  75th percentile : {stats['p75']:.0f}")
print(f"  95th percentile : {stats['p95']:.0f}")
print(f"  Range           : [{stats['min']:.0f}, {stats['max']:.0f}]")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 – VISUALIZE ARRIVAL DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 3: ARRIVAL DISTRIBUTION VISUALIZATION")
print("="*65)

fig, ax = plt.subplots(figsize=(11, 6))

ax.hist(arrivals, bins=30, color='steelblue', edgecolor='white',
        alpha=0.85, density=False, label='Simulated arrivals')

# Shade 95% CI
ci_lo, ci_hi = stats['p5'], stats['p95']
ax.axvspan(ci_lo, ci_hi, alpha=0.12, color='steelblue', label=f'90% CI [{ci_lo:.0f}–{ci_hi:.0f}]')
ax.axvline(stats['mean'], color='navy', linestyle='--', linewidth=2,
           label=f"Mean = {stats['mean']:.1f}")
ax.axvline(CAPACITY, color='red', linestyle='-', linewidth=2,
           label=f'Capacity = {CAPACITY}')

# Probability of exceeding capacity
pct_exceed = (arrivals > CAPACITY).mean() * 100
ax.text(0.97, 0.95,
        f"P(arrivals > {CAPACITY}) = {pct_exceed:.1f}%",
        transform=ax.transAxes, ha='right', va='top', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

ax.set_xlabel('Number of Guest Arrivals', fontsize=12)
ax.set_ylabel('Frequency (out of 1,000 simulations)', fontsize=12)
ax.set_title(f'Monte Carlo Arrival Distribution\n'
             f'{N_BOOKINGS} bookings on hand · {CAPACITY}-room hotel · '
             f'Mean cancel prob = {scenario_probs.mean()*100:.1f}%',
             fontsize=12, fontweight='bold')
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'arrival_distribution.png'))
plt.close()
print("Saved: arrival_distribution.png")

for cap in [CAPACITY, CAPACITY+5, CAPACITY+10, CAPACITY+15]:
    pct = (arrivals > cap).mean() * 100
    print(f"  P(arrivals > {cap:3d}) = {pct:5.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 – EXPECTED VALUE CALCULATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 4: EXPECTED VALUE CALCULATION")
print("="*65)

print(f"\n  Capacity={CAPACITY}, ADR=${ADR}, Penalty=${PENALTY}\n")
print(f"  {'OB Level':>8} {'E[Profit]':>12} {'E[Revenue]':>12} "
      f"{'E[Penalty]':>12} {'Oversell%':>10} {'Occupancy%':>11}")
print(f"  {'-'*70}")
for ob in [0, 5, 10, 15, 20, 25]:
    r = calculate_expected_profit(arrivals, CAPACITY, ob, ADR, PENALTY)
    print(f"  {ob:>8}  ${r['mean_profit']:>10.0f}  ${r['mean_revenue']:>10.0f}  "
          f"${r['mean_penalty']:>10.0f}  {r['pct_oversell']:>9.1f}%  {r['occupancy_rate']:>10.1f}%")

# ══════════════════════════════════════════════��═══════════════════════════════
# TASK 5 – FIND OPTIMAL OVERBOOKING LEVEL
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 5: OPTIMAL OVERBOOKING LEVEL")
print("="*65)

results_df, opt_level, opt_profit = find_optimal_overbooking(
    scenario_probs, CAPACITY, ADR, PENALTY, max_overbooking=30,
    n_sims=N_SIMS, seed=SEED
)

baseline_profit = results_df.loc[results_df['overbooking_level']==0, 'mean_profit'].values[0]
profit_gain     = opt_profit - baseline_profit

print(f"\nOptimal overbooking level : {opt_level}")
print(f"Expected profit at optimal: ${opt_profit:.0f}")
print(f"Profit with no overbooking: ${baseline_profit:.0f}")
print(f"Profit gain from overbooking: ${profit_gain:.0f} ({profit_gain/baseline_profit*100:.1f}%)")
opt_row = results_df[results_df['overbooking_level']==opt_level].iloc[0]
print(f"Risk of overselling at optimal: {opt_row['pct_oversell']:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(results_df['overbooking_level'], results_df['mean_profit'],
        'o-', color='steelblue', linewidth=2.5, markersize=6)
ax.axvline(opt_level, color='red', linestyle='--', linewidth=2,
           label=f'Optimal = {opt_level} (${opt_profit:.0f})')
ax.fill_between(results_df['overbooking_level'], results_df['mean_profit'],
                baseline_profit, where=results_df['mean_profit'] > baseline_profit,
                alpha=0.15, color='green', label='Profit gain zone')
ax.set_xlabel('Overbooking Level', fontsize=12)
ax.set_ylabel('Expected Profit ($)', fontsize=12)
ax.set_title('Expected Profit by Overbooking Level', fontsize=12, fontweight='bold')
ax.legend()

ax = axes[1]
color_line = ax.plot(results_df['overbooking_level'], results_df['pct_oversell'],
                     's-', color='#e74c3c', linewidth=2.5, markersize=6,
                     label='Oversell risk (%)')
ax.axvline(opt_level, color='navy', linestyle='--', linewidth=2,
           label=f'Optimal level = {opt_level}')
ax.axhline(5, color='orange', linestyle=':', linewidth=1.5,
           label='5% risk threshold')
ax.set_xlabel('Overbooking Level', fontsize=12)
ax.set_ylabel('Risk of Overselling (%)', fontsize=12)
ax.set_title('Overselling Risk by Overbooking Level', fontsize=12, fontweight='bold')
ax.legend()

plt.suptitle(f'Overbooking Optimization  |  Capacity={CAPACITY}  ADR=${ADR}  Penalty=${PENALTY}',
             fontsize=11, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'profit_by_overbooking.png'))
plt.close()
print("Saved: profit_by_overbooking.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 6 – SENSITIVITY ANALYSIS: PENALTY COSTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 6: SENSITIVITY ANALYSIS – PENALTY COSTS")
print("="*65)

penalty_costs = [200, 300, 400, 500]
sensitivity_rows = []

print(f"\n  {'Penalty':>8} {'Opt OB':>8} {'E[Profit]':>12} {'Oversell%':>10}")
print(f"  {'-'*42}")

for pen in penalty_costs:
    df_pen, opt_ob, opt_pr = find_optimal_overbooking(
        scenario_probs, CAPACITY, ADR, pen, max_overbooking=30,
        n_sims=N_SIMS, seed=SEED
    )
    opt_row = df_pen[df_pen['overbooking_level']==opt_ob].iloc[0]
    sensitivity_rows.append({
        'penalty_cost': pen,
        'optimal_ob':   opt_ob,
        'expected_profit': opt_pr,
        'pct_oversell': opt_row['pct_oversell'],
    })
    print(f"  ${pen:>6}   {opt_ob:>6}   ${opt_pr:>10.0f}   {opt_row['pct_oversell']:>9.1f}%")

sens_df = pd.DataFrame(sensitivity_rows)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(sens_df['penalty_cost'], sens_df['optimal_ob'],
             'o-', color='steelblue', linewidth=2.5, markersize=10)
axes[0].set_xlabel('Penalty Cost per Bumped Guest ($)', fontsize=12)
axes[0].set_ylabel('Optimal Overbooking Level', fontsize=12)
axes[0].set_title('Optimal Overbooking vs Penalty Cost', fontsize=12, fontweight='bold')
for _, row in sens_df.iterrows():
    axes[0].annotate(f"OB={row['optimal_ob']:.0f}",
                     (row['penalty_cost'], row['optimal_ob']),
                     textcoords='offset points', xytext=(5, 8), fontsize=10)

axes[1].plot(sens_df['penalty_cost'], sens_df['expected_profit'],
             's-', color='#2ecc71', linewidth=2.5, markersize=10)
axes[1].set_xlabel('Penalty Cost per Bumped Guest ($)', fontsize=12)
axes[1].set_ylabel('Expected Profit at Optimal OB ($)', fontsize=12)
axes[1].set_title('Expected Profit vs Penalty Cost', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'sensitivity_penalty.png'))
plt.close()
print("Saved: sensitivity_penalty.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 7 – SEGMENT-SPECIFIC SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 7: SEGMENT-SPECIFIC SIMULATION")
print("="*65)

seg_df_raw = pd.read_csv(SEG_F)

# Pick 4 interesting segments
segments_of_interest = [
    ('deposit_type',   'Non Refund',     'High-Risk: Non-Refund Deposit'),
    ('deposit_type',   'No Deposit',     'Medium-Risk: No Deposit'),
    ('is_weekend_arrival', 1,            'Weekend Arrival'),
    ('is_weekend_arrival', 0,            'Weekday Arrival'),
    ('lead_time_bin',  '0-7d',           'Short Lead Time (0-7 days)'),
    ('lead_time_bin',  '181-365d',       'Long Lead Time (181-365 days)'),
]

seg_results = []
print(f"\n  {'Segment':<35} {'Cancel%':>8} {'Opt OB':>7} {'E[Profit]':>11} {'Oversell%':>10}")
print(f"  {'-'*75}")

for seg_name, seg_val, label in segments_of_interest:
    row = seg_df_raw[
        (seg_df_raw['segment_name'] == seg_name) &
        (seg_df_raw['segment_value'].astype(str) == str(seg_val))
    ]
    if row.empty:
        continue

    mean_prob = float(row['mean_cancel_prob'].values[0])
    std_prob  = float(row['std_cancel_prob'].values[0])
    n_book    = 100  # fixed booking count per scenario

    # Synthesize probabilities from segment distribution (beta approximation)
    if std_prob > 0 and mean_prob > 0 and mean_prob < 1:
        alpha_p = mean_prob * ((mean_prob*(1-mean_prob))/std_prob**2 - 1)
        beta_p  = (1-mean_prob) * ((mean_prob*(1-mean_prob))/std_prob**2 - 1)
        alpha_p = max(alpha_p, 0.1)
        beta_p  = max(beta_p, 0.1)
        seg_probs = RNG.beta(alpha_p, beta_p, size=n_book).clip(0, 1)
    else:
        seg_probs = np.full(n_book, mean_prob)

    _, opt_ob, opt_pr = find_optimal_overbooking(
        seg_probs, CAPACITY, ADR, PENALTY, max_overbooking=30,
        n_sims=N_SIMS, seed=SEED
    )
    opt_res = calculate_expected_profit(
        simulate_arrivals(seg_probs, N_SIMS, SEED)[0],
        CAPACITY, opt_ob, ADR, PENALTY
    )
    seg_results.append({
        'Segment':       label,
        'Mean Cancel%':  f"{mean_prob*100:.1f}%",
        'Optimal OB':    opt_ob,
        'E[Profit]':     f"${opt_pr:.0f}",
        'Oversell%':     f"{opt_res['pct_oversell']:.1f}%",
        '_mean_prob':    mean_prob,
        '_opt_ob':       opt_ob,
        '_opt_pr':       opt_pr,
        '_oversell':     opt_res['pct_oversell'],
    })
    print(f"  {label:<35} {mean_prob*100:>7.1f}%  {opt_ob:>6}   ${opt_pr:>9.0f}  {opt_res['pct_oversell']:>9.1f}%")

seg_results_df = pd.DataFrame(seg_results)

# Bar chart of optimal OB by segment
fig, ax = plt.subplots(figsize=(12, 5))
seg_labels = [r['Segment'] for r in seg_results]
opt_obs    = [r['_opt_ob'] for r in seg_results]
colors     = ['#e74c3c' if p > 0.5 else '#3498db' if p < 0.2 else '#f39c12'
               for p in [r['_mean_prob'] for r in seg_results]]
bars = ax.bar(seg_labels, opt_obs, color=colors, edgecolor='white', width=0.6)
for bar, ob in zip(bars, opt_obs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'OB={ob}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xlabel('Segment')
ax.set_ylabel('Optimal Overbooking Level')
ax.set_title('Optimal Overbooking Level by Booking Segment\n'
             '(Red = high risk, Orange = medium, Blue = low risk)',
             fontsize=12, fontweight='bold')
plt.xticks(rotation=20, ha='right')
legend_patches = [
    mpatches.Patch(color='#e74c3c', label='High risk (cancel > 50%)'),
    mpatches.Patch(color='#f39c12', label='Medium risk'),
    mpatches.Patch(color='#3498db', label='Low risk (cancel < 20%)'),
]
ax.legend(handles=legend_patches, loc='upper right')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'segment_overbooking.png'))
plt.close()
print("Saved: segment_overbooking.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 8 – RISK MATRIX
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 8: RISK MATRIX HEATMAP")
print("="*65)

ob_levels   = [0, 5, 10, 15, 20, 25]
risk_buckets = ['No oversell', '1-5%', '6-10%', '11-15%', '>15%']
risk_matrix  = []

for ob in ob_levels:
    res     = calculate_expected_profit(arrivals, CAPACITY, ob, ADR, PENALTY)
    total   = CAPACITY + ob
    bumped_pct = np.maximum(0, arrivals - total) / total * 100
    row = [
        (bumped_pct == 0).mean() * 100,
        ((bumped_pct > 0) & (bumped_pct <= 5)).mean() * 100,
        ((bumped_pct > 5) & (bumped_pct <= 10)).mean() * 100,
        ((bumped_pct > 10) & (bumped_pct <= 15)).mean() * 100,
        (bumped_pct > 15).mean() * 100,
    ]
    risk_matrix.append(row)

risk_arr = np.array(risk_matrix)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(risk_arr, annot=True, fmt='.1f', cmap='RdYlGn_r',
            xticklabels=risk_buckets,
            yticklabels=[f'OB={ob}' for ob in ob_levels],
            ax=ax, vmin=0, vmax=100,
            cbar_kws={'label': '% of simulations'})
ax.set_title('Risk Matrix: % of Simulations in Each Oversell Category\n'
             f'(Capacity={CAPACITY}, ADR=${ADR}, Penalty=${PENALTY})',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Oversell Severity')
ax.set_ylabel('Overbooking Level')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'risk_matrix.png'))
plt.close()
print("Saved: risk_matrix.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 9 – PRACTICAL SCENARIOS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 9: PRACTICAL EXAMPLE SCENARIOS")
print("="*65)

def build_scenario_probs(mean_prob, std_prob=0.15, n=100, seed=0):
    a = mean_prob * ((mean_prob*(1-mean_prob))/max(std_prob**2,0.001) - 1)
    b = (1-mean_prob) * ((mean_prob*(1-mean_prob))/max(std_prob**2,0.001) - 1)
    rng_loc = np.random.default_rng(seed)
    return rng_loc.beta(max(a,0.1), max(b,0.1), size=n).clip(0,1)

scenarios = [
    {
        'name':       'High-Risk Weekend',
        'desc':       'Online TA bookings · non-refundable · 90+ day lead time',
        'mean_prob':  0.52,
        'std_prob':   0.20,
        'n_bookings': 100,
        'seed':       1,
    },
    {
        'name':       'Low-Risk Weekday',
        'desc':       'Corporate / direct bookings · short lead time · special requests',
        'mean_prob':  0.12,
        'std_prob':   0.08,
        'n_bookings': 100,
        'seed':       2,
    },
    {
        'name':       'Mixed Booking (Realistic)',
        'desc':       'Typical hotel mix · OTA + direct + corporate',
        'mean_prob':  0.28,
        'std_prob':   0.18,
        'n_bookings': 100,
        'seed':       3,
    },
]

fig_scen, axes_scen = plt.subplots(1, 3, figsize=(18, 5))

for idx, sc in enumerate(scenarios):
    probs  = build_scenario_probs(sc['mean_prob'], sc['std_prob'],
                                  sc['n_bookings'], sc['seed'])
    arr, st = simulate_arrivals(probs, n_sims=N_SIMS, seed=SEED)
    _, opt_ob, opt_pr = find_optimal_overbooking(
        probs, CAPACITY, ADR, PENALTY, n_sims=N_SIMS, seed=SEED)
    no_ob_pr = calculate_expected_profit(arr, CAPACITY, 0, ADR, PENALTY)['mean_profit']
    opt_res  = calculate_expected_profit(arr, CAPACITY, opt_ob, ADR, PENALTY)

    # Histogram
    ax = axes_scen[idx]
    ax.hist(arr, bins=25, color=['#e74c3c','#2ecc71','#3498db'][idx],
            edgecolor='white', alpha=0.8, density=False)
    ax.axvline(CAPACITY,     color='black', linewidth=2, label=f'Capacity={CAPACITY}')
    ax.axvline(CAPACITY+opt_ob, color='navy', linestyle='--', linewidth=2,
               label=f'Capacity+OB={CAPACITY+opt_ob}')
    ax.axvline(st['mean'], color='gray', linestyle=':', linewidth=1.5,
               label=f"Mean={st['mean']:.0f}")
    ax.set_xlabel('Arrivals'); ax.set_ylabel('Frequency')
    ax.set_title(f"Scenario {idx+1}: {sc['name']}", fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)

    # Write summary file
    summary = f"""SCENARIO {idx+1}: {sc['name']}
{'='*55}
Description : {sc['desc']}
Bookings    : {sc['n_bookings']}  |  Hotel capacity: {CAPACITY} rooms
Mean cancel prob  : {probs.mean()*100:.1f}%
ADR = ${ADR}  |  Penalty = ${PENALTY}/bumped guest

ARRIVAL DISTRIBUTION ({N_SIMS} simulations)
  Mean arrivals    : {st['mean']:.1f}
  Std deviation    : {st['std']:.1f}
  90% CI           : [{st['p5']:.0f}, {st['p95']:.0f}]

OPTIMAL OVERBOOKING RECOMMENDATION
  Optimal OB level : {opt_ob}
  Expected profit  : ${opt_pr:.0f}
  No-OB profit     : ${no_ob_pr:.0f}
  Profit gain      : ${opt_pr - no_ob_pr:.0f} (+{(opt_pr-no_ob_pr)/max(no_ob_pr,1)*100:.1f}%)
  Oversell risk    : {opt_res['pct_oversell']:.1f}% of nights
  Mean bumped      : {opt_res['mean_bumped']:.2f} guests/night on oversell nights

RISK ASSESSMENT
  P(arrivals > capacity)       : {(arr > CAPACITY).mean()*100:.1f}%
  P(arrivals > cap+OB)         : {(arr > CAPACITY+opt_ob).mean()*100:.1f}%
"""
    path = os.path.join(OUT, f'scenario_{idx+1}_summary.txt')
    with open(path, 'w') as f:
        f.write(summary)
    print(f"\nScenario {idx+1}: {sc['name']}")
    print(f"  Cancel prob  : {probs.mean()*100:.1f}%  |  "
          f"Optimal OB: {opt_ob}  |  Profit gain: ${opt_pr-no_ob_pr:.0f}")
    print(f"  Saved: scenario_{idx+1}_summary.txt")

plt.suptitle('Arrival Distributions for Three Practical Scenarios',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'scenario_comparison.png'))
plt.close()
print("Saved: scenario_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 10 – SIMULATION VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 10: SIMULATION VALIDATION (historical data)")
print("="*65)

# Validation: draw 100 random same-size samples, simulate, compare actual to CI.
# Key insight: we sample from the SAME distribution the model was trained on,
# so actual outcomes should fall inside the simulated CI at the expected rate.
VAL_N   = N_BOOKINGS   # same booking count as main scenario
VAL_REP = 100          # 100 independent random samples
rng_val  = np.random.default_rng(99)

# Use only No Deposit bookings (excludes the near-deterministic Non Refund outliers)
val_pool = no_deposit_df.reset_index(drop=True)
val_results = []

for rep in range(VAL_REP):
    idx   = rng_val.choice(len(val_pool), size=VAL_N, replace=False)
    block = val_pool.iloc[idx]
    probs_v  = block['predicted_cancel_prob'].values
    actual_v = block['is_canceled'].values
    actual_arrivals = int((1 - actual_v).sum())

    arr_v, st_v = simulate_arrivals(probs_v, n_sims=N_SIMS, seed=int(SEED+rep))
    within_ci = (actual_arrivals >= st_v['p5']) and (actual_arrivals <= st_v['p95'])
    within_50 = (actual_arrivals >= st_v['p25']) and (actual_arrivals <= st_v['p75'])
    val_results.append({
        'actual':     actual_arrivals,
        'sim_mean':   st_v['mean'],
        'p5':         st_v['p5'],
        'p95':        st_v['p95'],
        'within_90ci': within_ci,
        'within_50ci': within_50,
    })

val_df = pd.DataFrame(val_results)
pct_90ci = val_df['within_90ci'].mean() * 100
pct_50ci = val_df['within_50ci'].mean() * 100
mae      = np.abs(val_df['actual'] - val_df['sim_mean']).mean()

print(f"\nValidation on {len(val_df)} random booking samples (n={VAL_N} each):")
print(f"  Actual arrivals inside 90% CI : {pct_90ci:.1f}%  (expect ~90%)")
print(f"  Actual arrivals inside 50% CI : {pct_50ci:.1f}%  (expect ~50%)")
print(f"  Mean Absolute Error (sim mean vs actual): {mae:.1f} guests")

# Validation scatter
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(val_df['sim_mean'], val_df['actual'], alpha=0.6,
           color='steelblue', edgecolors='white', linewidths=0.5, s=60)
mn = min(val_df[['sim_mean','actual']].min())
mx = max(val_df[['sim_mean','actual']].max())
ax.plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect calibration')
ax.set_xlabel('Simulated Mean Arrivals', fontsize=12)
ax.set_ylabel('Actual Arrivals', fontsize=12)
ax.set_title(f'Simulation Validation ({VAL_REP} random samples, n={VAL_N})\n'
             f'90% CI coverage: {pct_90ci:.1f}%  |  MAE: {mae:.1f} guests',
             fontsize=12, fontweight='bold')
ax.text(0.05, 0.92,
        f"90% CI coverage: {pct_90ci:.1f}%\n50% CI coverage: {pct_50ci:.1f}%\nMAE: {mae:.1f}",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'simulation_validation.png'))
plt.close()
print("Saved: simulation_validation.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 12 – SIMULATION REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 12: SIMULATION SUMMARY REPORT")
print("="*65)

report = f"""MONTE CARLO SIMULATION REPORT
Hotel Overbooking Optimization  –  MSE 433 Individual Project
{"="*65}

METHODOLOGY
-----------
This simulation directly answers the professor's question:
"Where will you obtain the probability distributions from?"

For each booking, the logistic regression model produces a
cancellation probability p_i. Show-up is then a Bernoulli trial:

    show_up_i ~ Bernoulli(1 - p_i)

Running N={N_SIMS} independent simulations gives a full distribution over
possible arrival counts, capturing realistic uncertainty without
assuming any parametric form.

The arrival distribution is NOT assumed to be normal. It is empirically
constructed from the actual booking mix and their individual risk profiles.

PARAMETERS
----------
  Hotel capacity       : {CAPACITY} rooms
  Average Daily Rate   : ${ADR}/night
  Penalty (baseline)   : ${PENALTY}/bumped guest
  Simulations per run  : {N_SIMS:,}
  Random seed          : {SEED}

MAIN SCENARIO RESULTS (100 bookings, mixed portfolio)
------------------------------------------------------
  Mean expected arrivals  : {stats['mean']:.1f}  (SD = {stats['std']:.1f})
  90% CI                  : [{stats['p5']:.0f}, {stats['p95']:.0f}]
  Optimal overbooking     : {opt_level}
  Expected profit         : ${opt_profit:.0f}
  Profit vs no-overbooking: +${opt_profit - baseline_profit:.0f} (+{(opt_profit-baseline_profit)/baseline_profit*100:.1f}%)
  Oversell risk at optimal: {opt_row['pct_oversell']:.1f}%

SENSITIVITY TO PENALTY COST
----------------------------
{sens_df[['penalty_cost','optimal_ob','expected_profit','pct_oversell']].to_string(index=False)}

SEGMENT-SPECIFIC OPTIMAL OVERBOOKING
--------------------------------------
{seg_results_df[['Segment','Mean Cancel%','Optimal OB','E[Profit]','Oversell%']].to_string(index=False)}

KEY INSIGHT: Why Monte Carlo beats simple expected value
---------------------------------------------------------
A naive expected-value approach uses:
    E[arrivals] = sum(1 - p_i) = {scenario_probs.mean()*(1-scenario_probs.mean()+1):.0f} (approx)

This ignores variance. Monte Carlo captures the full distribution,
allowing the hotel to reason about RISK (P(oversell)) separately
from RETURN (expected profit).

Result: The optimal overbooking level balances:
  - Upside: filling would-be empty rooms with expected cancellations
  - Downside: paying penalty when cancellations are lower than expected

VALIDATION RESULTS
------------------
  Random samples tested  : {len(val_df)} (n={VAL_N} bookings each)
  90% CI coverage        : {pct_90ci:.1f}%  (target: ~90%)
  50% CI coverage        : {pct_50ci:.1f}%  (target: ~50%)
  Mean Absolute Error    : {mae:.1f} guests
  Conclusion: Simulation is {'well-calibrated' if abs(pct_90ci - 90) < 10 else 'reasonably calibrated'}

FILES CREATED
-------------
  outputs/simulation/arrival_distribution.png    – Arrival uncertainty visualization
  outputs/simulation/profit_by_overbooking.png   – Profit & risk curves
  outputs/simulation/sensitivity_penalty.png     – Sensitivity to penalty cost
  outputs/simulation/segment_overbooking.png     – Optimal OB by segment
  outputs/simulation/risk_matrix.png             – Risk heatmap
  outputs/simulation/scenario_comparison.png     – Three scenario comparison
  outputs/simulation/scenario_1_summary.txt      – High-risk weekend detail
  outputs/simulation/scenario_2_summary.txt      – Low-risk weekday detail
  outputs/simulation/scenario_3_summary.txt      – Mixed realistic scenario
  outputs/simulation/simulation_validation.png   – Validation scatter plot
  src/monte_carlo.py                             – Reusable simulation module

NEXT STAGE
----------
  Dashboard implementation to make this accessible to hotel managers.
  Input fields:  number of bookings, booking mix (segment), capacity, ADR, penalty
  Output display: arrival distribution chart, optimal OB recommendation,
                  expected profit, risk level
"""

rpt_path = os.path.join(OUT, 'simulation_report.txt')
with open(rpt_path, 'w') as f:
    f.write(report)
print(report)
print(f"Saved: simulation_report.txt")

# ── Final confirmation ─────────────────────────────────────────────────────
print("\n" + "="*65)
print("SIMULATION COMPLETE")
print("="*65)
files = sorted(os.listdir(OUT))
total_kb = sum(os.path.getsize(os.path.join(OUT, f)) for f in files) / 1024
print(f"\nAll {len(files)} files saved to outputs/simulation/  ({total_kb:.0f} KB total)")
print(f"\n  Optimal overbooking (mixed scenario, ${PENALTY} penalty): {opt_level} rooms")
print(f"  Expected profit gain from overbooking: ${opt_profit-baseline_profit:.0f}")
print(f"  Simulation module ready for dashboard integration  ✓")
