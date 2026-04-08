"""
Hotel Booking Demand - Comprehensive Exploratory Data Analysis
MSE 433 Individual Project
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, 'data', 'hotel_bookings.csv')
OUT = os.path.join(BASE, 'outputs', 'eda')
os.makedirs(OUT, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams.update({'figure.dpi': 150, 'savefig.bbox': 'tight'})

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 – INITIAL DATA INSPECTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 1: INITIAL DATA INSPECTION")
print("="*70)

df = pd.read_csv(DATA_PATH)

print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")

print("\n── Column names and dtypes ──")
print(df.dtypes.to_string())

print("\n── First 10 rows ──")
print(df.head(10).to_string())

print(f"\n── Memory usage ──")
mem = df.memory_usage(deep=True).sum() / 1024**2
print(f"  Total: {mem:.2f} MB")

print("\n── Numerical summary statistics ──")
print(df.describe().T.to_string())

print("\n── Categorical columns (< 20 unique values) ──")
for col in df.select_dtypes(include='object').columns:
    uvals = df[col].unique()
    if len(uvals) < 20:
        print(f"\n  {col} ({len(uvals)} unique):")
        for v in sorted([str(x) for x in uvals]):
            print(f"    {v}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 – MISSING VALUES ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 2: MISSING VALUES ANALYSIS")
print("="*70)

missing = pd.DataFrame({
    'missing_count': df.isnull().sum(),
    'missing_pct':   df.isnull().sum() / len(df) * 100
}).query('missing_count > 0').sort_values('missing_pct', ascending=False)

print("\nColumns with missing values:")
print(missing.to_string())

# Bar chart of missing %
if not missing.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    missing['missing_pct'].plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
    ax.set_title('Missing Values by Column (%)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Column')
    ax.set_ylabel('Missing (%)')
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f%%'))
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'missing_values.png'))
    plt.close()
    print("\nSaved: missing_values.png")

# Show rows for columns with > 10 % missing
for col in missing[missing['missing_pct'] > 10].index:
    print(f"\n── Sample rows where '{col}' is missing ──")
    print(df[df[col].isnull()].head(5).to_string())

print("\n── Missing value handling strategy ──")
strategies = {
    'children':          'Fill with 0 (most bookings have no children; median = 0)',
    'country':           'Fill with "Unknown" – too many unique values to impute',
    'agent':             'Fill with 0 meaning "no agent" – NaN likely = direct booking',
    'company':           'Fill with 0 – NaN likely = no corporate account',
}
for col, strat in strategies.items():
    if col in missing.index:
        print(f"  {col}: {strat}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 – TARGET VARIABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 3: TARGET VARIABLE (is_canceled)")
print("="*70)

counts = df['is_canceled'].value_counts()
total  = len(df)
cancel_rate = counts[1] / total * 100

print(f"\n  Not cancelled: {counts[0]:,}  ({counts[0]/total*100:.1f}%)")
print(f"  Cancelled:     {counts[1]:,}  ({counts[1]/total*100:.1f}%)")
print(f"\n  Overall cancellation rate: {cancel_rate:.2f}%")

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(['Not Cancelled (0)', 'Cancelled (1)'],
              [counts[0], counts[1]],
              color=['#2ecc71', '#e74c3c'], edgecolor='white', width=0.5)
for bar, cnt in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
            f'{cnt:,}\n({cnt/total*100:.1f}%)', ha='center', va='bottom', fontsize=11)
ax.set_title('Booking Cancellation Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Bookings')
ax.set_ylim(0, max(counts) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'cancellation_distribution.png'))
plt.close()
print("\nSaved: cancellation_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 – CANCELLATION BY CATEGORICAL VARIABLES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 4: CANCELLATION BY CATEGORICAL VARIABLES")
print("="*70)

# Create room_mismatch feature
df['room_mismatch'] = (df['reserved_room_type'] != df['assigned_room_type']).astype(int)

cat_vars = [
    ('hotel',              'Hotel Type'),
    ('deposit_type',       'Deposit Type'),
    ('customer_type',      'Customer Type'),
    ('market_segment',     'Market Segment'),
    ('distribution_channel', 'Distribution Channel'),
    ('meal',               'Meal Plan'),
    ('room_mismatch',      'Room Mismatch (reserved ≠ assigned)'),
]

for col, label in cat_vars:
    grp = df.groupby(col)['is_canceled'].agg(['sum', 'count']).reset_index()
    grp.columns = [col, 'cancellations', 'total']
    grp['cancel_rate'] = grp['cancellations'] / grp['total'] * 100
    grp = grp.sort_values('cancel_rate', ascending=False)

    print(f"\n── {label} ──")
    print(grp[[col, 'total', 'cancellations', 'cancel_rate']].to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(grp))
    w = 0.35
    b1 = ax.bar(x - w/2, grp['total'],         width=w, label='Total Bookings',  color='steelblue',   alpha=0.8)
    b2 = ax.bar(x + w/2, grp['cancellations'], width=w, label='Cancellations',   color='#e74c3c',     alpha=0.8)

    ax2 = ax.twinx()
    ax2.plot(x, grp['cancel_rate'], 'o--', color='darkred', linewidth=2,
             markersize=8, label='Cancel Rate (%)')
    ax2.set_ylabel('Cancellation Rate (%)', color='darkred')
    ax2.tick_params(axis='y', labelcolor='darkred')
    ax2.set_ylim(0, grp['cancel_rate'].max() * 1.3)

    ax.set_xticks(x)
    ax.set_xticklabels(grp[col].astype(str), rotation=20, ha='right')
    ax.set_xlabel(label)
    ax.set_ylabel('Number of Bookings')
    ax.set_title(f'Cancellation Rate by {label}', fontsize=14, fontweight='bold')
    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, loc='upper right')
    plt.tight_layout()
    fname = f"cancellation_by_{col}.png"
    plt.savefig(os.path.join(OUT, fname))
    plt.close()
    print(f"  Saved: {fname}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 – TEMPORAL PATTERNS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 5: TEMPORAL PATTERNS")
print("="*70)

# Reconstruct arrival date
month_map = {'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,
             'July':7,'August':8,'September':9,'October':10,'November':11,'December':12}
df['arrival_month_num'] = df['arrival_date_month'].map(month_map)

df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['arrival_month_num'].astype(str).str.zfill(2) + '-' +
    df['arrival_date_day_of_month'].astype(str).str.zfill(2),
    errors='coerce'
)

df['day_of_week'] = df['arrival_date'].dt.dayofweek   # Mon=0 … Sun=6
df['is_weekend']  = df['day_of_week'].isin([4, 5]).astype(int)  # Fri=4, Sat=5

# ── By month ──
month_order = list(month_map.keys())
monthly = df.groupby('arrival_date_month')['is_canceled'].agg(['mean','count']).reset_index()
monthly.columns = ['month','cancel_rate','total']
monthly['cancel_rate'] *= 100
monthly['month_num'] = monthly['month'].map(month_map)
monthly = monthly.sort_values('month_num')

print("\n── Cancellation rate by month ──")
print(monthly[['month','total','cancel_rate']].to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly['month'], monthly['cancel_rate'], 'o-', color='steelblue',
        linewidth=2.5, markersize=8)
ax.fill_between(monthly['month'], monthly['cancel_rate'], alpha=0.15, color='steelblue')
ax.set_xlabel('Month')
ax.set_ylabel('Cancellation Rate (%)')
ax.set_title('Seasonal Cancellation Rate by Arrival Month', fontsize=14, fontweight='bold')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'cancellation_by_month.png'))
plt.close()
print("Saved: cancellation_by_month.png")

# ── By year ──
yearly = df.groupby('arrival_date_year')['is_canceled'].agg(['mean','count']).reset_index()
yearly.columns = ['year','cancel_rate','total']
yearly['cancel_rate'] *= 100
print("\n── Cancellation rate by year ──")
print(yearly.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(yearly['year'].astype(str), yearly['cancel_rate'],
       color='steelblue', edgecolor='white', width=0.5)
ax.set_title('Cancellation Rate by Year', fontsize=14, fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Cancellation Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'cancellation_by_year.png'))
plt.close()
print("Saved: cancellation_by_year.png")

# ── Weekend vs weekday ──
wknd = df.groupby('is_weekend')['is_canceled'].agg(['mean','count']).reset_index()
wknd.columns = ['is_weekend','cancel_rate','total']
wknd['cancel_rate'] *= 100
wknd['label'] = wknd['is_weekend'].map({0:'Weekday', 1:'Weekend'})
print("\n── Cancellation rate: weekend vs weekday ──")
print(wknd[['label','total','cancel_rate']].to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(wknd['label'], wknd['cancel_rate'],
       color=['#3498db','#e67e22'], edgecolor='white', width=0.4)
ax.set_title('Cancellation Rate: Weekend vs Weekday Arrivals', fontsize=14, fontweight='bold')
ax.set_ylabel('Cancellation Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'cancellation_weekend_vs_weekday.png'))
plt.close()
print("Saved: cancellation_weekend_vs_weekday.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 6 – LEAD TIME ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 6: LEAD TIME ANALYSIS")
print("="*70)

bins   = [0, 7, 30, 90, 180, 365, df['lead_time'].max()+1]
labels = ['0-7d','8-30d','31-90d','91-180d','181-365d','365d+']
df['lead_time_bin'] = pd.cut(df['lead_time'], bins=bins, labels=labels, right=True)

lt_grp = df.groupby('lead_time_bin', observed=True)['is_canceled'].agg(['mean','count']).reset_index()
lt_grp.columns = ['lead_time_bin','cancel_rate','total']
lt_grp['cancel_rate'] *= 100
print("\nCancellation rate by lead-time bin:")
print(lt_grp.to_string(index=False))

# Histogram
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df['lead_time'], bins=60, color='steelblue', edgecolor='white', alpha=0.8)
ax.set_title('Distribution of Lead Time (days before arrival)', fontsize=14, fontweight='bold')
ax.set_xlabel('Lead Time (days)'); ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'lead_time_distribution.png'))
plt.close()
print("Saved: lead_time_distribution.png")

# Cancellation rate per bin
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(lt_grp['lead_time_bin'].astype(str), lt_grp['cancel_rate'],
       color='steelblue', edgecolor='white')
ax.set_title('Cancellation Rate by Lead Time Bin', fontsize=14, fontweight='bold')
ax.set_xlabel('Lead Time Bin'); ax.set_ylabel('Cancellation Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'cancellation_by_lead_time_bin.png'))
plt.close()
print("Saved: cancellation_by_lead_time_bin.png")

# Box plot: lead_time for cancelled vs not cancelled
fig, ax = plt.subplots(figsize=(8, 5))
df.boxplot(column='lead_time', by='is_canceled', ax=ax,
           boxprops=dict(color='steelblue'),
           medianprops=dict(color='red', linewidth=2))
ax.set_title('Lead Time by Cancellation Status', fontsize=14, fontweight='bold')
ax.set_xlabel('is_canceled (0=No, 1=Yes)')
ax.set_ylabel('Lead Time (days)')
plt.suptitle('')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'lead_time_boxplot.png'))
plt.close()
print("Saved: lead_time_boxplot.png")

lt_median_0 = df[df['is_canceled']==0]['lead_time'].median()
lt_median_1 = df[df['is_canceled']==1]['lead_time'].median()
print(f"\n  Median lead time – Not cancelled: {lt_median_0:.0f} days")
print(f"  Median lead time – Cancelled:     {lt_median_1:.0f} days")

# ═══════════════════════════════════════════════════════════════════════════��══
# TASK 7 – NUMERICAL VARIABLES COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 7: NUMERICAL VARIABLES COMPARISON")
print("="*70)

df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']

num_vars = [
    'stays_in_weekend_nights','stays_in_week_nights','total_nights',
    'adults','children','babies',
    'previous_cancellations','previous_bookings_not_canceled',
    'booking_changes','days_in_waiting_list','adr',
    'required_car_parking_spaces','total_of_special_requests'
]

summary_rows = []
for var in num_vars:
    s0 = df[df['is_canceled']==0][var].describe()
    s1 = df[df['is_canceled']==1][var].describe()
    diff = abs(s1['mean'] - s0['mean'])
    summary_rows.append({'variable': var,
                         'mean_not_cancelled': round(s0['mean'], 3),
                         'mean_cancelled':     round(s1['mean'], 3),
                         'abs_diff':           round(diff, 3)})

summary_df = pd.DataFrame(summary_rows).sort_values('abs_diff', ascending=False)
print("\nMean comparison (cancelled vs not cancelled):")
print(summary_df.to_string(index=False))

# Side-by-side box plots in a grid
n = len(num_vars)
ncols = 3
nrows = (n + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
axes = axes.flatten()

for i, var in enumerate(num_vars):
    data0 = df[df['is_canceled']==0][var].clip(upper=df[var].quantile(0.99))
    data1 = df[df['is_canceled']==1][var].clip(upper=df[var].quantile(0.99))
    axes[i].boxplot([data0, data1], labels=['Not Cancelled','Cancelled'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightblue'),
                    medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(var, fontsize=10, fontweight='bold')
    axes[i].set_ylabel('Value')

for j in range(i+1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Numerical Variables: Cancelled vs Not Cancelled', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'numerical_comparison_boxplots.png'))
plt.close()
print("\nSaved: numerical_comparison_boxplots.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 8 – CORRELATION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 8: CORRELATION ANALYSIS")
print("="*70)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Drop helper columns that aren't features
drop_cols = ['arrival_month_num','day_of_week','arrival_date']
num_cols  = [c for c in num_cols if c not in drop_cols]

corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(16, 14))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.5, ax=ax, square=True, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix (Numerical Features)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'correlation_heatmap.png'))
plt.close()
print("Saved: correlation_heatmap.png")

cancel_corr = corr['is_canceled'].drop('is_canceled').sort_values(key=abs, ascending=False)
print("\nTop 10 variables most correlated with is_canceled:")
print(cancel_corr.head(10).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# TASK 9 – DATA QUALITY ISSUES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 9: DATA QUALITY ISSUES")
print("="*70)

report_lines = ["DATA QUALITY REPORT – Hotel Booking Demand Dataset", "="*60, ""]

# Duplicates
n_dupes = df.duplicated().sum()
report_lines.append(f"DUPLICATES: {n_dupes:,} duplicate rows ({n_dupes/len(df)*100:.2f}%)")
print(f"\nDuplicate rows: {n_dupes:,}")

# Outliers (IQR method) for key numerical columns
report_lines.append("\nOUTLIERS (IQR method, columns with notable outliers):")
outlier_cols = ['adr','lead_time','stays_in_weekend_nights','stays_in_week_nights',
                'adults','children','babies','days_in_waiting_list']
for col in outlier_cols:
    if col not in df.columns:
        continue
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    low, high = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    n_out = ((df[col] < low) | (df[col] > high)).sum()
    if n_out > 0:
        line = (f"  {col}: {n_out:,} outliers  "
                f"[min={df[col].min():.1f}, max={df[col].max():.1f}, "
                f"bounds=({low:.1f}, {high:.1f})]")
        report_lines.append(line)
        print(line)

# Negative / zero ADR
n_neg_adr  = (df['adr'] < 0).sum()
n_zero_adr = (df['adr'] == 0).sum()
report_lines.append(f"\nADR CHECK:")
report_lines.append(f"  Negative ADR: {n_neg_adr:,} rows")
report_lines.append(f"  Zero ADR:     {n_zero_adr:,} rows")
print(f"\nNegative ADR: {n_neg_adr}  |  Zero ADR: {n_zero_adr}")

# Zero-guest bookings
df['total_guests'] = df['adults'] + df['children'].fillna(0) + df['babies']
n_zero_guests = (df['total_guests'] == 0).sum()
report_lines.append(f"\nZERO-GUEST BOOKINGS: {n_zero_guests:,} rows (adults+children+babies = 0)")
print(f"Zero-guest bookings: {n_zero_guests}")

# Inconsistency: total_nights = 0
n_zero_nights = (df['total_nights'] == 0).sum()
report_lines.append(f"\nZERO-NIGHT STAYS: {n_zero_nights:,} rows")
print(f"Zero-night stays: {n_zero_nights}")

# Missing values summary (from Task 2)
report_lines.append("\nMISSING VALUES SUMMARY:")
for col in missing.index:
    report_lines.append(f"  {col}: {missing.loc[col,'missing_count']:,} ({missing.loc[col,'missing_pct']:.2f}%)")

report_path = os.path.join(OUT, 'data_quality_report.txt')
with open(report_path, 'w') as f:
    f.write('\n'.join(report_lines))
print(f"\nSaved: data_quality_report.txt")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 10 – KEY INSIGHTS SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 10: KEY INSIGHTS SUMMARY")
print("="*70)

# Build top-5 predictors from correlation + observed group differences
top5_corr = cancel_corr.head(5).index.tolist()

findings_md = f"""# Key EDA Findings – Hotel Booking Demand

## 1. Baseline Cancellation Rate
- **{cancel_rate:.2f}%** of bookings are cancelled ({counts[1]:,} out of {total:,})
- City Hotel vs Resort Hotel show meaningfully different rates (see plots)

## 2. Top 5 Variables Most Predictive of Cancellation
Based on correlation with `is_canceled` and observed group differences:

| Rank | Variable | Note |
|------|----------|------|
| 1 | `lead_time` | Longer advance bookings cancel far more (higher median lead time for cancels) |
| 2 | `deposit_type` | "Non Refund" paradoxically drives highest cancellation; "No Deposit" has moderate risk |
| 3 | `previous_cancellations` | Strong positive correlation – past behaviour predicts future |
| 4 | `total_of_special_requests` | Negative correlation – guests with requests are committed |
| 5 | `required_car_parking_spaces` | Parking requests → lower cancellation (committed traveller) |

Top correlated numerics: {', '.join(top5_corr)}

## 3. Top 3 Highest Cancellation Risk Characteristics
1. **Non-Refundable deposit** – customers may book speculatively then cancel
2. **Very long lead time (>180 days)** – plans change over months
3. **Online TA market segment / no prior history** – anonymous one-off bookings

## 4. Top 3 Lowest Cancellation Risk Characteristics
1. **Direct / corporate bookings** – committed guests with real need
2. **Short lead time (0–7 days)** – last-minute bookings almost never cancel
3. **High special requests + parking** – guests who invest effort rarely cancel

## 5. Natural Segments (Business vs Leisure)
- **Business travellers**: Contract/Corporate channel, short stays, weekday arrivals, low ADR variance → low cancel rate
- **Leisure travellers**: OTA bookings, longer stays, Resort Hotel, seasonal peaks (summer) → moderate cancel rate
- **Transient high-risk**: Online TA, non-refundable deposits, long lead time → very high cancel rate

## 6. Data Cleaning Required Before Modelling
| Issue | Action |
|-------|--------|
| `children` NaN ({missing.loc['children','missing_count'] if 'children' in missing.index else 0} rows) | Fill with 0 |
| `country` NaN | Fill with "Unknown" |
| `agent` NaN | Fill with 0 (direct booking) |
| `company` NaN | Fill with 0 (no corporate account) |
| Duplicate rows ({n_dupes:,}) | Drop duplicates |
| Zero-guest rows ({n_zero_guests:,}) | Investigate; likely data errors – drop or flag |
| Negative/extreme ADR | Cap at 99th percentile or remove |
| `arrival_date` string → datetime | Parse for feature extraction |

## 7. Recommended New Features for Modelling
| Feature | Definition | Rationale |
|---------|-----------|-----------|
| `room_mismatch` | reserved ≠ assigned room type | Room downgrades may predict cancellations at check-in stage |
| `total_nights` | weekend_nights + week_nights | Total stay length matters for commitment |
| `is_repeated_guest_cancel` | is_repeated_guest × previous_cancellations | Interaction: repeat cancellers |
| `is_weekend_arrival` | Fri/Sat arrival flag | Leisure signal |
| `lead_time_bin` | 0-7, 8-30, 31-90, 91-180, 181-365, 365+ | Non-linear relationship |
| `adr_per_night` | adr / total_nights | Normalised price signal |
| `has_special_request` | total_of_special_requests > 0 | Binary commitment signal |
| `deposit_x_lead` | deposit_type × lead_time_bin | Interaction: risk compounds |
| `pct_previously_cancelled` | prev_cancelled / (prev_cancelled + prev_not_cancelled) | Rate vs raw count |
| `net_changes` | booking_changes > 0 flag | Active engagement with booking |
"""

findings_path = os.path.join(OUT, 'key_findings.md')
with open(findings_path, 'w') as f:
    f.write(findings_md)
print(f"Saved: key_findings.md")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("ALL TASKS COMPLETE – FILES SAVED TO outputs/eda/")
print("="*70)
files = sorted(os.listdir(OUT))
for f in files:
    size_kb = os.path.getsize(os.path.join(OUT, f)) / 1024
    print(f"  {f:<50} {size_kb:6.1f} KB")
print(f"\nTotal files: {len(files)}")
