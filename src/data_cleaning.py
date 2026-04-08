"""
Hotel Booking Demand – Data Cleaning & Feature Engineering
MSE 433 Individual Project
"""

import pandas as pd
import numpy as np
import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_IN   = os.path.join(BASE, 'data', 'hotel_bookings.csv')
DATA_OUT  = os.path.join(BASE, 'data', 'hotel_bookings_clean.csv')
OUT_DIR   = os.path.join(BASE, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_IN)
original_shape = df.shape
print(f"\nOriginal dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Track cleaning steps for summary report
cleaning_log = [
    f"Original dataset:  {df.shape[0]:,} rows × {df.shape[1]} columns"
]

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 – DATA CLEANING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 1: DATA CLEANING")
print("="*65)

# ── Step 1: Remove duplicates ──────────────────────────────────────────────
before = len(df)
df = df.drop_duplicates()
removed = before - len(df)
msg = f"Step 1 – Remove duplicates:          -{removed:>6,} rows  →  {len(df):,} remaining"
print(msg)
cleaning_log.append(msg)

# ── Step 2: Remove zero-guest bookings ────────────────────────────────────
before = len(df)
df['children'] = df['children'].fillna(0)   # needed for guest sum
df['total_guests'] = df['adults'] + df['children'] + df['babies']
df = df[df['total_guests'] > 0].drop(columns='total_guests')
removed = before - len(df)
msg = f"Step 2 – Remove zero-guest rows:     -{removed:>6,} rows  →  {len(df):,} remaining"
print(msg)
cleaning_log.append(msg)

# ── Step 3: Remove zero-night stays ───────────────────────────────────────
before = len(df)
df['_total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
df = df[df['_total_nights'] > 0].drop(columns='_total_nights')
removed = before - len(df)
msg = f"Step 3 – Remove zero-night stays:    -{removed:>6,} rows  →  {len(df):,} remaining"
print(msg)
cleaning_log.append(msg)

# ── Step 4: Remove negative ADR ───────────────────────────────────────────
before = len(df)
df = df[df['adr'] >= 0]
removed = before - len(df)
msg = f"Step 4 – Remove negative ADR:        -{removed:>6,} rows  →  {len(df):,} remaining"
print(msg)
cleaning_log.append(msg)

# ── Step 5: Cap ADR at 99th percentile ────────────────────────────────────
adr_cap = df['adr'].quantile(0.99)
n_capped = (df['adr'] > adr_cap).sum()
df['adr'] = df['adr'].clip(upper=adr_cap)
msg = f"Step 5 – Cap ADR at 99th pct (${adr_cap:.2f}):  {n_capped:,} values capped  →  {len(df):,} rows"
print(msg)
cleaning_log.append(msg)

# ── Step 6: Fill missing values ───────────────────────────────────────────
fills = {
    'company': 0,
    'agent':   0,
    'country': 'Unknown',
    # children already filled in step 2
}
for col, val in fills.items():
    n_filled = df[col].isnull().sum()
    df[col] = df[col].fillna(val)
    print(f"Step 6 – Fill '{col}' NaN with {repr(val)}:  {n_filled:,} values filled")
    cleaning_log.append(f"  Fill '{col}' NaN ({n_filled:,} rows) with {repr(val)}")

remaining_missing = df.isnull().sum().sum()
msg = f"After cleaning – total missing values: {remaining_missing}"
print(f"\n{msg}")
cleaning_log.append(msg)

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 – FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 2: FEATURE ENGINEERING")
print("="*65)

new_features = []

# 1. room_mismatch
df['room_mismatch'] = (df['reserved_room_type'] != df['assigned_room_type']).astype(int)
print("+ room_mismatch")
new_features.append(('room_mismatch', 'int', '1 if reserved_room_type != assigned_room_type'))

# 2. total_nights
df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
print("+ total_nights")
new_features.append(('total_nights', 'int', 'stays_in_weekend_nights + stays_in_week_nights'))

# 3. lead_time_bin
bins   = [-1, 7, 30, 90, 180, 365, df['lead_time'].max() + 1]
labels = ['0-7d', '8-30d', '31-90d', '91-180d', '181-365d', '365d+']
df['lead_time_bin'] = pd.cut(df['lead_time'], bins=bins, labels=labels)
print("+ lead_time_bin")
new_features.append(('lead_time_bin', 'category', 'Lead time bucketed: 0-7d, 8-30d, 31-90d, 91-180d, 181-365d, 365d+'))

# 4. has_special_request
df['has_special_request'] = (df['total_of_special_requests'] > 0).astype(int)
print("+ has_special_request")
new_features.append(('has_special_request', 'int', '1 if total_of_special_requests > 0'))

# 5. has_parking
df['has_parking'] = (df['required_car_parking_spaces'] > 0).astype(int)
print("+ has_parking")
new_features.append(('has_parking', 'int', '1 if required_car_parking_spaces > 0'))

# 6. pct_previously_cancelled
df['pct_previously_cancelled'] = (
    df['previous_cancellations'] /
    (df['previous_cancellations'] + df['previous_bookings_not_canceled'] + 1)
)
print("+ pct_previously_cancelled")
new_features.append(('pct_previously_cancelled', 'float',
                     'previous_cancellations / (previous_cancellations + previous_bookings_not_canceled + 1)'))

# 7. is_weekend_arrival – reconstruct date then extract day-of-week
month_map = {'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,
             'July':7,'August':8,'September':9,'October':10,'November':11,'December':12}
df['_month_num'] = df['arrival_date_month'].map(month_map)
df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['_month_num'].astype(str).str.zfill(2) + '-' +
    df['arrival_date_day_of_month'].astype(str).str.zfill(2),
    errors='coerce'
)
df['is_weekend_arrival'] = df['arrival_date'].dt.dayofweek.isin([4, 5]).astype(int)
df = df.drop(columns=['_month_num', 'arrival_date'])
print("+ is_weekend_arrival")
new_features.append(('is_weekend_arrival', 'int', '1 if arrival day is Friday (4) or Saturday (5)'))

# 8. is_high_risk_deposit
df['is_high_risk_deposit'] = (df['deposit_type'] == 'Non Refund').astype(int)
print("+ is_high_risk_deposit")
new_features.append(('is_high_risk_deposit', 'int', '1 if deposit_type == "Non Refund"'))

# 9. is_high_risk_segment
df['is_high_risk_segment'] = df['market_segment'].isin(['Groups', 'Online TA']).astype(int)
print("+ is_high_risk_segment")
new_features.append(('is_high_risk_segment', 'int', '1 if market_segment in ["Groups", "Online TA"]'))

# 10. deposit_x_leadtime
df['deposit_x_leadtime'] = df['is_high_risk_deposit'] * df['lead_time']
print("+ deposit_x_leadtime")
new_features.append(('deposit_x_leadtime', 'float', 'is_high_risk_deposit × lead_time (interaction term)'))

print(f"\n{len(new_features)} new features created.")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 – DROP LEAKAGE COLUMNS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 3: DROP LEAKAGE COLUMNS")
print("="*65)

leakage_cols = ['reservation_status', 'reservation_status_date', 'arrival_date_year']
df = df.drop(columns=[c for c in leakage_cols if c in df.columns])
print(f"Dropped: {leakage_cols}")
cleaning_log.append(f"Dropped leakage columns: {leakage_cols}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 – ENCODE CATEGORICAL VARIABLES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 4: ONE-HOT ENCODE CATEGORICAL VARIABLES")
print("="*65)

# Keep original deposit_type column (for interpretation), encode a copy
# lead_time_bin: cast to str first so get_dummies works cleanly
df['lead_time_bin'] = df['lead_time_bin'].astype(str)

ohe_cols = [
    'hotel',
    'deposit_type',
    'customer_type',
    'market_segment',
    'distribution_channel',
    'reserved_room_type',
    'assigned_room_type',
    'meal',
    'lead_time_bin',
]

before_cols = df.shape[1]
df = pd.get_dummies(df, columns=ohe_cols, prefix=ohe_cols, drop_first=False, dtype=int)
added = df.shape[1] - before_cols
print(f"One-hot encoded {len(ohe_cols)} columns → +{added} dummy columns")
print(f"Dataset now has {df.shape[1]} columns")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 – SAVE CLEANED DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 5: SAVE CLEANED DATA")
print("="*65)

df.to_csv(DATA_OUT, index=False)
size_mb = os.path.getsize(DATA_OUT) / 1024**2
print(f"Saved: data/hotel_bookings_clean.csv  ({size_mb:.1f} MB)")
print(f"Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── Data dictionary ────────────────────────────────────────────────────────
dict_lines = [
    "DATA DICTIONARY – hotel_bookings_clean.csv",
    "=" * 60,
    "",
    "ORIGINAL FEATURES (unchanged)",
    "-" * 40,
    "hotel                          : Hotel type (Resort Hotel / City Hotel)",
    "is_canceled                    : TARGET – 1 = cancelled, 0 = kept  [binary]",
    "lead_time                      : Days between booking and arrival date",
    "arrival_date_month             : Month of arrival (string)",
    "arrival_date_week_number       : ISO week number of arrival",
    "arrival_date_day_of_month      : Day of month of arrival",
    "stays_in_weekend_nights        : Weekend nights booked (Sat/Sun)",
    "stays_in_week_nights           : Weekday nights booked (Mon–Fri)",
    "adults                         : Number of adults",
    "children                       : Number of children (NaN → 0)",
    "babies                         : Number of babies",
    "meal                           : Meal plan code (BB/HB/FB/SC/Undefined)",
    "country                        : Country of origin (NaN → 'Unknown')",
    "market_segment                 : Booking market segment",
    "distribution_channel           : Booking channel",
    "is_repeated_guest              : 1 if previously stayed at hotel",
    "previous_cancellations         : # prior cancelled bookings by guest",
    "previous_bookings_not_canceled : # prior kept bookings by guest",
    "reserved_room_type             : Room type at time of booking",
    "assigned_room_type             : Room type at check-in",
    "booking_changes                : # amendments to booking",
    "deposit_type                   : Deposit category (No Deposit / Non Refund / Refundable)",
    "agent                          : Travel agent ID (NaN → 0 = direct)",
    "company                        : Company ID (NaN → 0 = no corporate account)",
    "days_in_waiting_list           : Days booking was on waiting list",
    "customer_type                  : Booking category (Transient / Contract / Group / Transient-Party)",
    "adr                            : Average Daily Rate (capped at 99th pct)",
    "required_car_parking_spaces    : # parking spaces requested",
    "total_of_special_requests      : # special requests made",
    "",
    "ENGINEERED FEATURES",
    "-" * 40,
]
for name, dtype, desc in new_features:
    dict_lines.append(f"{name:<35}: [{dtype}] {desc}")

dict_lines += [
    "",
    "ONE-HOT ENCODED COLUMNS",
    "-" * 40,
    "hotel_*                        : Dummies for hotel (City Hotel, Resort Hotel)",
    "deposit_type_*                 : Dummies for deposit_type",
    "customer_type_*                : Dummies for customer_type",
    "market_segment_*               : Dummies for market_segment",
    "distribution_channel_*         : Dummies for distribution_channel",
    "reserved_room_type_*           : Dummies for reserved room type (A–P)",
    "assigned_room_type_*           : Dummies for assigned room type (A–P)",
    "meal_*                         : Dummies for meal plan",
    "lead_time_bin_*                : Dummies for lead_time_bin (0-7d … 365d+)",
    "",
    "DROPPED COLUMNS (leakage / redundant)",
    "-" * 40,
    "reservation_status             : Directly encodes outcome – data leakage",
    "reservation_status_date        : Derived from outcome – data leakage",
    "arrival_date_year              : Temporal leakage; month/day retained",
]

dict_path = os.path.join(BASE, 'data', 'data_dictionary.txt')
with open(dict_path, 'w') as f:
    f.write('\n'.join(dict_lines))
print(f"Saved: data/data_dictionary.txt")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 6 – SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 6: SUMMARY REPORT")
print("="*65)

final_missing = df.isnull().sum()
final_missing = final_missing[final_missing > 0]

report = [
    "DATA CLEANING & FEATURE ENGINEERING SUMMARY",
    "=" * 60,
    "",
    "CLEANING STEPS",
    "-" * 40,
] + cleaning_log + [
    "",
    f"FINAL DATASET:  {df.shape[0]:,} rows × {df.shape[1]} columns",
    f"  Saved to:     data/hotel_bookings_clean.csv",
    f"  File size:    {size_mb:.1f} MB",
    "",
    "NEW FEATURES CREATED",
    "-" * 40,
] + [f"  {n:<35} [{t}]  {d}" for n, t, d in new_features] + [
    "",
    "ONE-HOT ENCODING",
    "-" * 40,
    f"  Columns encoded: {', '.join(ohe_cols)}",
    f"  Dummy columns added: {added}",
    "",
    "LEAKAGE COLUMNS DROPPED",
    "-" * 40,
    f"  {leakage_cols}",
    "",
    "MISSING VALUES IN FINAL DATASET",
    "-" * 40,
    f"  {len(final_missing)} columns with missing values" if len(final_missing) else "  None — dataset is complete.",
]

if len(final_missing) > 0:
    for col, n in final_missing.items():
        report.append(f"  {col}: {n}")

report_path = os.path.join(OUT_DIR, 'data_cleaning_summary.txt')
with open(report_path, 'w') as f:
    f.write('\n'.join(report))

print('\n'.join(report))
print(f"\nSaved: outputs/data_cleaning_summary.txt")
