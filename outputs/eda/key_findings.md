# Key EDA Findings – Hotel Booking Demand

## 1. Baseline Cancellation Rate
- **37.04%** of bookings are cancelled (44,224 out of 119,390)
- City Hotel vs Resort Hotel show meaningfully different rates (see plots)

## 2. Top 5 Variables Most Predictive of Cancellation
Based on correlation with `is_canceled` and observed group differences:

| Rank | Variable | Note |
|------|----------|------|
| 1 | `lead_time` | Longest advance bookings cancel far more (median lead time: 45 days not-cancelled vs 113 days cancelled) |
| 2 | `deposit_type` | "Non Refund" paradoxically drives highest cancellation (99.4%); "No Deposit" has moderate risk (28%) |
| 3 | `previous_cancellations` | Strong positive correlation – past behaviour predicts future |
| 4 | `total_of_special_requests` | Negative correlation – guests with requests are committed |
| 5 | `required_car_parking_spaces` | Parking requests → lower cancellation (committed traveller) |

Top correlated numerics (Pearson r with is_canceled):
- `lead_time`: +0.293
- `room_mismatch`: −0.248
- `total_of_special_requests`: −0.235
- `required_car_parking_spaces`: −0.196
- `booking_changes`: −0.144

## 3. Top 3 Highest Cancellation Risk Characteristics
1. **Non-Refundable deposit** – 99.4% cancellation rate (guests book speculatively then cancel)
2. **Very long lead time (>180 days)** – 55–68% cancellation rate; plans change over months
3. **Groups market segment / Online TA** – Groups: 61% cancel; booking through OTAs reduces commitment

## 4. Top 3 Lowest Cancellation Risk Characteristics
1. **Direct / Complementary bookings** – 13–15% cancellation; committed guests with real need
2. **Short lead time (0–7 days)** – only 11% cancellation; last-minute bookings almost never cancel
3. **High special requests + parking** – guests who invest effort in booking details rarely cancel

## 5. Natural Segments (Business vs Leisure)
- **Business travellers**: Contract/Corporate channel, short stays, weekday arrivals, low ADR variance → ~19% cancel rate
- **Leisure travellers**: OTA bookings, longer stays, Resort Hotel, seasonal peaks (summer) → ~37% cancel rate
- **Transient high-risk**: Online TA, non-refundable deposits, long lead time, no prior history → 60%+ cancel rate
- **Weekend arrivals** cancel more (40.1%) than weekday (35.6%), suggesting leisure travel is higher risk

## 6. Data Cleaning Required Before Modelling

| Issue | Count | Action |
|-------|-------|--------|
| `company` NaN | 112,593 (94.3%) | Fill with 0 — no corporate account |
| `agent` NaN | 16,340 (13.7%) | Fill with 0 — direct booking |
| `country` NaN | 488 (0.4%) | Fill with "Unknown" |
| `children` NaN | 4 (0.003%) | Fill with 0 |
| Duplicate rows | 31,994 | Drop duplicates |
| Zero-guest bookings (adults+children+babies = 0) | 180 | Drop — data errors |
| Zero-night stays | 715 | Drop — data errors |
| Negative ADR | 1 | Drop or correct |
| Extreme ADR outliers (>99th pct = ~$211) | 3,793 | Cap at 99th percentile |
| `reservation_status` leakage | — | **Drop before modelling** — directly encodes outcome |

## 7. Recommended New Features for Modelling

| Feature | Definition | Rationale |
|---------|-----------|-----------|
| `room_mismatch` | reserved_room_type ≠ assigned_room_type | Guests assigned different room cancel far less (5.4% vs 41.6%) |
| `total_nights` | weekend_nights + week_nights | Total stay length signals commitment |
| `lead_time_bin` | 0-7, 8-30, 31-90, 91-180, 181-365, 365+ days | Non-linear relationship with cancellation |
| `has_special_request` | total_of_special_requests > 0 (binary) | Binary commitment signal |
| `pct_previously_cancelled` | prev_cancelled / (prev_cancelled + prev_not_cancelled) | Rate vs raw count is more informative |
| `is_weekend_arrival` | arrival day is Friday or Saturday | Leisure signal |
| `adr_per_night` | adr / total_nights | Normalised price signal |
| `deposit_x_lead` | Non-Refund × lead_time_bin interaction | Risk compounds when both are high |
| `is_high_risk_segment` | Groups or Online TA flag | Direct encoding of high-cancel segments |
| `net_changes` | booking_changes > 0 flag | Active engagement with booking = lower cancel |
