# Hotel Overbooking Optimizer – Dashboard

An interactive Streamlit dashboard that recommends optimal overbooking levels
for hotel revenue managers using Monte Carlo simulation.

## How to Run

From the **project root** directory:

```bash
streamlit run src/dashboard.py
```

The app opens at `http://localhost:8501` in your browser.

## What It Does

1. You describe your booking portfolio (capacity, ADR, penalty cost, booking mix)
2. The app maps your inputs to cancellation probabilities using patterns from
   86,638 historical bookings
3. Monte Carlo simulation (1,000 runs) produces a full arrival distribution
4. Expected-profit optimization finds the overbooking level that maximises profit

## Sample Scenarios to Try

### 🔴 High-Risk Weekend
- Select **"High-Risk Weekend"** from the Quick Scenario dropdown
- 60% refundable, 50% weekend arrivals, 30% long lead time
- **Expected result:** Low or zero overbooking — cancellations are unpredictable

### 🟢 Low-Risk Weekday
- Select **"Low-Risk Weekday"** from the Quick Scenario dropdown
- 60% business travellers, 40% short lead time
- **Expected result:** High overbooking (15–20 rooms) — guests reliably show up

### 🟡 Balanced Mix
- Select **"Balanced Mix"** from the Quick Scenario dropdown
- Typical hotel portfolio with mixed channels
- **Expected result:** Moderate overbooking (4–8 rooms)

## Project Structure

```
├── src/
│   ├── dashboard.py          ← Streamlit app (this file)
│   ├── monte_carlo.py        ← Simulation engine
│   ├── logistic_regression.py
│   ├── data_cleaning.py
│   └── eda.py
├── data/
│   ├── hotel_bookings.csv
│   └── hotel_bookings_clean.csv
├── models/
│   └── logistic_regression_pipeline.pkl
├── outputs/
│   ├── model/
│   │   ├── predictions_full.csv
│   │   └── segment_summary.csv
│   ├── simulation/
│   └── eda/
└── requirements.txt
```

## Requirements

```
pip install -r requirements.txt
```
