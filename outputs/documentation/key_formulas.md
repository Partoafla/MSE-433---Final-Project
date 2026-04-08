# Key Mathematical Formulas — Hotel Overbooking Optimizer
MSE 433 Individual Project

---

## 1. Logistic Regression Model

**Cancellation Probability:**

$$P(\text{cancel}_i) = \frac{1}{1 + e^{-z_i}}$$

**Linear Predictor:**

$$z_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \cdots + \beta_n x_{in}$$

**Plain text (Word-compatible):**
```
P(cancel_i) = 1 / (1 + exp(-z_i))

z_i = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

**Where:**
- `P(cancel_i)` — predicted probability that booking *i* results in a cancellation
- `z_i` — log-odds (linear combination of features for booking *i*)
- `β₀` — intercept (baseline log-odds of cancellation)
- `βⱼ` — coefficient for feature *j* (learned from 86,638 historical bookings)
- `xᵢⱼ` — value of feature *j* for booking *i* (e.g., lead time, deposit type, market segment)

The sigmoid function maps the unbounded linear predictor to a probability in (0, 1), enabling calibrated probability estimates rather than binary classification.

---

## 2. Monte Carlo Simulation

**Bernoulli Trial (per booking):**

$$\text{show\_up}_i \sim \text{Bernoulli}(1 - p_i), \quad i = 1, \ldots, n$$

**Total Simulated Arrivals (one run):**

$$A = \sum_{i=1}^{n} \text{show\_up}_i$$

**Plain text (Word-compatible):**
```
show_up_i ~ Bernoulli(1 - p_i),   for i = 1, ..., n

A = Σ show_up_i   (summed over all n bookings)
```

**Where:**
- `p_i` — predicted cancellation probability for booking *i* from the logistic regression model
- `1 - p_i` — probability that booking *i* results in an arrival (guest shows up)
- `show_up_i ∈ {0, 1}` — indicator variable: 1 if guest arrives, 0 if cancelled
- `A` — total number of guests who arrive on a given night
- `n` — total number of bookings on hand

Each simulation run independently draws `n` Bernoulli trials, one per booking. Running 1,000 independent simulations produces a full empirical distribution of possible arrival counts, capturing uncertainty arising from individual cancellation decisions.

---

## 3. Revenue, Penalty, and Profit

**Revenue** (guests who arrive and can be accommodated):

$$R = \text{ADR} \times \min(A,\ C)$$

**Penalty** (guests who arrive but exceed total accepted bookings):

$$P = \text{penalty\_cost} \times \max(0,\ A - (C + k))$$

**Profit** (for a single simulation run):

$$\pi = R - P$$

**Plain text (Word-compatible):**
```
R = ADR × min(A, C)

P = penalty_cost × max(0, A - (C + k))

π = R - P
```

**Where:**
- `ADR` — Average Daily Rate (revenue per occupied room per night, $)
- `A` — simulated arrivals for that run
- `C` — hotel room capacity (hard ceiling on rooms that can be sold)
- `k` — overbooking buffer level (number of extra bookings accepted beyond capacity)
- `C + k` — total bookings accepted; arrivals above this threshold must be walked
- `penalty_cost` — cost per bumped guest (compensation, relocation, and reputational loss, $)
- `π` — realized profit for one simulated night

`min(A, C)` caps revenue at capacity — the hotel cannot sell more rooms than it has. `max(0, A - (C + k))` counts only guests who arrive beyond the total accepted booking limit, who must be relocated at the hotel's expense.

---

## 4. Optimization Objective

**Expected Profit across Monte Carlo runs:**

$$E[\pi(k)] = \frac{1}{S} \sum_{s=1}^{S} \pi_s(k)$$

**Optimization problem:**

$$k^* = \arg\max_{k \in \{0, 1, \ldots, k_{\max}\}} E[\pi(k)]$$

**Expanded form:**

$$k^* = \arg\max_{k} \left( E\bigl[\text{ADR} \times \min(A, C)\bigr] - E\bigl[\text{penalty\_cost} \times \max(0, A - C - k)\bigr] \right)$$

**Plain text (Word-compatible):**
```
E[π(k)] = (1/S) × Σ πₛ(k)   over s = 1 to S

k* = argmax  E[π(k)]
      k ∈ {0,...,k_max}
```

**Where:**
- `k` — overbooking buffer level being tested (integer, bookings above capacity)
- `k*` — optimal overbooking level that maximises expected profit
- `k_max` — maximum overbooking level considered (default: 25)
- `S` — number of Monte Carlo simulation runs (default: 500–1,000)
- `πₛ(k)` — profit in simulation run *s* under overbooking level *k*
- `E[π(k)]` — expected (average) profit over all simulation runs for level *k*

The optimization evaluates all integer overbooking levels from 0 to `k_max` and selects the one with highest average profit. This exhaustive search is tractable because `k_max` is small (≤ 50) and each evaluation reuses the same pre-simulated arrival array.

---

## 5. Model Evaluation Metrics (Reference)

**Brier Score** (probability calibration quality, lower = better):

$$BS = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$

**ROC-AUC** (discrimination ability, higher = better):

$$\text{AUC} = P\bigl(\hat{p}_{\text{cancel}} > \hat{p}_{\text{not-cancel}}\bigr)$$

**Achieved values:** Brier Score = 0.1407 (FAIR calibration), ROC-AUC = 0.8296

**Where:**
- `p_i` — predicted cancellation probability for booking *i*
- `y_i ∈ {0, 1}` — actual outcome (1 = cancelled, 0 = stayed)
- `N` — number of bookings in the test set

Brier score is prioritised over accuracy in this project because the downstream Monte Carlo simulation requires well-calibrated probabilities, not just correct binary classifications.

---

*Generated for MSE 433 Individual Project — Hotel Overbooking Optimization*
