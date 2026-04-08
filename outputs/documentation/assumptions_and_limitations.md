# Assumptions and Limitations — Hotel Overbooking Optimizer
MSE 433 Individual Project

---

## Modeling Assumptions

### Logistic Regression

- **Independence of bookings.** Each guest's cancellation decision is treated as independent of all others. In reality, group bookings, families, and corporate accounts may cancel together, inflating or deflating the actual arrival count relative to the model's prediction.
- **Stationarity of cancellation patterns.** The model is trained on 2015–2017 data and assumes that the statistical relationships between booking features (lead time, deposit type, market segment) and cancellation outcomes remain stable over time. Significant shifts in consumer behaviour — such as those driven by technology, distribution channel changes, or post-pandemic travel norms — would reduce prediction accuracy.
- **Linearity in log-odds space.** Logistic regression assumes that each feature contributes additively to the log-odds of cancellation. Non-linear interactions (e.g., a long lead time being especially risky only for refundable deposits) are not explicitly modelled, though one-hot encoding of categorical features partially mitigates this.
- **No data leakage from future information.** Features are restricted to information available at the time of booking. The preprocessing pipeline (StandardScaler inside an sklearn Pipeline) ensures that scaling parameters are fit on training data only.

---

## Simulation Assumptions

- **Independent Bernoulli trials.** Each booking's show-up outcome is drawn independently from a Bernoulli distribution parameterised by `(1 − pᵢ)`. This ignores correlated cancellations within groups, families, or corporate accounts travelling together, which would increase the variance of actual arrival counts beyond what the simulation captures.
- **Calibrated probabilities.** The simulation assumes that the logistic regression's predicted probabilities accurately reflect true cancellation risk (i.e., a booking with `p = 0.30` truly has a 30% chance of cancellation). The model's Brier Score of 0.1407 indicates *fair* calibration; some systematic over- or under-confidence in specific segments may propagate into the simulation.
- **Historical patterns apply to future bookings.** The per-booking probabilities fed into the simulation are derived from historical segment patterns. Structural changes in the booking mix (e.g., a surge in OTA bookings or a shift toward non-refundable rates) not reflected in the 2015–2017 data would require re-training the underlying model.
- **No external shocks.** The simulation does not model low-probability, high-impact events (pandemics, economic crises, natural disasters, or major local events) that could cause mass cancellations or, conversely, unexpected demand spikes. Results should be interpreted under normal operating conditions.
- **Fixed booking mix within a scenario.** The dashboard treats the booking mix percentages (% refundable, % business travellers, etc.) as fixed for the entire reservation pool. In practice, the mix may evolve as the arrival date approaches and late bookings alter the portfolio composition.

---

## Optimization Assumptions

- **Fixed penalty cost.** The model uses a single, user-specified penalty value (default: $300) per bumped guest. In reality, the cost of walking a guest varies by hotel tier, local alternative availability, time of relocation, and reputational damage, which is difficult to quantify uniformly.
- **Linear penalty scaling.** Penalty cost is assumed to scale linearly with the number of bumped guests. In practice, walking many guests simultaneously (e.g., during a large event) may incur disproportionately higher costs due to limited alternative accommodation and compounded reputational harm.
- **Revenue from occupied rooms only.** The revenue model counts only room-night revenue (`ADR × min(A, C)`). Ancillary revenue streams — food and beverage, spa, parking, and upsells — are excluded. This causes the model to slightly underestimate the true value of an additional occupied room, which would shift the optimal overbooking level marginally higher.
- **Constant ADR.** The model assumes a fixed Average Daily Rate across all rooms and all arrivals. Dynamic pricing strategies, tiered room categories, and last-minute rate adjustments are not reflected. Hotels practising revenue management (dynamic pricing) would need to supply a demand-weighted average ADR as an approximation.
- **Hard capacity constraint.** The hotel's physical room count is treated as an inviolable ceiling. The model does not account for temporary capacity expansion strategies such as suite conversions, partner-hotel arrangements, or overflow accommodation agreements, which would change the penalty-triggering threshold.
- **Integer overbooking levels only.** The optimization searches over integer values of the overbooking buffer `k ∈ {0, 1, …, k_max}`. Fractional policies (e.g., accept 2.5 extra bookings on average across multiple nights) are not considered.

---

## Limitations

### Data and Generalizability

- **Geographic scope.** The model was trained exclusively on data from two Portuguese resort and city hotels (2015–2017). Cancellation rates, lead-time distributions, and booking-channel mix may differ substantially in other regions, hotel categories (budget vs. luxury), and cultural contexts. Results should be validated against local historical data before deployment.
- **Temporal scope.** The training period predates the widespread adoption of flexible cancellation policies triggered by COVID-19 (2020–2022) and the subsequent recovery period. Post-pandemic traveller behaviour — including increased preference for flexible bookings — may not be captured by the current model coefficients.
- **Two-hotel dataset.** With only two properties represented, the model cannot distinguish between property-specific effects (location, brand, amenities) and general booking-behaviour patterns. A multi-property dataset would improve robustness.

### Model Design

- **Aggregate scenario simulation.** The dashboard uses user-supplied booking-mix sliders to construct a synthetic probability array rather than scoring real individual bookings through the logistic regression pipeline. This design choice makes the tool accessible without requiring live booking data, but introduces approximation error relative to booking-level predictions.
- **Additive adjustment model.** The mapping from booking-mix sliders to cancellation probabilities uses additive linear adjustments (e.g., +0.15 per 100% refundable bookings) derived from EDA findings. These adjustments are heuristic and do not capture feature interactions or non-linear effects that the trained logistic regression model would handle automatically.
- **No group-cancellation correlation.** The independence assumption in Bernoulli trials underestimates tail risk in portfolios with a high proportion of group bookings. A group of 20 rooms that cancels together is treated as 20 independent 50% cancellations rather than one correlated binary event.
- **No dynamic competitor or demand effects.** The model does not account for competitor pricing, local events, or real-time demand signals that would inform whether displaced guests can be easily re-accommodated and what the true reputational cost of walking a guest is on a given night.
- **Conservative bias in high-uncertainty scenarios.** When cancellation rates are high and arrival variance is large, the optimizer tends toward zero additional bookings (no overbooking). This is financially conservative but may forgo revenue recoverable by a more sophisticated stochastic model that penalizes variance explicitly (e.g., mean-variance optimization or a risk-adjusted objective).

### Operational Scope

- **Single-night, single-property model.** Each dashboard run optimizes for a single night's booking policy in isolation. Portfolio-level decisions across multiple dates, cross-night dependencies (guests extending stays, rollovers), and multi-property allocations are outside the current scope.
- **No real-time data integration.** The dashboard requires manual input of booking mix parameters. Integration with a property management system (PMS) for live booking-level scoring would substantially improve accuracy and reduce the burden on the revenue manager.

---

*Generated for MSE 433 Individual Project — Hotel Overbooking Optimization*
