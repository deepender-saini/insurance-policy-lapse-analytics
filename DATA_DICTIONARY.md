# Data dictionary

Source: entirely synthetic monthly policy snapshots from Jan 2024 through Oct 2025. One row per unique simulated policy. The hypothetical observation time extends 90 days beyond the final snapshot, so labels are mature in the simulation.

| Column | Type | Definition | Role |
|---|---|---|---|
| policy_id | string | Unique artificial policy key | ID only |
| snapshot_date | date | Monthly as-of date used to anchor historical and future windows | Split/aggregation |
| product | category | Term, endowment or unit-linked | Feature |
| channel | category | Digital, agency or bank | Feature |
| pay_frequency | category | Monthly, quarterly or annual | Feature |
| tenure_months | integer | Months active before snapshot | Feature |
| annual_premium_inr | numeric | Simulated annualized premium in INR, not claims or cash value | Feature/scenario |
| auto_pay | binary | Auto-pay enabled at snapshot | Feature |
| missed_payments_180d | integer | Simulated payment misses in prior 180 days | Feature |
| failed_debits_90d | integer | Simulated failed payment attempts in prior 90 days | Feature |
| days_since_payment | integer | Simulated days since last payment, consistent with pay-frequency patterns | Feature |
| complaints_180d | integer | Simulated complaint count in previous 180 days | Feature |
| service_contacts_90d | integer | Simulated logged service contacts in prior 90 days | Feature |
| digital_engagement_score | float, nullable | 0–1 simulated engagement score; some values deliberately missing | Feature |
| lapse_90d | binary | 1 if simulated policy lapse occurs within 1–90 days after snapshot | Target only |
| lapse_date | date, nullable | Artificial future event date, populated only for simulated lapses | Audit only |

## Modeling interpretation

The simulation's data-generating process contains latent stress, random event draw, non-linear relationships and mild time drift. The learner does not have access to the latent variable or the simulated ground-truth probabilities. This avoids trivial perfect performance and supports a useful out-of-time evaluation exercise.

Values do not represent actual lapse rates, premiums, insurer economics, or demographics.
