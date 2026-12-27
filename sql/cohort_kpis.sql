-- SQLite syntax. All rates use fully matured 90-day labels.
-- Parameters: replace the table "policy_snapshots" with your own aggregate view.
SELECT
    strftime('%Y-%m', snapshot_date) AS cohort_month,
    product,
    channel,
    COUNT(*) AS policies,
    SUM(lapse_90d) AS lapses_90d,
    ROUND(100.0 * AVG(lapse_90d), 2) AS lapse_rate_pct,
    ROUND(SUM(annual_premium_inr), 2) AS annual_premium_inr,
    ROUND(SUM(CASE WHEN lapse_90d = 1 THEN annual_premium_inr ELSE 0 END), 2)
        AS annual_premium_at_risk_proxy_inr,
    ROUND(100.0 * AVG(auto_pay), 2) AS auto_pay_pct,
    ROUND(AVG(missed_payments_180d), 2) AS avg_missed_payments
FROM policy_snapshots
GROUP BY cohort_month, product, channel
ORDER BY cohort_month, product, channel;
