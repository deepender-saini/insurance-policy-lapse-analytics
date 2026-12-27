-- Compare matured monthly lapse rates with the prior month.
-- Three-month rolling rate uses pooled events / pooled policies (not a mean of rates).
WITH monthly AS (
    SELECT
        strftime('%Y-%m', snapshot_date) AS cohort_month,
        product,
        COUNT(*) AS policies,
        SUM(lapse_90d) AS lapses
    FROM policy_snapshots
    GROUP BY cohort_month, product
), windows AS (
    SELECT
        cohort_month,
        product,
        policies,
        lapses,
        1.0 * lapses / NULLIF(policies, 0) AS rate,
        LAG(1.0 * lapses / NULLIF(policies, 0)) OVER (
            PARTITION BY product ORDER BY cohort_month
        ) AS prev_month_rate,
        SUM(lapses) OVER (
            PARTITION BY product ORDER BY cohort_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_lapses,
        SUM(policies) OVER (
            PARTITION BY product ORDER BY cohort_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_policies
    FROM monthly
)
SELECT cohort_month, product, policies, lapses,
       ROUND(rate * 100, 2) AS lapse_rate_pct,
       ROUND((rate - prev_month_rate) * 100, 2) AS change_vs_prior_month_pp,
       ROUND(100.0 * rolling_lapses / NULLIF(rolling_policies, 0), 2) AS rolling_3month_rate_pct
FROM windows
ORDER BY cohort_month, product;
