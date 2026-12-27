"""Reproducible simulated policy snapshots. No insurer/customer records are used."""
import numpy as np
import pandas as pd


def generate(seed=42, rows_per_month=1800):
    rng = np.random.default_rng(seed)
    frames = []
    policy_offset = 0
    for month_no, snapshot in enumerate(pd.date_range("2024-01-01", "2025-10-01", freq="MS")):
        n = rows_per_month
        product = rng.choice(["term", "endowment", "unit_linked"], n, p=[.50, .35, .15])
        channel = rng.choice(["digital", "agency", "bank"], n, p=[.3, .45, .25])
        pay_frequency = rng.choice(["monthly", "quarterly", "annual"], n, p=[.53, .27, .20])
        tenure = rng.integers(1, 85, n)
        premium = np.round(np.exp(rng.normal(9.8, .75, n)) * np.where(product == "unit_linked", 1.5, 1), 2)
        auto_pay = rng.binomial(1, np.where(channel == "digital", .65, .43))
        latent_stress = rng.normal(0, 1, n) + .014 * month_no
        missed = np.clip(rng.poisson(np.exp(-1.35 + .65 * latent_stress - .5 * auto_pay)), 0, 4)
        failed = np.clip(rng.poisson(np.exp(-1.6 + .55 * latent_stress)), 0, 4)
        days_since_pay = np.clip(np.round(12 + 18 * (pay_frequency == "quarterly") + 58 * (pay_frequency == "annual") + 9 * missed + rng.normal(0, 10, n)), 0, 365).astype(int)
        complaints = np.clip(rng.poisson(np.exp(-2.2 + .35 * latent_stress)), 0, 4)
        contacts = np.clip(rng.poisson(np.exp(.05 - .25 * latent_stress + .2 * (channel == "digital"))), 0, 10)
        engagement = np.clip(rng.beta(2.5, 2.3, n) - .07 * latent_stress, 0, 1)
        # Lapse risk arises from observable features, latent stress, noise and a mild drift.
        # This is a simulation, not an estimate of actual insurer lapse rates.
        logit = (-2.75 + .62 * missed + .32 * failed + .42 * complaints - .47 * auto_pay
                 - .78 * engagement - .12 * contacts + .47 * (tenure < 12)
                 + .33 * (product == "unit_linked") + .29 * (channel == "agency")
                 + .0025 * days_since_pay + .60 * latent_stress + .018 * month_no
                 + .11 * missed * (1 - auto_pay))
        risk = 1 / (1 + np.exp(-logit))
        lapse = rng.binomial(1, risk)
        event_days = rng.integers(1, 91, n)
        event_date = pd.Series(snapshot + pd.to_timedelta(event_days, unit="D")).where(lapse == 1)
        # Some information is missing at the snapshot. Do not fill using future values.
        engagement[rng.random(n) < .045] = np.nan
        frame = pd.DataFrame({
            "policy_id": [f"P{i:06d}" for i in range(policy_offset, policy_offset + n)],
            "snapshot_date": snapshot,
            "product": product,
            "channel": channel,
            "pay_frequency": pay_frequency,
            "tenure_months": tenure,
            "annual_premium_inr": premium,
            "auto_pay": auto_pay,
            "missed_payments_180d": missed,
            "failed_debits_90d": failed,
            "days_since_payment": days_since_pay,
            "complaints_180d": complaints,
            "service_contacts_90d": contacts,
            "digital_engagement_score": engagement.round(4),
            "lapse_90d": lapse,
            "lapse_date": event_date,
        })
        frames.append(frame)
        policy_offset += n
    return pd.concat(frames, ignore_index=True)
