"""Run simulation, SQL KPI reporting, chronological validation and retention scenario."""
from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

from src.simulation import generate
from src.model import split, train_and_score, TARGET, FEATURES

ROOT = Path(__file__).resolve().parent


def retention_scenario(holdout, scores, contact_cost=125, margin_rate=.30,
                       relative_lapse_reduction=.15, monthly_capacity=200):
    """Prioritize each monthly cohort using a hypothetical benefit/cost scenario.

    Assumptions only: risk estimate is not an uplift estimate; intervention effect is
    not learned, and there is no claim of actual prevented lapse or insurer ROI.
    """
    columns = ["policy_id", "snapshot_date", "product", "channel",
               "annual_premium_inr", "missed_payments_180d", TARGET]
    ranked = holdout[columns].copy()
    ranked["estimated_lapse_risk"] = scores
    ranked["scenario_net_value_inr"] = (
        ranked.estimated_lapse_risk * ranked.annual_premium_inr * margin_rate
        * relative_lapse_reduction - contact_cost
    )
    # Choose among positive scenario values, enforcing a separate monthly cap.
    selected = (
        ranked.loc[ranked.scenario_net_value_inr > 0]
        .sort_values(["snapshot_date", "scenario_net_value_inr"], ascending=[True, False])
        .groupby("snapshot_date", group_keys=False)
        .head(monthly_capacity)
    )
    totals = selected.groupby("snapshot_date").agg(
        selected=("policy_id", "count"),
        avg_risk=("estimated_lapse_risk", "mean"),
        observed_lapses=(TARGET, "sum"),
        modeled_margin_net_inr=("scenario_net_value_inr", "sum"),
    ).reset_index()
    return selected, totals


def write_decile_chart(risk_summary, destination):
    """Compact, dependency-free SVG for the GitHub README."""
    width, height = 720, 350
    top, bottom, left = 62, 270, 66
    max_rate = max(risk_summary.predicted_risk.max(), risk_summary.observed_lapse_rate.max())
    y_max = np.ceil(max_rate * 10) / 10
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" rx="12" fill="#ffffff"/>',
             '<text x="24" y="28" font-family="Arial,sans-serif" font-size="19" fill="#183143" font-weight="700">Lapse risk by holdout score decile</text>',
             '<text x="24" y="48" font-family="Arial,sans-serif" font-size="11" fill="#596e7f">Synthetic test records | low risk → high risk | 90-day outcome</text>']
    for tick in np.linspace(0, y_max, 6):
        y = bottom - tick / y_max * (bottom - top)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="694" y2="{y:.1f}" stroke="#dbe3e8"/>')
        parts.append(f'<text x="54" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11" fill="#596e7f">{tick:.0%}</text>')
    for row in risk_summary.itertuples():
        x = left + 12 + (row.risk_band - 1) * 62
        for i, (v, color) in enumerate([(row.predicted_risk, "#2b7bba"), (row.observed_lapse_rate, "#d08b37")]):
            h = v / y_max * (bottom - top)
            parts.append(f'<rect x="{x+i*20}" y="{bottom-h:.1f}" width="17" height="{h:.1f}" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x+18}" y="{bottom+17}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" fill="#334b5c">{row.risk_band}</text>')
    parts += [
        '<rect x="220" y="310" width="14" height="14" rx="2" fill="#2b7bba"/>',
        '<text x="240" y="321" font-family="Arial,sans-serif" font-size="12" fill="#334b5c">Mean predicted risk</text>',
        '<rect x="398" y="310" width="14" height="14" rx="2" fill="#d08b37"/>',
        '<text x="418" y="321" font-family="Arial,sans-serif" font-size="12" fill="#334b5c">Observed lapse rate</text>',
        '</svg>']
    destination.write_text("\n".join(parts) + "\n")


def main():
    reports = ROOT / "reports"
    data = ROOT / "data"
    reports.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    all_data = generate()
    all_data.to_csv(data / "policy_snapshots.csv", index=False)
    train, valid, test = split(all_data)
    winner, validation, holdout_metrics, scores, model = train_and_score(train, valid, test)
    # Calibration reporting, not recalibration or retuning on holdout labels.
    scored = pd.DataFrame({"risk": scores, "label": test[TARGET].to_numpy()})
    scored["risk_band"] = pd.qcut(scored.risk, 10, labels=False, duplicates="drop") + 1
    risk_summary = scored.groupby("risk_band").agg(
        policies=("label", "size"), predicted_risk=("risk", "mean"), observed_lapse_rate=("label", "mean")
    ).reset_index()
    risk_summary.to_csv(reports / "risk_deciles.csv", index=False, float_format="%.6f")
    write_decile_chart(risk_summary, reports / "risk_deciles.svg")

    sensitivity = []
    for effect in [.05, .10, .15, .20]:
        for cost in [75, 125, 250]:
            subset, _ = retention_scenario(test, scores, contact_cost=cost,
                                           relative_lapse_reduction=effect)
            sensitivity.append({"hypothetical_relative_lapse_reduction": effect,
                                "contact_cost_inr": cost, "selected": len(subset),
                                "illustrative_scenario_net_inr": subset.scenario_net_value_inr.sum()})
    pd.DataFrame(sensitivity).to_csv(reports / "scenario_sensitivity.csv", index=False, float_format="%.2f")
    queue, monthly = retention_scenario(test, scores)
    queue.drop(columns=[TARGET]).to_csv(data / "retention_queue.csv", index=False, float_format="%.6f")
    monthly.to_csv(reports / "retention_scenario.csv", index=False, float_format="%.4f")
    with sqlite3.connect(":memory:") as connection:
        all_data.to_sql("policy_snapshots", connection, index=False)
        cohort = pd.read_sql_query((ROOT / "sql/cohort_kpis.sql").read_text(), connection)
        trend = pd.read_sql_query((ROOT / "sql/cohort_trend.sql").read_text(), connection)
    cohort.to_csv(data / "cohort_kpis.csv", index=False)
    trend.to_csv(reports / "cohort_trend.csv", index=False)

    metrics = {
        "data_origin": "Synthetic simulation; no insurer records.",
        "snapshot_rows": len(all_data),
        "target_horizon_days": 90,
        "train": {"start": str(train.snapshot_date.min().date()), "end": str(train.snapshot_date.max().date()),
                  "n": len(train), "prevalence": float(train[TARGET].mean())},
        "validation_period": {"start": str(valid.snapshot_date.min().date()), "end": str(valid.snapshot_date.max().date())},
        "test_period": {"start": str(test.snapshot_date.min().date()), "end": str(test.snapshot_date.max().date())},
        "selection_metric": "validation average precision",
        "selected_model": winner,
        "validation": validation,
        "holdout": holdout_metrics,
        "no_skill_holdout": {"average_precision": float(test[TARGET].mean()),
                             "roc_auc": .5,
                             "constant_train_rate_brier": float(np.mean((test[TARGET] - train[TARGET].mean()) ** 2))},
        "retention_scenario": {
            "monthly_contact_cap": 200, "contact_cost_inr": 125,
            "gross_margin_fraction": .30, "hypothetical_relative_lapse_reduction": .15,
            "selected_total": len(queue),
            "mean_selected_risk": float(queue.estimated_lapse_risk.mean()),
            "selected_observed_lapses": int(queue[TARGET].sum()),
            "selected_scenario_net_inr": float(queue.scenario_net_value_inr.sum()),
            "note": "Illustrative scenario, not realized savings or a causal estimate.",
        }
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
