import unittest
import numpy as np
import pandas as pd
from src.simulation import generate
from src.model import split, FEATURES, TARGET, evaluate
from run import retention_scenario

class TestWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate(rows_per_month=50)

    def test_dataset_is_unique_and_labels_match_events(self):
        self.assertTrue(self.data.policy_id.is_unique)
        self.assertEqual(self.data[TARGET].sum(), self.data.lapse_date.notna().sum())
        events = self.data.dropna(subset=["lapse_date"])
        horizons = (events.lapse_date - events.snapshot_date).dt.days
        self.assertTrue(horizons.between(1, 90).all())

    def test_temporal_label_maturity(self):
        train, valid, test = split(self.data)
        self.assertLess(train.snapshot_date.max() + pd.Timedelta(days=90), valid.snapshot_date.min())
        self.assertLess(valid.snapshot_date.max() + pd.Timedelta(days=90), test.snapshot_date.min())
        self.assertFalse(set(train.policy_id) & set(test.policy_id))
        self.assertFalse(set(valid.policy_id) & set(test.policy_id))

    def test_no_label_or_identifiers_in_features(self):
        forbidden = {TARGET, "policy_id", "lapse_date", "snapshot_date"}
        self.assertTrue(forbidden.isdisjoint(FEATURES))

    def test_scenario_budget_positive_and_does_not_use_labels(self):
        _, _, test = split(self.data)
        risk = np.ones(len(test)) * .9
        chosen_1, _ = retention_scenario(test, risk, monthly_capacity=5)
        test2 = test.assign(lapse_90d=1-test[TARGET])
        chosen_2, _ = retention_scenario(test2, risk, monthly_capacity=5)
        self.assertEqual(chosen_1.policy_id.tolist(), chosen_2.policy_id.tolist())
        self.assertTrue((chosen_1.groupby("snapshot_date").size() <= 5).all())
        self.assertTrue((chosen_1.scenario_net_value_inr > 0).all())

    def test_perfect_ranking(self):
        metrics = evaluate([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], [.1, .2, .1, .3, .2, .9, .1, .2, .3, .2])
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["lift_at_top_10_pct"], 10.0)

if __name__ == "__main__":
    unittest.main()
