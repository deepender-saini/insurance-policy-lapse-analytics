"""Time-aware evaluation and holdout scoring."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["product", "channel", "pay_frequency"]
NUMERIC = ["tenure_months", "annual_premium_inr", "auto_pay", "missed_payments_180d",
           "failed_debits_90d", "days_since_payment", "complaints_180d",
           "service_contacts_90d", "digital_engagement_score"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "lapse_90d"


def split(df):
    """Keep 90-day outcome-maturity gaps before validation and testing."""
    date = pd.to_datetime(df["snapshot_date"])
    return (
        df.loc[date.between("2024-01-01", "2024-10-01")].copy(),
        df.loc[date.between("2025-02-01", "2025-03-01")].copy(),
        df.loc[date.between("2025-07-01", "2025-10-01")].copy(),
    )


def make_pipeline(classifier):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", prep), ("model", classifier)])


def evaluate(y, score):
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(-score, kind="stable")
    k = max(1, int(np.ceil(len(y) * .10)))
    top = y[order[:k]]
    return {
        "n": int(len(y)), "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "precision_at_top_10_pct": float(top.mean()),
        "recall_at_top_10_pct": float(top.sum() / y.sum()),
        "lift_at_top_10_pct": float(top.mean() / y.mean()),
    }


def train_and_score(train, valid, test):
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, random_state=42),
        "gradient_boosting_regularized": HistGradientBoostingClassifier(
            learning_rate=.06, max_iter=140, max_leaf_nodes=15,
            min_samples_leaf=60, l2_regularization=5, random_state=42),
        "gradient_boosting_shallow": HistGradientBoostingClassifier(
            learning_rate=.08, max_iter=100, max_leaf_nodes=7,
            min_samples_leaf=80, l2_regularization=10, random_state=42),
    }
    validation = {}
    fitted = {}
    for name, classifier in candidates.items():
        model = make_pipeline(classifier)
        model.fit(train[FEATURES], train[TARGET])
        valid_score = model.predict_proba(valid[FEATURES])[:, 1]
        validation[name] = evaluate(valid[TARGET], valid_score)
        fitted[name] = model
    winner = max(validation, key=lambda k: validation[k]["average_precision"])
    # No holdout tuning and no training on holdout labels.
    score = fitted[winner].predict_proba(test[FEATURES])[:, 1]
    return winner, validation, evaluate(test[TARGET], score), score, fitted[winner]
