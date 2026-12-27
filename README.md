# Insurance Policy Lapse & Retention Analytics

**Portfolio case study · Python, SQL, machine learning, business intelligence**

An insurance retention analyst has limited capacity to contact policyholders. This project answers two related questions:

1. Which active policies are most likely to lapse within the next 90 days?
2. Which policies should a retention team prioritize when each outbound contact has a cost and monthly capacity is limited?

The emphasis is on data validation, out-of-time evaluation, risk ranking and decision-making—not simply maximizing a model's accuracy.

> **Data disclosure:** All data is simulated from scratch. IDs are artificial, and no insurer, policyholder or company records are included. The results demonstrate the workflow on synthetic data, not its performance in a production insurance business.

## Results at a glance

The project generates 39,600 monthly policy snapshots across 22 months, defines a 90-day lapse outcome and uses a chronological validation and holdout design. The implementation selects the model by **validation average precision**, without choosing a model or intervention thresholds using test labels.

| Metric | Chronological holdout |
|---|---:|
| Policies | 7,200 |
| Observed 90-day lapse rate | 12.82% (923 events) |
| Selected model | Regularized logistic regression |
| ROC-AUC | 0.752 |
| Average precision | 0.371 |
| No-skill average precision | 0.128 |
| Brier score (lower is better) | 0.099 |
| Precision among highest-risk 10% | 41.7% |
| Recall among highest-risk 10% | 32.5% |
| Lift among highest-risk 10% | 3.25× |

The highest-risk decile identifies approximately 3.25 times the event concentration of the overall holdout population. That is more relevant to a capacity-constrained retention campaign than a raw classification accuracy score.

![Predicted versus observed lapse rate in holdout score deciles](reports/risk_deciles.svg)

The later cohorts exhibit drift by construction. Higher observed than predicted rates warrant a calibration review before deploying this model in a real campaign. See the full [decile table](reports/risk_deciles.csv) and [validation and test metrics](reports/metrics.json).

## 1. Problem formulation

The unit of analysis is one active policy at a monthly snapshot date. The binary target is whether the policy lapses in the **following 90 days**. Predictor variables include payment behavior, tenure, product, distribution channel, auto-pay, complaints and digital engagement; they are defined as point-in-time observations available on or before the snapshot.

The simulation generates an event date for positive examples, not a production-scale customer history. Each simulated policy is unique; consequently, a real deployment with repeat snapshots would need additional checks for customer-level leakage and repeated observations.

The raw generated data contains no names, addresses, bank details, contact information or real policy numbers. The lapse_date, lapse_90d, and identifier are excluded from predictors.

### Time-based split

| Role | Snapshot dates | Records |
|---|---|---:|
| Training | Jan–Oct 2024 | 18,000 |
| Excluded gap | Nov 2024–Jan 2025 | 5,400 |
| Validation | Feb–Mar 2025 | 3,600 |
| Excluded gap | Apr–Jun 2025 | 5,400 |
| Test | Jul–Oct 2025 | 7,200 |

Gaps ensure all labels in the earlier period are mature before the next period begins. Preprocessing is fitted on training data only. The test set is scored only after validation-based model selection.

## 2. Data engineering and SQL

[src/simulation.py](src/simulation.py) creates a documented dataset with a fixed random seed. Some engagement values are intentionally unavailable to test missing-data handling.

[sql/cohort_kpis.sql](sql/cohort_kpis.sql) runs against a local SQLite database and generates monthly cohort metrics segmented by product and acquisition channel:

- policy counts and the matured 90-day lapse rate;
- annual premium exposure and annual premium associated with observed lapses, used only as a proxy;
- auto-pay penetration and historical missed payments.

The query uses explicit grouping and conditional aggregation. [sql/cohort_trend.sql](sql/cohort_trend.sql) adds a CTE with LAG and rolling window calculations for month-over-month change and a pooled three-month lapse rate. See [the actual cohort trend results](reports/cohort_trend.csv). The generated data/cohort_kpis.csv can be imported into Excel, Tableau or Power BI. The source schema is documented in [the data dictionary](DATA_DICTIONARY.md).

## 3. Modeling choices

The workflow compares a regularized logistic regression baseline with two gradient-boosted tree models of differing complexity. Numeric variables use median imputation and scaling; categorical variables use one-hot encoding that tolerates unseen categories. No target fields or post-snapshot information are used.

Validation average precision was chosen because the lapse class is a minority and useful ranking matters more than overall accuracy.

| Model | Validation ROC-AUC | Validation AP |
|---|---:|---:|
| Logistic regression | 0.763 | **0.374** |
| Regularized gradient boosting | 0.762 | 0.361 |
| Shallow gradient boosting | 0.759 | 0.363 |

The simpler logistic model won this simulation. A more complicated model is not necessarily more useful. The reported holdout metrics come from actual runs of the included scripts, using fixed random seeds.

## 4. Retention decision scenario

The score estimates lapse risk, **not the effect of a retention intervention**. An illustrative prioritization rule combines predicted lapse risk with an economic scenario:

    Scenario net value =
        predicted lapse probability
        × annual premium
        × illustrative gross margin fraction
        × hypothetical relative lapse reduction
        − contact cost

The baseline scenario assumes a 30% gross margin proxy, 15% relative reduction in lapse risk from an effective contact, INR 125 per contact, and at most 200 contacts per snapshot month. These are adjustable assumptions, not market benchmarks or calibrated treatment effects.

The run ranks positive-valued candidates within each monthly cohort and selects up to 200, producing 800 candidates in the four-month holdout period. 269 of those selected policies subsequently lapse in the simulated outcomes. The intervention was **not simulated as being performed**; that observed number is an evaluation on synthetic labels, not prevented losses.

The baseline scenario's aggregate estimated net value is approximately INR 295,519. This is a hypothetical decision aid, **not measured ROI or savings**. The [sensitivity table](reports/scenario_sensitivity.csv) illustrates how contact cost and assumed treatment efficacy change the scenario. A real campaign would require randomized treatment/control evaluation, calibration, suitability and compliance review, and actual economic inputs.

## 5. Reproduce the project

Python 3.10 or newer is recommended. SQLite is included in Python's standard library.

    python -m venv .venv
    # Linux/macOS:
    source .venv/bin/activate
    # Windows PowerShell instead: .venv/Scripts/Activate.ps1
    pip install -r requirements.txt
    python run.py
    python -m unittest discover -s tests -v

The tested environment used Python with pandas 2.2.3 and scikit-learn 1.8.0. Output files are deterministic for the pinned random seed, subject to numerical/library-version differences.

    .
    ├── README.md
    ├── DATA_DICTIONARY.md
    ├── requirements.txt
    ├── run.py
    ├── src/
    │   ├── simulation.py
    │   └── model.py
    ├── sql/
    │   ├── cohort_kpis.sql
    │   └── cohort_trend.sql
    ├── tests/
    │   └── test_workflow.py
    └── reports/
        ├── cohort_trend.csv
        ├── metrics.json
        ├── risk_deciles.csv
        ├── risk_deciles.svg
        ├── retention_scenario.csv
        └── scenario_sensitivity.csv

Running the project also generates these untracked local files:

- data/policy_snapshots.csv: simulation outputs, including labeled outcomes;
- data/cohort_kpis.csv: SQL reporting extract;
- data/retention_queue.csv: model-ranked positive-value candidate queue, with the outcome deliberately omitted.

Five unit tests verify unique keys, target/event consistency, the outcome-maturity gap, allowed predictor lists, budget constraints, and that intervention selection is unchanged if holdout labels are altered.

## 6. What I would investigate before production

- Replace simulated inputs with legally authorized data and a documented event definition (grace period, renewal, surrender and policy type).
- Reconcile exposures and premiums against core insurance systems.
- Use point-in-time feature joins, group-aware validation where policies repeat, and out-of-time model monitoring.
- Monitor calibration and drift by cohort, product and channel; investigate unequal error rates where appropriate.
- Use a randomized campaign experiment to estimate the actual relative reduction in lapse and incremental net economic value.
- Validate privacy, access controls, retention communication rules and model governance before release.

This is a learning artifact for analytics discussions and interview practice. It does not represent employer work or claim real-world business impact.
