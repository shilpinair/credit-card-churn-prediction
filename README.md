# Credit Card Churn Prediction

Predicting which credit-card customers are likely to attrite, so the bank can intervene before they leave. **Recall is the primary metric**: missing a churner costs the customer relationship, while a false alarm only costs a retention offer.

Originally completed as a Great Learning / UT Austin AIML course project in 2025, then cleaned and re-run end-to-end for this repo (verified 2026-12-31, ~7¾ minutes on CPU; re-run metrics identical to the original).

## Approach

- 10,127 customers, 16.07% attrited. EDA, missing-value imputation (education/marital status), one-hot encoding, train/validation/test split.
- Six model families (logistic regression, decision tree, random forest, AdaBoost, gradient boosting, XGBoost) each trained three ways: original imbalanced data, SMOTE-oversampled, and random-undersampled.
- Hyperparameter tuning (randomised search, recall-scored) for XGBoost, AdaBoost and gradient boosting on original and undersampled data; final selection by validation recall, then a single test-set evaluation.
- Strongest churn signals: total transaction count/amount, revolving balance, inactivity months, contact frequency, and number of relationships with the bank.

## Results

Final model: XGBoost trained on undersampled data (highest validation recall, 0.994 in the original run).

| Run | Test accuracy | Test recall | Test precision | Test F1 |
|---|---|---|---|---|
| Original course run | 0.798 | 0.991 | 0.442 | 0.612 |
| Re-run 2026-12-31 | 0.798 | 0.991 | 0.442 | 0.612 |

The trade-off is deliberate: near-total churner capture at the cost of many false alarms (precision ~0.44). Whether that is worth it depends on the cost of a retention offer vs the value of a retained customer — the notebook's business-insights section discusses segmentation and targeting to make the offers cheaper.

## Data

`data/credit_card_churn.csv` — 10,127 rows × 20 columns, course-provided (the widely circulated Thera Bank / Kaggle credit-card churn dataset: demographics, card category, tenure, inactivity, contacts, credit limit, balances and transaction behaviour, with `Attrition_Flag` as target). The `CLIENTNUM` identifier column was removed before publication; the notebook dropped it before modelling anyway. The dataset's original license/redistribution terms should be confirmed before reuse beyond this portfolio context.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook credit_card_churn_prediction.ipynb
```

Python 3.10–3.12. Run cells top to bottom; the notebook reads `data/credit_card_churn.csv` by relative path. The six randomised tuning searches make a full run take ~8 minutes on CPU.

## Files

- `credit_card_churn_prediction.ipynb` — EDA, modelling, tuning and business insights
- `data/credit_card_churn.csv` — course dataset with identifier column removed
- `requirements.txt` — pinned dependencies (verified 2026-12-31)

## License

MIT — see [LICENSE](LICENSE). The dataset in `data/` is not covered by this license; its original license should be confirmed before redistribution.
