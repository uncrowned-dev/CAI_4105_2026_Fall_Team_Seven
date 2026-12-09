# Challenge 3: Rating Prediction (Recommender Systems)

Predict the rating (1 to 5) a user would give an item from past user-item ratings. The score is **RMSE** (lower is better).

## The data

- `challenge3_train.csv`: 7,500 ratings from 200 users on 200 items (`ID`, `user_id`, `item_id`, `rating`).
- `challenge3_test.csv`: 2,500 (user, item) pairs to predict (`ID`, `user_id`, `item_id`).
- Only 18.8% of the 200 × 200 user-item matrix has a rating. Every test user and item also appears in training.
- Ratings lean high: mean 3.92, and 71% are 4 or 5. Always predicting the mean gives RMSE of about 1.0.
- `ID` is a row label. It is not used as a predictor and is kept only to write `predictions.csv`.

## What is in this folder

| File | What it is |
|---|---|
| `challenge3_data_exploration.ipynb` | Rating distribution, user and item activity, sparsity, overlap between users and items, test coverage |
| `common.py` | Shared split, folds, scoring, and the bias baseline. Every model notebook imports it |
| `challenge3_baseline.ipynb` | Mean-based baselines and the tuned user + item bias model |
| `challenge3_train.csv`, `challenge3_test.csv` | The data |

## Validation strategy

- **Hold-out:** a random 20% of the training ratings (1,500), set aside and scored once, for the final model.
- **5-fold cross validation** on the other 80% (6,000 ratings) to compare models and tune settings.
- The split is over ratings, not users, because the test set looks like a random split of ratings.
- **No leakage:** each model is fitted only on its fold's training ratings, so validation ratings never enter the user-item matrix or any average.
- `RANDOM_STATE = 42`, so everyone gets the same folds.

## Adding a model

Write a class with `fit(ratings)` (returns itself) and `predict(pairs)` (returns an array of ratings), plus `get_params()`. Then:

```python
from common import load_train, split_holdout, folds, evaluate, BiasBaseline

dev, holdout = split_holdout(load_train())
dev_folds = folds(dev)
evaluate("My model", MyModel(k=20), dev_folds)   # CV RMSE, train RMSE, gap
```

`BiasBaseline` (overall mean + user bias + item bias) is a good starting point for KNN and matrix factorization: predict what's left after the biases, and fall back to the baseline when there are no neighbors.

## Model comparison

I compared the models on the team's five folds. In each fold, the model trained on 4,800 ratings and predicted the other 1,200. The table shows the average training and validation RMSE across all five folds. Lower is better for both.

| Model | Settings | Training RMSE | CV RMSE |
|---|---|---:|---:|
| Overall mean | One average for all ratings | 0.9958 | 0.9957 |
| User mean | One average per user | 0.9222 | 0.9636 |
| Item mean | One average per item | 0.9154 | 0.9561 |
| [User + item bias](challenge3_baseline.ipynb) | `reg_user=5`, `reg_item=5` | 0.8451 | 0.9084 |
| [User-based KNN](challenge3_user_knn.ipynb) | MSD, `k=10`, `shrink=100`, `damp=1` | 0.8130 | 0.9071 |
| [Item-based KNN](challenge3_item_knn.ipynb) | Cosine, `k=10`, `shrink=50`, `damp=1` | 0.7274 | **0.9058** |
| [Matrix factorization](challenge3_matrix_factorization.ipynb) | 1 factor, `reg=8`, seed 42 | 0.8245 | 0.9059 |

Accounting for both the user and the item brought CV RMSE down from 0.9957 for the overall mean to 0.9084 for the bias model.

Item-based KNN had the lowest CV RMSE. It fit the training ratings more closely than matrix factorization (0.7274 vs. 0.8245), but on validation the two were only about 0.0001 apart. I left the 1,500 hold-out ratings for the team's final check.

## How to run it

From the top folder of the repo:

```bash
pip install -r requirements.txt
cd challenge3
jupyter notebook challenge3_baseline.ipynb
```
