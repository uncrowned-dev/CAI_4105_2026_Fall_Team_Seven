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

## Results so far (5-fold CV RMSE)

| Model | CV RMSE |
|---|---|
| Overall mean | 0.996 |
| User mean | 0.964 |
| Item mean | 0.956 |
| User + item bias (tuned, `reg = 5`) | **0.908** |

## How to run it

From the top folder of the repo:

```bash
pip install -r requirements.txt
cd challenge3
jupyter notebook challenge3_baseline.ipynb
```
