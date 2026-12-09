"""Shared setup for Challenge 3: data loading, validation split, scoring, and the bias baseline.

Every model notebook imports this, so all models use the same hold-out, the same folds and
the same scoring.

A model is any object with:
    fit(ratings)  -> self     ratings: DataFrame with user_id, item_id, rating
    predict(pairs) -> array   pairs:   DataFrame with user_id, item_id

`evaluate` only ever passes a fold's training ratings to `fit`, so validation ratings never
reach the user-item matrix or any average the model builds.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

RANDOM_STATE = 42
HOLDOUT_SIZE = 0.20
N_FOLDS = 5
MIN_RATING, MAX_RATING = 1.0, 5.0

DATA_DIR = Path(__file__).resolve().parent


def load_train():
    return pd.read_csv(DATA_DIR / "challenge3_train.csv")


def load_test():
    return pd.read_csv(DATA_DIR / "challenge3_test.csv")


def split_holdout(train):
    """Random 80/20 split of the ratings. The 20% hold-out is scored once, for the final model."""
    dev, holdout = train_test_split(train, test_size=HOLDOUT_SIZE, random_state=RANDOM_STATE)
    return dev.reset_index(drop=True), holdout.reset_index(drop=True)


def folds(dev):
    """The 5 (fit, validation) rating splits of the development set, always the same."""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return [(dev.iloc[tr].reset_index(drop=True), dev.iloc[va].reset_index(drop=True))
            for tr, va in kf.split(dev)]


def clip(pred):
    return np.clip(np.asarray(pred, dtype=float), MIN_RATING, MAX_RATING)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def unseen(fit_ratings, pairs):
    """How many rows of `pairs` have a user or an item with no ratings in `fit_ratings`."""
    return pd.Series({
        "unseen users": int((~pairs["user_id"].isin(fit_ratings["user_id"])).sum()),
        "unseen items": int((~pairs["item_id"].isin(fit_ratings["item_id"])).sum()),
    })


def evaluate(name, model, dev_folds):
    """Cross-validated RMSE. Each fold fits a fresh copy on that fold's training ratings only."""
    val_scores, fit_scores = [], []
    for fit_ratings, val_ratings in dev_folds:
        m = clone(model).fit(fit_ratings)
        val_scores.append(rmse(val_ratings["rating"], clip(m.predict(val_ratings))))
        fit_scores.append(rmse(fit_ratings["rating"], clip(m.predict(fit_ratings))))
    return {
        "model": name,
        "CV RMSE": np.mean(val_scores),
        "CV RMSE std": np.std(val_scores),
        "train RMSE": np.mean(fit_scores),
        "gap (CV - train)": np.mean(val_scores) - np.mean(fit_scores),
    }


def holdout_rmse(model, dev, holdout):
    """Fit on all development ratings and score the hold-out. Run once, for the final model."""
    m = clone(model).fit(dev)
    return rmse(holdout["rating"], clip(m.predict(holdout)))


class BiasBaseline:
    """rating = overall mean + user bias + item bias.

    Biases are fitted by alternating least squares with L2 shrinkage: a user (or item) with few
    ratings gets a bias pulled toward 0. Users or items not in the training ratings get bias 0.

    reg_user, reg_item: shrinkage strength (0 = plain averages of the residuals).
    """

    def __init__(self, reg_user=10.0, reg_item=10.0, n_iter=15):
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iter = n_iter

    def get_params(self, deep=True):
        return {"reg_user": self.reg_user, "reg_item": self.reg_item, "n_iter": self.n_iter}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, ratings):
        u = ratings["user_id"].to_numpy()
        i = ratings["item_id"].to_numpy()
        r = ratings["rating"].to_numpy(dtype=float)
        self.mu_ = r.mean()
        users, u_idx = np.unique(u, return_inverse=True)
        items, i_idx = np.unique(i, return_inverse=True)
        bu, bi = np.zeros(len(users)), np.zeros(len(items))
        n_u, n_i = np.bincount(u_idx), np.bincount(i_idx)
        for _ in range(self.n_iter):
            bu = np.bincount(u_idx, r - self.mu_ - bi[i_idx]) / (n_u + self.reg_user)
            bi = np.bincount(i_idx, r - self.mu_ - bu[u_idx]) / (n_i + self.reg_item)
        self.user_bias_ = pd.Series(bu, index=users)
        self.item_bias_ = pd.Series(bi, index=items)
        return self

    def predict(self, pairs):
        bu = pairs["user_id"].map(self.user_bias_).fillna(0.0).to_numpy()
        bi = pairs["item_id"].map(self.item_bias_).fillna(0.0).to_numpy()
        return clip(self.mu_ + bu + bi)
