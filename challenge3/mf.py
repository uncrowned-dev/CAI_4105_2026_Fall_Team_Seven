"""Matrix factorization for Challenge 3, fitted by alternating least squares (ALS)."""
import numpy as np

from common import BiasBaseline, clip


class MatrixFactorization:
    """rating = BiasBaseline + (user factors . item factors)

    The factors are fitted to what is left after the biases, using observed ratings only
    (missing ratings are never treated as zeros), with L2 regularization.

    n_factors:    number of latent factors
    reg:          L2 penalty on the factors (larger = factors shrink toward 0)
    n_iter:       ALS passes; each solves all user factors, then all item factors
    bias_reg:     shrinkage of the user and item biases
    random_state: seed for the starting item factors

    Users or items not seen in training get the baseline prediction.
    """

    def __init__(self, n_factors=5, reg=10.0, n_iter=30, bias_reg=5.0, random_state=42):
        self.n_factors, self.reg, self.n_iter = n_factors, reg, n_iter
        self.bias_reg, self.random_state = bias_reg, random_state

    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in
                ("n_factors", "reg", "n_iter", "bias_reg", "random_state")}

    def set_params(self, **params):
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def fit(self, ratings):
        self.base_ = BiasBaseline(reg_user=self.bias_reg, reg_item=self.bias_reg).fit(ratings)
        users, u = np.unique(ratings["user_id"], return_inverse=True)
        items, i = np.unique(ratings["item_id"], return_inverse=True)
        self.users_ = {v: n for n, v in enumerate(users)}
        self.items_ = {v: n for n, v in enumerate(items)}
        resid = ratings["rating"].to_numpy(dtype=float) - self.base_.predict(ratings)

        rng = np.random.default_rng(self.random_state)
        self.P_ = np.zeros((len(users), self.n_factors))
        self.Q_ = rng.normal(0, 0.1, (len(items), self.n_factors))
        by_user = [np.flatnonzero(u == n) for n in range(len(users))]
        by_item = [np.flatnonzero(i == n) for n in range(len(items))]
        penalty = self.reg * np.eye(self.n_factors)

        def solve(target, other, groups, other_idx):
            for n, rows in enumerate(groups):
                X = other[other_idx[rows]]
                target[n] = np.linalg.solve(X.T @ X + penalty, X.T @ resid[rows])

        for _ in range(self.n_iter):
            solve(self.P_, self.Q_, by_user, i)
            solve(self.Q_, self.P_, by_item, u)
        return self

    def predict(self, pairs):
        out = self.base_.predict(pairs).copy()
        u = pairs["user_id"].map(self.users_).to_numpy(dtype=float)
        i = pairs["item_id"].map(self.items_).to_numpy(dtype=float)
        known = ~(np.isnan(u) | np.isnan(i))
        out[known] += np.sum(self.P_[u[known].astype(int)] * self.Q_[i[known].astype(int)], axis=1)
        return clip(out)
