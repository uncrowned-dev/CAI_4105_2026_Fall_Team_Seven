"""User-based and item-based KNN collaborative filtering for Challenge 3."""
import numpy as np

from common import BiasBaseline, clip


class KNN:
    """rating = reference + weighted average of the neighbors' (rating - reference).

    kind:       "user" (similar users who rated the item) or "item" (similar items the user rated)
    k:          maximum number of neighbors (only positive similarities are used)
    similarity: "cosine", "pearson" or "msd", computed on co-rated entries only
    center:     reference removed from ratings: "none", "mean" (user's or item's own mean)
                or "bias" (BiasBaseline)
    shrink:     similarity *= n / (n + shrink), n = number of co-ratings
    damp:       added to the sum of similarities, pulls weak neighborhoods toward the reference

    Missing ratings are never treated as real zeros. With no neighbors the prediction is the
    reference ("none" falls back to BiasBaseline). A user/item never counts as its own neighbor.
    """

    def __init__(self, kind="user", k=30, similarity="pearson", center="bias",
                 shrink=0.0, damp=0.0, reg=5.0):
        self.kind, self.k, self.similarity, self.center = kind, k, similarity, center
        self.shrink, self.damp, self.reg = shrink, damp, reg

    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in
                ("kind", "k", "similarity", "center", "shrink", "damp", "reg")}

    def set_params(self, **params):
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def fit(self, ratings):
        self.row_col_ = ("user_id", "item_id") if self.kind == "user" else ("item_id", "user_id")
        row, col = self.row_col_
        self.base_ = BiasBaseline(reg_user=self.reg, reg_item=self.reg).fit(ratings)
        self.rows_ = {v: n for n, v in enumerate(np.unique(ratings[row]))}
        self.cols_ = {v: n for n, v in enumerate(np.unique(ratings[col]))}
        r = ratings[row].map(self.rows_).to_numpy()
        c = ratings[col].map(self.cols_).to_numpy()
        values = ratings["rating"].to_numpy(dtype=float)

        self.row_mean_ = np.bincount(r, values) / np.bincount(r)
        if self.center == "bias":
            values = values - self.base_.predict(ratings)
        elif self.center == "mean":
            values = values - self.row_mean_[r]

        shape = (len(self.rows_), len(self.cols_))
        self.M_, self.B_ = np.zeros(shape), np.zeros(shape, dtype=bool)
        self.M_[r, c] = values
        self.B_[r, c] = True
        self.sim_ = self._similarity()
        return self

    def _similarity(self):
        M, B = self.M_, self.B_.astype(float)
        n = B @ B.T                      # co-ratings per pair
        xy = M @ M.T
        xx = (M ** 2) @ B.T              # sum of x^2 over co-rated entries
        yy = xx.T
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.similarity == "cosine":
                s = xy / np.sqrt(xx * yy)
            elif self.similarity == "pearson":
                x = M @ B.T
                y = x.T
                vx, vy = xx - x ** 2 / n, yy - y ** 2 / n
                s = (xy - x * y / n) / np.sqrt(vx * vy)
                s[(vx < 1e-9) | (vy < 1e-9)] = 0.0
            elif self.similarity == "msd":
                s = 1.0 / (1.0 + np.maximum(xx + yy - 2 * xy, 0) / n)
            else:
                raise ValueError(f"unknown similarity: {self.similarity}")
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        s[n < 2] = 0.0                   # one shared rating is not evidence
        s *= n / (n + self.shrink + 1e-12)
        np.fill_diagonal(s, 0.0)
        return s

    def predict(self, pairs):
        row, col = self.row_col_
        base = self.base_.predict(pairs)
        out = base.copy()
        for t, (rid, cid) in enumerate(zip(pairs[row], pairs[col])):
            a, j = self.rows_.get(rid), self.cols_.get(cid)
            if a is None or j is None:
                continue
            nb = np.flatnonzero(self.B_[:, j])
            s = self.sim_[a, nb]
            nb, s = nb[s > 0], s[s > 0]
            if len(s) > self.k:
                top = np.argsort(-s, kind="stable")[:self.k]
                nb, s = nb[top], s[top]
            if self.center == "bias":
                ref = base[t]
            elif self.center == "mean":
                ref = self.row_mean_[a]
                out[t] = ref
            else:
                ref = 0.0
            if len(s):
                total = s.sum() + (self.damp if self.center != "none" else 0.0)
                out[t] = ref + s @ self.M_[nb, j] / total
        return clip(out)
