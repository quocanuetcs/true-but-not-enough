import numpy as np
from scipy.special import expit


def fit_logistic(y, offset, Z=None, ridge=0.0, iters=100):
    n = len(y)
    D = np.ones((n, 1)) if Z is None else np.column_stack([np.ones(n), Z])
    th = np.zeros(D.shape[1])
    th[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3)) - np.mean(offset)
    pen = np.full(D.shape[1], ridge)
    pen[0] = 0.0

    def ll(t):
        eta = offset + D @ t
        return np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(pen * t ** 2)

    cur = ll(th)
    for _ in range(iters):
        p = expit(offset + D @ th)
        H = (D * (p * (1 - p))[:, None]).T @ D + np.diag(pen) + 1e-10 * np.eye(len(th))
        step = np.linalg.solve(H, D.T @ (y - p) - pen * th)
        s = 1.0
        while s > 1e-6:
            new = ll(th + s * step)
            if new >= cur - 1e-12:
                break
            s /= 2
        th, prev, cur = th + s * step, cur, new
        if abs(cur - prev) < 1e-10:
            break
    p = expit(offset + D @ th)
    H = (D * (p * (1 - p))[:, None]).T @ D + np.diag(pen) + 1e-10 * np.eye(len(th))
    return th, cur, np.linalg.inv(H)


def solve_mean_intercept(s, target):
    a = np.log(target / (1 - target)) - np.median(s)
    for _ in range(60):
        p = expit(a + s)
        step = (p.mean() - target) / max((p * (1 - p)).mean(), 1e-12)
        a -= step
        if abs(step) < 1e-12:
            break
    return a


def design(X, r, C):
    base, coding, centred = r
    Lf = np.log if base == "ln" else np.log10
    g = X["k"] if coding == "count" else (X["k"] >= 1).astype(float)
    if centred:
        cols = [(X["age"] - C["age"]) / 10, (X["sbp"] - C["sbp"]) / 10, g,
                Lf(X["pulse"]) - Lf(C["pulse"]), X["ant"], X["pmi"]]
    else:
        cols = [X["age"] / 10, X["sbp"] / 10, g, Lf(X["pulse"]), X["ant"], X["pmi"]]
    return np.column_stack(cols)


def score(X, r, rep):
    return design(X, r, rep["C"]) @ rep["beta"]


def flex_design(X):
    a, b, lp = X["age"] / 10, X["sbp"] / 10, np.log(X["pulse"])
    k = X["k"]
    return np.column_stack([a, a ** 2, b, b ** 2, (k == 1), (k == 2), (k == 3), lp, lp ** 2, X["ant"], X["pmi"]]).astype(float)
