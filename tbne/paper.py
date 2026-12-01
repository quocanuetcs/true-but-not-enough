import numpy as np

from .data import as_X
from .model import design, fit_logistic


def make_paper(dev, r_true):
    X, y = as_X(dev), dev.day30.values.astype(float)
    C = dict(age=round(X["age"].mean(), 1), sbp=round(X["sbp"].mean(), 1), pulse=float(round(np.median(X["pulse"]))))
    th, _, _ = fit_logistic(y, np.zeros(len(y)), design(X, r_true, C))
    th = np.round(th, 2)
    q1, q3 = np.quantile(X["pulse"], [0.25, 0.75])
    return dict(
        b0=th[0], beta=th[1:], C=C,
        age=(round(X["age"].mean(), 1), round(X["age"].std(), 1)),
        sbp=(round(X["sbp"].mean(), 1), round(X["sbp"].std(), 1)),
        pulse=(C["pulse"], float(round(q1)), float(round(q3))),
        k=[round((X["k"] == j).mean(), 3) for j in range(4)],
        ant=round(X["ant"].mean(), 3), pmi=round(X["pmi"].mean(), 3),
        overall=round(y.mean(), 3),
        by_k=[(int((X["k"] == j).sum()), round(y[X["k"] == j].mean(), 3)) for j in range(4)],
    )
