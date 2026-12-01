import numpy as np

from .config import READINGS, T
from .data import as_X
from .model import fit_logistic, flex_design, score


def region_flex(d, reg, cache):
    if reg not in cache:
        X, yy = as_X(d), d.day30.values.astype(float)
        Z = flex_design(X)
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
        th, _, _ = fit_logistic(yy, np.zeros(len(yy)), (Z - mu) / sd, ridge=1e-2)
        cache[reg] = (th, mu, sd)
    return cache[reg]


def abstention_baselines(robust, dec, recal, rep, Teval, refs, r_true):
    lt = np.log(T / (1 - T))
    N = len(robust)
    k = int(N - robust.sum())
    per = {}
    for r in READINGS:
        eta = recal[r][0] + score(Teval, r, rep)
        order = np.argsort(np.abs(eta - lt), kind="stable")
        m_abst = np.zeros(N, bool)
        m_abst[order[:k]] = True
        per[r] = (eta >= lt, m_abst)
    out = {}
    for name, dref in refs.items():
        sfx = "" if name == "ref" else "_" + name
        out["agent_err_dec" + sfx] = float((dec[robust] != dref[robust]).mean()) if robust.any() else float("nan")
        m_err = []
        for r in READINGS:
            d, m_abst = per[r]
            err = d != dref
            m_err.append(err[~m_abst].mean() if (~m_abst).any() else np.nan)
        out["sgl_matched_err_dec" + sfx] = float(np.nanmean(m_err)) if not np.all(np.isnan(m_err)) else float("nan")
    d, m_abst = per[r_true]
    err = d != refs["ref"]
    out["orc_err_all"] = float(err.mean())
    out["orc_matched_err_dec"] = float(err[~m_abst].mean()) if (~m_abst).any() else float("nan")
    return out
