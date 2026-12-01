import itertools

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm

from .config import ENVELOPE, N_PSEUDO, N_SHIFT, READINGS, SHIFT_TOL, T
from .model import fit_logistic, score, solve_mean_intercept


def simulate_from_table(rep, rng, n):
    kp = np.array(rep["k"]) / np.sum(rep["k"])
    sd_log = (np.log(rep["pulse"][2]) - np.log(rep["pulse"][1])) / 1.349
    return dict(age=rng.normal(rep["age"][0], rep["age"][1], n),
                sbp=rng.normal(rep["sbp"][0], rep["sbp"][1], n),
                k=rng.choice(4, size=n, p=kp).astype(float),
                pulse=np.exp(rng.normal(np.log(rep["pulse"][0]), sd_log, n)),
                ant=(rng.random(n) < rep["ant"]).astype(float),
                pmi=(rng.random(n) < rep["pmi"]).astype(float))


def detect_shifts(rep, rng, n=N_SHIFT):
    Xs = simulate_from_table(rep, rng, n)
    S = {r: score(Xs, r, rep) for r in READINGS}
    parent = {r: r for r in READINGS}

    def find(r):
        while parent[r] != r:
            r = parent[r]
        return r

    for r1, r2 in itertools.combinations(READINGS, 2):
        diff = [i for i in range(len(r1)) if r1[i] != r2[i]]
        if len(diff) != 1:
            continue
        d = S[r2] - S[r1]
        scale = max(1.0, np.abs(S[r1]).max(), np.abs(S[r2]).max())
        if np.ptp(d) <= SHIFT_TOL * scale:
            parent[find(r1)] = find(r2)
    members = {}
    for r in READINGS:
        members.setdefault(find(r), []).append(r)
    cls_of = {r: max(ms) for ms in members.values() for r in ms}
    return cls_of


def check_paper(rep, alpha_c, rng, envelope=ENVELOPE):
    kp = np.array(rep["k"]) / np.sum(rep["k"])
    sd_log = (np.log(rep["pulse"][2]) - np.log(rep["pulse"][1])) / 1.349
    best_mom = {r: np.inf for r in READINGS}
    for d_age, d_sbp, d_p in envelope:
        k = rng.choice(4, size=N_PSEUDO, p=kp).astype(float)
        kc = k - np.sum(kp * np.arange(4))
        Xp = dict(age=rng.normal(rep["age"][0] + d_age * kc, rep["age"][1]),
                  sbp=rng.normal(rep["sbp"][0] + d_sbp * kc, rep["sbp"][1]),
                  k=k, pulse=np.exp(rng.normal(np.log(rep["pulse"][0]) + d_p * kc, sd_log)),
                  ant=(rng.random(N_PSEUDO) < rep["ant"]).astype(float),
                  pmi=(rng.random(N_PSEUDO) < rep["pmi"]).astype(float))
        for r in READINGS:
            s = score(Xp, r, rep)
            p = expit(solve_mean_intercept(s, rep["overall"]) + s)
            pred = np.array([np.clip(p[k == j].mean(), 1e-6, 1 - 1e-6) for j in range(4)])
            n_k = np.array([a for a, _ in rep["by_k"]], float)
            obs = np.array([b for _, b in rep["by_k"]])
            c = np.arange(4.0) if r[1] == "count" else (np.arange(4) >= 1).astype(float)
            m = np.sum(c * n_k * (obs - pred))
            se = np.sqrt(np.sum(c ** 2 * n_k * pred * (1 - pred)))
            best_mom[r] = min(best_mom[r], abs(m) / se)
    alive_mom = {r for r in READINGS if best_mom[r] <= norm.ppf(1 - alpha_c / 2)}
    return alive_mom


def narrow_and_decide(alive, H, y, Teval, rep, alpha_c, recal, r_true, cls_of):
    alive_cls = sorted({cls_of[r] for r in alive})
    surv = []
    for c in alive_cls:
        s_r = score(H, c, rep)
        others = [score(H, o, rep) - s_r for o in alive_cls if o != c]
        if not others:
            surv.append(c)
            continue
        Z = np.column_stack(others)
        Z = Z - Z.mean(0)
        U, S, _ = np.linalg.svd(Z, full_matrices=False)
        kk = int(np.sum(S > 1e-8 * S.max())) if S.size else 0
        if kk == 0:
            surv.append(c)
            continue
        _, llf, _ = fit_logistic(y, s_r, U[:, :kk] * S[:kk])
        if 2 * (llf - recal[c][2]) <= chi2.ppf(1 - alpha_c, kk):
            surv.append(c)
    tc = cls_of[r_true]
    wb = cls_of[("log10" if r_true[0] == "ln" else "ln", r_true[1], r_true[2])]
    wc = cls_of[(r_true[0], "binary" if r_true[1] == "count" else "count", r_true[2])]
    out = dict(retained=tc in surv, elim_base=wb not in surv, elim_coding=wc not in surv,
               true_alive_3a=tc in alive_cls)
    zq = norm.ppf(0.975)
    if surv:
        los, his = [], []
        for c in surv:
            a, se, _ = recal[c]
            st = score(Teval, c, rep)
            los.append(expit(a - zq * se + st))
            his.append(expit(a + zq * se + st))
        lo, hi = np.min(los, 0), np.max(his, 0)
        robust = (lo >= T) | (hi < T)
        dec = lo >= T
    else:
        robust = np.zeros(len(Teval["k"]), bool)
        dec = robust
    out["robust_rate"] = robust.mean()
    return out, robust, dec
