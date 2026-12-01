import os
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from .agent import check_paper, detect_shifts, narrow_and_decide
from .baselines import abstention_baselines, region_flex
from .config import ALPHA, M_CHECKS, N_DEV_REGIONS, N_REGIONS, READINGS, SEED, SEED_SHIFT, SITE_SIZES, T
from .data import as_X
from .model import design, fit_logistic, flex_design, score
from .paper import make_paper

BASELINE_VARIANTS = ("R1mom",)


def variants(alive_mom):
    return (("R0", set(READINGS), 1), ("R1mom", alive_mom, M_CHECKS))


def region_references(tgt, r_true, rep, split, flex_cache):
    ref_a, a3rows = {}, []
    for reg, d in tgt.groupby("regl"):
        region_flex(d, int(reg), flex_cache)
        X, yy = as_X(d), d.day30.values.astype(float)
        s = score(X, r_true, rep)
        th, ll0, _ = fit_logistic(yy, s)
        ref_a[reg] = th[0]
        _, ll1, _ = fit_logistic(yy, np.zeros(len(yy)), design(X, r_true, rep["C"]))
        a3rows.append(dict(split=split, r_true=str(r_true), region=int(reg), n=len(d),
                           p=float(chi2.sf(2 * (ll1 - ll0), 6))))
    return ref_a, a3rows


def site_units(tgt):
    units = []
    for _, d in tgt.groupby("grps"):
        for size in SITE_SIZES:
            if size == "all" or len(d) > size:
                units.append(("small", size, d))
    for _, d in tgt.groupby("grpl"):
        units.append(("large", "all", d))
    return units


def recalibrate(H, y, rep):
    recal = {}
    for r in READINGS:
        th, ll, cov = fit_logistic(y, score(H, r, rep))
        recal[r] = (th[0], np.sqrt(cov[0, 0]), ll)
    return recal


def noupdate_error(Teval, rep, d_ref):
    return float(np.mean([((expit(rep["b0"] + score(Teval, r, rep)) >= T) != d_ref).mean() for r in READINGS]))


def centring_gap(H, rep, recal):
    return max(np.max(np.abs(expit(recal[(b, c, True)][0] + score(H, (b, c, True), rep))
                             - expit(recal[(b, c, False)][0] + score(H, (b, c, False), rep))))
               for b in ("ln", "log10") for c in ("count", "binary"))


def run(df, out_dir, n_split, log=print):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rng_shift = np.random.default_rng(SEED_SHIFT)
    regions = np.arange(1, N_REGIONS + 1)
    flex_cache = {}
    rows, a3rows = [], []
    for split in range(n_split):
        dev_regs = set(rng.choice(regions, N_DEV_REGIONS, replace=False).tolist())
        dev = df[df.regl.isin(dev_regs)]
        tgt = df[~df.regl.isin(dev_regs)]
        for r_true in READINGS:
            rep = make_paper(dev, r_true)
            cls_of = detect_shifts(rep, rng_shift)
            alive_mom = check_paper(rep, ALPHA / M_CHECKS, rng)
            ref_a, a3 = region_references(tgt, r_true, rep, split, flex_cache)
            a3rows.extend(a3)
            for kind, size, d in site_units(tgt):
                idx = np.arange(len(d)) if size == "all" else rng.choice(len(d), size, replace=False)
                hs = d.iloc[idx]
                H, y = as_X(hs), hs.day30.values.astype(float)
                Teval = as_X(d)
                reg = int(d.regl.iloc[0])
                d_ref = expit(ref_a[reg] + score(Teval, r_true, rep)) >= T
                fth, fmu, fsd = flex_cache[reg]
                d_alt = expit(fth[0] + ((flex_design(Teval) - fmu) / fsd) @ fth[1:]) >= T
                recal = recalibrate(H, y, rep)
                base = dict(split=split, r_true=str(r_true), kind=kind, size=str(size), n=len(hs),
                            prop1=centring_gap(H, rep, recal), err_noupdate=noupdate_error(Teval, rep, d_ref))
                for variant, alive, m in variants(alive_mom):
                    o = dict(base, variant=variant)
                    res, robust, dec = narrow_and_decide(alive, H, y, Teval, rep, ALPHA / m, recal, r_true, cls_of)
                    o.update(res)
                    if variant in BASELINE_VARIANTS:
                        o.update(abstention_baselines(robust, dec, recal, rep, Teval, {"ref": d_ref, "alt": d_alt},
                                                      r_true))
                    rows.append(o)
        log(f"split {split + 1}/{n_split} done ({time.strftime('%H:%M:%S')})")
    rows_path = os.path.join(out_dir, "gusto_rows.csv")
    a3_path = os.path.join(out_dir, "gusto_a3.csv")
    pd.DataFrame(rows).to_csv(rows_path, index=False)
    pd.DataFrame(a3rows).to_csv(a3_path, index=False)
    return rows_path, a3_path
