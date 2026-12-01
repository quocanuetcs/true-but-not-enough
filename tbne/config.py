import itertools

SEED = 2027
SEED_SHIFT = 20271
N_SPLIT = 10
N_REGIONS = 16
N_DEV_REGIONS = 8

T = 0.10
ALPHA = 0.05
M_CHECKS = 2

READINGS = list(itertools.product(("ln", "log10"), ("count", "binary"), (True, False)))

ENVELOPE = [(0.0, 0.0, 0.0), (2.0, -3.0, 0.04), (4.0, -6.0, 0.08)]
N_PSEUDO = 20000

N_SHIFT = 5000
SHIFT_TOL = 1e-9

SITE_SIZES = (100, 200, "all")
