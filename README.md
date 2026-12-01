# True but Not Enough: GUSTO-I experiment

## Overview

This code reproduces the experiment of Section 3 of "True but Not Enough: Biomedical Agents Executing Published Models for Reliable Decision Support" (WSDM Day 2027): Table 1 and the numbers that Section 3 reports in its text. It constructs papers from GUSTO-I that leave three details unstated (log base of pulse, coding of Killip class, centring), runs the agent at sites in held-out regions, and compares it with a baseline that silently picks one reading and an oracle that knows the true reading.

Requirements: Python 3.10 or later with numpy, scipy and pandas.

## 1. Prepare the data

GUSTO-I comes with the R package predtools: https://cran.r-project.org/package=predtools

```r
install.packages("predtools")
write.csv(predtools::gusto, "gusto.csv", row.names = FALSE)
```

Without R, download the package source (`predtools_*.tar.gz`) from the same page and extract it. The data are in `predtools/data/gusto.rda`; there is nothing to convert, as `run.py` reads the `.rda` file directly.

## 2. Run

```
python3 run.py gusto.csv out
```

or, with the `.rda` file:

```
python3 run.py predtools/data/gusto.rda out
```

A run takes about 8 minutes. Each step prints `[Running]` with its name, then `[Result]` with its output. The steps are switched on or off in `RUN` at the top of `run.py`, or on the command line with `--name` and `--no-name`:

```
python3 run.py gusto.csv out --no-unstated-details --no-fair-comparison
python3 run.py --help
```

## 3. What each step prints

| Step | Default | Prints |
|---|---|---|
| `table1` | on | Table 1 in full, by site size, then the largest standard error quoted in Section 3 |
| `unstated_details` | on | Section 3 on unstated details: re-estimating the intercept makes centring irrelevant (largest risk difference about 2e-15), a random reading without it misclassifies 33% of patients, and the site's data alone rejects a wrong Killip coding in at most 39% of runs |
| `true_reading` | on | Section 3 on rejecting the true reading: testing moment conditions against the paper never rejects it (0 of 80 papers), and a full refit rejects the published coefficients in 23% of target regions |
| `fair_comparison` | on | Section 3 on the fair comparison: without abstaining, even the oracle errs on 2-8% of all patients, and against the reading-free reference the baseline still errs more often than the agent |
