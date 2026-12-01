import os

import numpy as np
import pandas as pd

ORDER = ["small(100)", "small(200)", "small(all)", "large(all)"]


def load_rows(out_dir):
    d = pd.read_csv(os.path.join(out_dir, "gusto_rows.csv"))
    d["unit"] = np.where(d["kind"] == "large", "large(all)", "small(" + d["size"].astype(str) + ")")
    d["true_base"] = d.r_true.str.extract(r"\('(\w+)'")[0]
    d["true_coding"] = d.r_true.str.extract(r"'(count|binary)'")[0]
    return d


WIDTH = 40
LINE = 78
TABLE1_TITLE = "Table 1: Results by site size"


class Results:
    def __init__(self, out_dir):
        self.d = load_rows(out_dir)
        self.a3 = pd.read_csv(os.path.join(out_dir, "gusto_a3.csv"))
        self.r0 = self.d[self.d.variant == "R0"]
        self.agent = self.d[self.d.variant == "R1mom"]
        self.papers = self.agent.drop_duplicates(["split", "r_true"])
        med = self.r0.groupby("unit").n.median()
        self.sizes = ["100", "200", str(int(np.floor(med["small(all)"] + 0.5))),
                      str(int(np.floor(med["large(all)"] + 0.5)))]


def cells(x, col):
    out = []
    for u in ORDER:
        s = x[x.unit == u][col].dropna().astype(float)
        out.append((100 * s.mean(), 100 * s.std(ddof=1) / np.sqrt(len(s))))
    return out


def print_row(label, values):
    print(f"{label:<{WIDTH}}" + "".join(f"{v:>7}" for v in values))


def print_cells(label, x, col, dec):
    print_row(label, [f"{m:.{dec}f}" for m, _ in cells(x, col)])


def finding(heading, value, insight=None):
    line = f"{heading}: {value}"
    if insight is None:
        print(line)
    elif len(f"{line} -> {insight}") <= LINE:
        print(f"{line} -> {insight}")
    else:
        print(line)
        print(f"  -> {insight}")


def table1(res):
    r0, agent = res.r0, res.agent
    reading_rows = [(r0[r0.true_base == "ln"], "elim_base"), (r0[r0.true_base == "log10"], "elim_base"),
                    (agent[agent.true_coding == "count"], "elim_coding"),
                    (agent[agent.true_coding == "binary"], "elim_coding"), (agent, "retained")]
    se_read = max(se for x, col in reading_rows for _, se in cells(x, col))
    se_err = max(se for col in ("agent_err_dec", "sgl_matched_err_dec", "orc_matched_err_dec") for _, se in cells(agent, col))
    print_row("Site (patients)", res.sizes)
    print("Wrong reading rejected (% of runs)")
    for b in ("ln", "log10"):
        print_cells(f"  Log base, true {b}", r0[r0.true_base == b], "elim_base", 1)
    for c in ("count", "binary"):
        print_cells(f"  Coding, true {c}", agent[agent.true_coding == c], "elim_coding", 1)
    print_cells("True reading survived (% of runs)", agent, "retained", 1)
    print_cells("Agent recommended (% of patients)", agent, "robust_rate", 1)
    print("Errors (% of recommendations)")
    print_cells("  Agent", agent, "agent_err_dec", 2)
    print_cells("  Baseline", agent, "sgl_matched_err_dec", 2)
    print_cells("  Oracle", agent, "orc_matched_err_dec", 2)
    print(f"Largest standard error: {se_read:.1f} (readings), {se_err:.3f} (errors)")


def unstated_details(res):
    r0 = res.r0
    gap = res.d.prop1.max()
    finding("Centring, max risk difference after re-estimating the intercept", f"{gap:.0e}",
            "centring irrelevant" if gap < 1e-9 else None)
    finding("Random reading, intercept not re-estimated, patients misclassified",
            f"{100 * r0.err_noupdate.mean():.1f}%")
    print("Site's data alone, wrong Killip coding rejected (% of runs):")
    print_row("  Site (patients)", res.sizes)
    for c in ("count", "binary"):
        print_cells(f"  True {c}", r0[r0.true_coding == c], "elim_coding", 1)


def true_reading(res):
    n_rej = int((~res.papers.true_alive_3a.astype(bool)).sum())
    finding("Moment conditions, true reading rejected", f"{n_rej} of {len(res.papers)} papers",
            "never rejected" if n_rej == 0 else None)
    finding("Target regions where a full refit rejected the published coefficients",
            f"{100 * (res.a3.p < 0.05).mean():.1f}%")


def fair_comparison(res):
    agent = res.agent
    print("Oracle errors without abstaining (% of all patients):")
    print_row("  Site (patients)", res.sizes)
    print_cells("  Oracle", agent, "orc_err_all", 1)
    print("Errors against the reading-free reference (% of recommendations):")
    print_row("  Site (patients)", res.sizes)
    print_cells("  Agent", agent, "agent_err_dec_alt", 2)
    print_cells("  Baseline", agent, "sgl_matched_err_dec_alt", 2)
    worse = sum(b > a for (a, _), (b, _) in zip(cells(agent, "agent_err_dec_alt"), cells(agent, "sgl_matched_err_dec_alt")))
    where = "at every site size" if worse == len(ORDER) else f"at {worse} of {len(ORDER)} site sizes"
    print(f"  -> baseline errs more often than the agent {where}")


GROUPS = (
    ("unstated_details", "Unstated details: which matter, and can the site's data test them", unstated_details),
    ("true_reading", "Rejecting the true reading: the paper vs the site's data", true_reading),
    ("fair_comparison", "Fair comparison: abstention and the reference", fair_comparison),
)
