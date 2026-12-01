import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tbne import experiment, reports
from tbne.config import N_SPLIT, READINGS
from tbne.data import load, rda_to_csv

RUN = {
    "table1": True,
    "unstated_details": True,
    "true_reading": True,
    "fair_comparison": True,
}

HELP = {
    "table1": "Table 1: results by site size",
    "unstated_details": "Section 3: which unstated details matter, and whether the site's data can test them",
    "true_reading": "Section 3: why the true reading is sometimes rejected",
    "fair_comparison": "Section 3: abstention and the reading-free reference",
}

SEP = "-" * 70


def capture(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def show_result(text):
    print("[Result]")
    print(text, end="")
    print(SEP)


def prepare_data(data_path, out_dir):
    if not data_path.lower().endswith((".rda", ".rdata")):
        return data_path
    print(f"[Running] Convert {os.path.basename(data_path)} to CSV")
    csv_path = os.path.join(out_dir, "gusto.csv")
    rda_to_csv(data_path, csv_path)
    show_result(f"Saved {csv_path}\n")
    return csv_path


def run_experiment(data_path, out_dir, n_split):
    csv_path = prepare_data(data_path, out_dir)
    print(f"[Running] Experiment: {n_split} region splits x {len(READINGS)} readings")
    rows_path, a3_path = experiment.run(load(csv_path), out_dir, n_split, log=lambda s: print(f"  {s}"))
    show_result(f"Saved {rows_path}\nSaved {a3_path}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="True but Not Enough: GUSTO-I experiment")
    parser.add_argument("data", help="gusto.rda from predtools, or a CSV made from it")
    parser.add_argument("out", help="output folder")
    parser.add_argument("--nsplit", type=int, default=N_SPLIT, help="number of random region splits (default 10)")
    for name, on in RUN.items():
        parser.add_argument(f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=on,
                            help=HELP[name])
    return parser.parse_args()


def main():
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    os.makedirs(args.out, exist_ok=True)

    run_experiment(args.data, args.out, args.nsplit)

    blocks = [(reports.TABLE1_TITLE, reports.table1)] if args.table1 else []
    blocks += [(title, fn) for key, title, fn in reports.GROUPS if getattr(args, key)]
    if blocks:
        res = reports.Results(args.out)
        for title, fn in blocks:
            print(f"[Running] {title}")
            show_result(capture(fn, res))


if __name__ == "__main__":
    main()
