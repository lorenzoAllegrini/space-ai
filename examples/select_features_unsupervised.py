"""Unsupervised commissioning feature selection only (no lifelong run).

For each channel: load stream, take first --commissioning-days days,
confirmed-nominal windows only (last day excluded, 1-day label delay),
filters 1+2, frozen set. Optional --historical-log parses supervised
'Selected features' lines from an old batch log for DIAGNOSTIC comparison
only; historical sets are never an input to the selection.
"""
from __future__ import annotations
import argparse, ast, json, os, re, sys, time
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_daily_lifelong import load_stream, build_days, extract_features
from utils.unsupervised_feature_selection import select_unsupervised

CHANNELS_58 = ([f"channel_{i}" for i in range(12, 53)]
               + [f"channel_{i}" for i in range(57, 67)]
               + [f"channel_{i}" for i in range(70, 77)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="/home/hatch/workspace/space-ai-rerun/datasets/esa")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--channels", default=",".join(CHANNELS_58))
    p.add_argument("--commissioning-days", type=int, default=90)
    p.add_argument("--n-features", type=int, default=5)
    p.add_argument("--historical-log", default="")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows, diags = [], {}
    for channel in args.channels.split(","):
        t0 = time.time()
        data, ts, labels = load_stream(args.base_dir, channel)
        days = build_days(data, ts, labels)[:args.commissioning_days]
        _, Xall = extract_features(days, channel, 0, "")
        columns = list(Xall.columns)
        comm = days[:-1] if len(days) > 1 else days
        Xn, dn, n_anom = [], [], 0
        for di, d in enumerate(comm):
            m = d["labels"] == 0
            Xn.append(d["X_all"][m]); dn.extend([di] * int(m.sum()))
            n_anom += int((d["labels"] == 1).sum())
        selected, diag = select_unsupervised(
            np.concatenate(Xn), columns, np.array(dn), k=args.n_features)
        diags[channel] = diag
        rows.append(dict(channel=channel, commissioning_days=args.commissioning_days,
                         n_nominal_windows=diag["n_nominal_windows"],
                         n_anomaly_windows_commissioning=n_anom,
                         selected=",".join(selected),
                         families=",".join(diag["families"][c] for c in selected),
                         dropped=",".join(diag["dropped"]),
                         runtime_s=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "selection_unsupervised.csv"), index=False)
    with open(os.path.join(args.out_dir, "selection_diag.json"), "w") as f:
        json.dump(diags, f, indent=2)
    freq = Counter(c for s in df.selected for c in s.split(","))
    print("unsupervised frequencies:", freq.most_common())
    if args.historical_log:
        hist = [ast.literal_eval(m) for m in re.findall(
            r"Selected features: (\[.*?\])", open(args.historical_log).read())]
        hfreq = Counter(c for s in hist for c in s)
        print(f"historical supervised sets: {len(hist)} (diagnostic only)")
        print("historical frequencies:", hfreq.most_common())
        comp = pd.DataFrame([dict(feature=c, unsupervised=freq.get(c, 0),
                                  historical_supervised=hfreq.get(c, 0))
                             for c in sorted(set(freq) | set(hfreq))])
        comp.to_csv(os.path.join(args.out_dir, "frequency_comparison_diagnostic.csv"),
                    index=False)
        print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
