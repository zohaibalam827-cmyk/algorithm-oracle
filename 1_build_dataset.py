"""STEP 1: race 7 algorithms on many datasets and save one row per dataset."""
import re
import sys

import pandas as pd
from joblib import Parallel, delayed

from oracle_utils import describe_dataset, get_algorithms, load_pmlb, run_race

NAMES = open("data/dataset_names.txt").read().split()

# PMLB holds several versions of the same data. Each family stays together, so the
# Oracle is never tested on a near-copy of something it trained on.
FAMILIES = {
    "chess": "chess kr_vs_kp krkopt",
    "thyroid": "allbp allhyper allhypo allrep ann_thyroid dis hypothyroid new_thyroid",
    "wine": "wine_quality_red wine_quality_white", "mushroom": "mushroom agaricus_lepiota",
    "splice": "splice dna", "bands": "clean1 clean2", "digits": "optdigits pendigits mnist",
    "segment": "segmentation satimage", "parity": "parity5 parity5+5", "spect": "spect spectf",
    "led": "led7 led24", "norm": "ring twonorm", "logic": "corral mofn_3_7_10 mux6 threeOf9 xd6",
}
FAMILY_OF = {n: fam for fam, names in FAMILIES.items() for n in names.split()}


def family(name):
    if name in FAMILY_OF:
        return FAMILY_OF[name]
    for start in ("GAMETES", "heart_disease", "horse_colic", "breast_cancer_wisconsin",
                  "Hill_Valley", "mfeat", "monk", "waveform", "analcatdata_boxing",
                  "analcatdata_cyyoung"):
        if name.startswith(start):
            return start
    return re.sub(r"\W", "_", name)


def one_dataset(name):
    try:
        X, y = load_pmlb(name)
        row = {"dataset": name, "family": family(name), **describe_dataset(X, y)}
        row.update({f"score_{a}": s for a, s in run_race(X, y).items()})
        print("done   ", name, flush=True)
        return row
    except ValueError as problem:
        print("skipped", name, "-", problem, flush=True)


if __name__ == "__main__":
    names = NAMES[: int(sys.argv[1])] if len(sys.argv) > 1 else NAMES
    rows = [r for r in Parallel(n_jobs=-1)(delayed(one_dataset)(n) for n in names) if r]
    table = pd.DataFrame(rows).round(5)
    scores = table[[f"score_{a}" for a in get_algorithms()]]
    table["winner"] = scores.idxmax(axis=1).str.replace("score_", "")
    top = scores.apply(lambda r: r.nlargest(2).to_numpy(), axis=1, result_type="expand")
    table["winning_gap"] = (top[0] - top[1]).round(5)
    out = "data/meta_dataset.csv" if len(names) == len(NAMES) else "data/meta_dataset_test.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {len(table)} datasets to {out}\n")
    print(table["winner"].value_counts())
