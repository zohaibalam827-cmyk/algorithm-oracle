"""STEP 2: train the Oracle, test it honestly against simple rules, draw charts."""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from oracle_utils import CLOSE_RACE, SEED, get_algorithms

warnings.filterwarnings("ignore")     # hides notes about the ANN reaching its training limit
REPEATS = 5
table = pd.read_csv("data/meta_dataset.csv")
algos = list(get_algorithms())
S = table[[f"score_{a}" for a in algos]].to_numpy()
facts = list(table.columns[2:table.columns.get_loc("score_KNN")])
X, y, groups = table[facts].to_numpy(), S.argmax(1), table["family"]
loss = S.max(1, keepdims=True) - S          # points lost if you pick each algorithm


def judge(picks):
    """picks: algorithm number chosen for each dataset."""
    lost = loss[np.arange(len(picks)), picks]
    return {"exact winner %": 100 * (picks == y).mean(),
            "good pick %": 100 * (lost <= CLOSE_RACE).mean(),
            "points lost": 100 * lost.mean()}


results, best_picks = {}, {}
rng = np.random.default_rng(SEED)
for repeat in range(REPEATS):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=repeat).split(X, y, groups))
    picks = {f"Oracle: {name}": np.zeros(len(y), int) for name in algos}
    picks["Rule: best on average"] = np.zeros(len(y), int)
    picks["Rule: random guess"] = rng.integers(0, len(algos), len(y))
    for train, test in folds:
        picks["Rule: best on average"][test] = loss[train].mean(0).argmin()
        for name, model in get_algorithms().items():
            picks[f"Oracle: {name}"][test] = clone(model).fit(X[train], y[train]).predict(X[test])
    for name, p in picks.items():
        results.setdefault(name, []).append(judge(p))
        best_picks.setdefault(name, []).append(p)

report = pd.DataFrame({n: pd.DataFrame(r).mean() for n, r in results.items()}).T.sort_values("points lost")
report.round(2).to_csv("results/oracle_vs_rules.csv", index_label="method")
print(report.round(2).to_string())
gap = np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]
print(f"\nRaces won by less than {100 * CLOSE_RACE:.0f} point: {100 * (gap < CLOSE_RACE).mean():.0f}%")
print("Points lost by always using one algorithm:")
print((100 * pd.Series(loss.mean(0), algos)).round(2).sort_values().to_string())

# ---------- Is the improvement real or luck? Resample dataset families 5000 times. ----------
CHOSEN = "Logistic Regression"     # best at naming winners, and it gives a confidence for each pick
rows = np.arange(len(y))
lost_by = lambda name: np.mean([loss[rows, p] for p in best_picks[name]], axis=0) * 100
hit_by = lambda name: np.mean([p == y for p in best_picks[name]], axis=0) * 100
fam_index = [np.flatnonzero(groups == f) for f in groups.unique()]
print(f"\nOracle ({CHOSEN}) minus rule, with 95% range:")
for label, by in (("exact winner %", hit_by), ("points lost", lost_by)):
    diff = by(f"Oracle: {CHOSEN}") - by("Rule: best on average")
    draws = [diff[np.concatenate([fam_index[i] for i in rng.integers(0, len(fam_index), len(fam_index))])].mean()
             for _ in range(5000)]
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"  {label:15s} {diff.mean():+.2f}   ({low:+.2f} to {high:+.2f})")

# ---------- Does the Oracle know when it is unsure? ----------
sure, right = [], []
for repeat in range(REPEATS):
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=repeat).split(X, y, groups):
        chance = get_algorithms()[CHOSEN].fit(X[train], y[train]).predict_proba(X[test])
        sure += list(chance.max(1))
        right += list(chance.argmax(1) == y[test])
sure, right = np.array(sure), np.array(right)
print("\nOracle confidence vs being right:")
for low, high in ((0, .4), (.4, .6), (.6, 1.01)):
    part = (sure >= low) & (sure < high)
    print(f"  confidence {low:.0%} to {min(high, 1):.0%}: right {100 * right[part].mean():.0f}% ({part.sum() // REPEATS} datasets)")

# ---------- Charts ----------
BLUE, GREY = "#2563eb", "#9ca3af"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def bars(values, title, xlabel, path, colors, fmt="{:.1f}"):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(values) + 1.4))
    drawn = ax.barh(values.index, values, color=colors, height=0.65)
    ax.bar_label(drawn, [fmt.format(v) for v in values], padding=4)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


bars(table["winner"].value_counts(), "No algorithm wins everywhere", f"Races won (out of {len(table)} datasets)",
     "results/race_winners.png", BLUE, "{:.0f}")
bars(report["points lost"], "Accuracy points lost compared with the true winner",
     "Average balanced-accuracy points lost (lower is better)", "results/points_lost.png",
     [BLUE if n.startswith("Oracle") else GREY for n in report.index], "{:.2f}")
bars(report["exact winner %"].sort_values(ascending=False), "How often each method names the exact winner",
     "Datasets (%)", "results/exact_winner.png",
     [BLUE if n.startswith("Oracle") else GREY for n in report["exact winner %"].sort_values(ascending=False).index])

print("\nSaved the report table and 3 charts in results/")
