"""Shared tools: loading datasets, the 7 algorithms, the race, and the dataset facts."""
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MAX_ROWS = 1500       # bigger datasets are sampled down so the race stays fast
MIN_CLASS_ROWS = 10   # classes with fewer rows are removed
CLOSE_RACE = 0.01     # a gap under 1 point counts as "too close to call"
CACHE = Path(__file__).parent / "data" / "raw"
# The long code pins one exact version of PMLB, so everyone gets the same data.
URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68/datasets/{0}/{0}.tsv.gz"


def get_algorithms():
    """The 7 racers. Distance and gradient based ones get scaled data."""
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "SVM": make_pipeline(StandardScaler(), SVC(random_state=SEED)),
        "ANN": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(50,), max_iter=300, random_state=SEED)),
    }


def load_pmlb(name):
    """Download one PMLB dataset (or read the saved copy) and return X, y."""
    path = CACHE / f"{name}.tsv.gz"
    if not path.exists():
        reply = requests.get(URL.format(name), timeout=60)
        reply.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(reply.content)
    table = pd.read_csv(io.BytesIO(path.read_bytes()), sep="\t", compression="gzip")
    return clean_table(table, "target")


def clean_table(table, target):
    """Turn any table into numbers: text becomes codes, gaps become the median."""
    table = table.dropna(subset=[target])
    y = pd.Series(pd.factorize(table[target])[0], index=table.index)
    X = table.drop(columns=[target]).copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            if X[col].nunique() > 0.5 * len(X):      # names, IDs and free text do not help
                X = X.drop(columns=col)
                continue
            codes, _ = pd.factorize(X[col], sort=True)
            X[col] = pd.Series(codes, index=X.index).replace(-1, np.nan)
    X = X.astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).dropna(axis=1, how="all")
    X = X.loc[:, X.nunique() > 1]                    # remove columns that never change
    counts = y.value_counts()
    keep = y.isin(counts[counts >= MIN_CLASS_ROWS].index)
    X, y = X[keep].to_numpy(), pd.factorize(y[keep])[0]
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        raise ValueError(f"needs 2+ classes with at least {MIN_CLASS_ROWS} rows each, and 1+ useful column")
    if len(y) > MAX_ROWS:
        if len(np.unique(y)) > MAX_ROWS // 20:
            raise ValueError("too many classes")
        X, _, y, _ = train_test_split(X, y, train_size=MAX_ROWS, stratify=y, random_state=SEED)
        counts = np.bincount(y)                      # sampling can make a class too small
        keep = counts[y] >= 5
        X, y = X[keep], np.unique(y[keep], return_inverse=True)[1]
    X = X[:, X.max(0) > X.min(0)]                    # sampling can also make a column constant
    return X, y


def race_one(name, X, y):
    """Balanced accuracy of one algorithm (5-fold cross-validation)."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return cross_val_score(get_algorithms()[name], X, y, cv=folds, scoring="balanced_accuracy").mean()


def run_race(X, y):
    """Scores of all 7 algorithms on one dataset."""
    return {name: race_one(name, X, y) for name in get_algorithms()}


def describe_dataset(X, y):
    """Facts about a dataset. No racing algorithm is trained here."""
    rows, cols = X.shape
    share = np.bincount(y) / rows
    Z = StandardScaler().fit_transform(X)
    info = mutual_info_classif(X, y, random_state=SEED) / -(share * np.log(share)).sum()
    corr = np.abs(np.nan_to_num(np.corrcoef(Z.T))) if cols > 1 else np.ones((1, 1))
    upper = corr[np.triu_indices(cols, 1)]
    eig = np.sort(np.linalg.svd(Z, compute_uv=False) ** 2)[::-1]
    centers = np.array([Z[y == c].mean(0) for c in range(len(share))])
    between = (share[:, None] * centers ** 2).sum(0)       # 0 = classes overlap, 1 = fully apart
    return {
        "log_rows": np.log10(rows),
        "log_features": np.log10(cols),
        "log_rows_per_feature": np.log10(rows / cols),
        "classes": len(share),
        "class_balance": -(share * np.log(share)).sum() / np.log(len(share)),
        "biggest_class_share": share.max(),
        "yes_no_features": np.mean([len(np.unique(c)) == 2 for c in X.T]),
        "few_value_features": np.mean([len(np.unique(c)) <= 10 for c in X.T]),
        "skewness": np.abs((Z ** 3).mean(0)).mean(),
        "outliers": (np.abs(Z) > 3).mean(),
        "feature_overlap": upper.mean() if len(upper) else 0.0,
        "compressibility": (np.searchsorted(np.cumsum(eig) / eig.sum(), 0.95) + 1) / cols,
        "average_signal": info.mean(),
        "strongest_signal": info.max(),
        "average_separation": between.mean(),
        "strongest_separation": between.max(),
    }
