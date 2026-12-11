import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import factorial
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import DATASETS, load_dataset
from methods import ClassifierChain
from metrics import evaluate
from .generate_splits import load_splits

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

RANDOM_SEED = 26600
RESULTS_DIR = "results/e2"
N_JOBS = -1  # liczba procesów, -1 = wszystkie rdzenie
N_PERMUTATIONS = 100  # dla zbiorów z 6 etykietami sprawdzamy wszystkie 6! = 720


def make_permutations(n_labels, n_perms, seed):
    if n_perms >= factorial(n_labels):
        return [list(p) for p in itertools.permutations(range(n_labels))]

    rng = np.random.default_rng(seed)
    seen, perms = set(), []
    while len(perms) < n_perms:
        p = tuple(int(i) for i in rng.permutation(n_labels))
        if p not in seen:
            seen.add(p)
            perms.append(list(p))
    return perms


def run_one(dataset_name, split_id, s, perm_id, order, X, Y):
    # każde zadanie liczy się w osobnym procesie, który nie dziedziczy filtrów ostrzeżeń
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED))
    X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]

    model = ClassifierChain(base_estimator=svm, order=order, random_state=RANDOM_SEED)
    model.fit(X_train, Y_train)

    row = {
        "dataset": dataset_name,
        "split": split_id,
        "perm": perm_id,
        "order": "-".join(map(str, order)),
        "method": "CC",
        "base_classifier": "SVM",
    }
    # miary testowe pod zwykłymi nazwami, walidacyjne z przedrostkiem val_
    # (walidacja służy do sprawdzenia, czy kolejność wybrana na niej sprawdza się na teście)
    for part, prefix in (("test", ""), ("val", "val_")):
        X_part, Y_part = X[s[part]], Y[s[part]]
        Y_proba = model.predict_proba(X_part)
        Y_pred = (Y_proba >= 0.5).astype(int)
        row.update({prefix + name: value for name, value in evaluate(Y_part, Y_pred, Y_proba).items()})
    return row


def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timings = []

    for dataset_name in datasets:
        start = time.perf_counter()
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)
        n_labels = Y.shape[1]
        n_perms = int(factorial(n_labels)) if n_labels <= 6 else N_PERMUTATIONS
        permutations = make_permutations(n_labels, n_perms, RANDOM_SEED)

        # każda para (fold, kolejność etykiet) to niezależne zadanie
        rows = Parallel(n_jobs=N_JOBS, verbose=10)(
            delayed(run_one)(dataset_name, split_id, s, perm_id, order, X, Y)
            for split_id, s in enumerate(splits)
            for perm_id, order in enumerate(permutations)
        )
        pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)

        timings.append({"dataset": dataset_name, "n_perms": len(permutations),
                        "seconds": round(time.perf_counter() - start, 1)})
        pd.DataFrame(timings).to_csv(f"{RESULTS_DIR}/timing.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
