from data import DATASETS, load_dataset
from .generate_splits import load_splits
from methods import ClassifierChain
import os
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.base import clone
import pandas as pd
from scipy.special import factorial
import itertools
import numpy as np
from metrics import evaluate
from joblib import Parallel, delayed
import time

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

def run_one(dataset_name, split_id, s, perm_id, order, X, Y, svm, seed):
    # mute FutureWarning: The `probability` parameter was deprecated in 1.9 and will be removed in version 1.11. Use `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `SVC(probability=True)`
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
    X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
    X_test,  Y_test  = X[s["test"]],        Y[s["test"]]

    model = ClassifierChain(base_estimator=clone(svm), order=order, random_state=seed)
    model.fit(X_train, Y_train)
    Y_proba = model.predict_proba(X_test)
    Y_pred = model.predict(X_test)

    row = {
        "dataset": dataset_name,
        "split": split_id,
        "perm": perm_id,
        "order": "-".join(map(str, order)),
        "method": "CC",
        "base_classifier": "SVM",
    }
    row.update(evaluate(Y_test, Y_pred, Y_proba))
    return row

def main():
    RANDOM_SEED = 26600
    RESULTS_DIR = "results/e2"
    N_JOBS = -1  # liczba procesów, -1 = wszystkie rdzenie

    os.makedirs(RESULTS_DIR, exist_ok=True)

    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED))

    for dataset_name in DATASETS:
        start = time.perf_counter()

        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)

        permutations_count = 100
        if dataset_name in ("emotions", "scene"):
            permutations_count = int(factorial(6))

        permutations = make_permutations(Y.shape[1], permutations_count, RANDOM_SEED)

        rows = Parallel(n_jobs=N_JOBS, verbose=10)(
            delayed(run_one)(dataset_name, split_id, s, perm_id, order, X, Y, svm, RANDOM_SEED)
            for split_id, s in enumerate(splits)
            for perm_id, order in enumerate(permutations)
        )
        pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)

        elapsed = time.perf_counter() - start
        timing_path = f"{RESULTS_DIR}/timing.csv"
        pd.DataFrame([{"dataset": dataset_name, "n_perms": len(permutations), "seconds": round(elapsed, 1)}]).to_csv(timing_path, mode="a", header=not os.path.exists(timing_path), index=False)

if __name__ == "__main__":
    main()