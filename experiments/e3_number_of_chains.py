import os
import sys
import time
import warnings

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import hamming_loss, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import DATASETS, load_dataset
from methods import EnsembleClassifierChains
from .generate_splits import load_splits

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

RANDOM_SEED = 26600
RESULTS_DIR = "results/e3"
N_CHAINS = [1, 3, 5, 10, 20, 50]

metrics = {
    "hamming_loss":    lambda y, p: hamming_loss(y, p),
    "subset_accuracy": lambda y, p: accuracy_score(y, p),
    "macro_F1":        lambda y, p: f1_score(y, p, average="macro", zero_division=0),
    "micro_F1":        lambda y, p: f1_score(y, p, average="micro", zero_division=0),
}


def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED))

    for dataset_name in datasets:
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)
        rows = []

        for split_id, s in enumerate(splits):
            X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
            X_test, Y_test = X[s["test"]], Y[s["test"]]

            # łańcuchy w ECC losowane są po kolei z jednego ziarna, więc ECC z m łańcuchami
            # to dokładnie pierwsze m łańcuchów z ECC z max(N_CHAINS) łańcuchami.
            # Uczymy więc raz największy zespół i oceniamy jego kolejne prefiksy.
            ecc = EnsembleClassifierChains(base_estimator=clone(svm), n_chains=max(N_CHAINS),
                                           random_state=RANDOM_SEED)
            start = time.perf_counter()
            ecc.fit(X_train, Y_train)
            time_per_chain = (time.perf_counter() - start) / max(N_CHAINS)
            all_chains = ecc.chains_

            for m in N_CHAINS:
                ecc.chains_ = all_chains[:m]
                Y_pred = ecc.predict(X_test)
                row = {
                    "dataset": dataset_name,
                    "split": split_id,
                    "method": "ECC",
                    "base_classifier": "SVM",
                    "n_chains": m,
                    "fit_time_s": time_per_chain * m,
                }
                for metric_name, metric_fn in metrics.items():
                    row[metric_name] = metric_fn(Y_test, Y_pred)
                rows.append(row)
            print(f"{dataset_name} | split {split_id} done")

        pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
