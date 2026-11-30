import os
import sys
import time

import pandas as pd
import torch

from data import DATASETS, load_dataset
from methods import CLIF
from metrics import evaluate
from .generate_splits import load_splits

RANDOM_SEED = 26600
RESULTS_DIR = "results/e5"
ADJACENCY = ["cooccurrence", "correlation", "none"]


def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("CLIF liczy na:", "GPU" if torch.cuda.is_available() else "CPU")

    for dataset_name in datasets:
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)
        rows = []

        for split_id, s in enumerate(splits):
            X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
            X_val,   Y_val   = X[s["val"]],         Y[s["val"]]
            X_test,  Y_test  = X[s["test"]],        Y[s["test"]]

            for adjacency in ADJACENCY:
                model = CLIF(adjacency=adjacency, random_state=RANDOM_SEED + split_id)
                start = time.perf_counter()
                model.fit(X_train, Y_train, X_val=X_val, Y_val=Y_val)
                fit_time = time.perf_counter() - start
                Y_proba = model.predict_proba(X_test)
                Y_pred = (Y_proba >= 0.5).astype(int)
                row = {
                    "dataset": dataset_name,
                    "split": split_id,
                    "method": "CLIF",
                    "adjacency": adjacency,
                    "n_epochs": model.n_epochs_,
                    "fit_time_s": fit_time,
                }
                row.update(evaluate(Y_test, Y_pred, Y_proba))
                rows.append(row)
                print(f"{dataset_name} | split {split_id} | {adjacency} done")

            pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
