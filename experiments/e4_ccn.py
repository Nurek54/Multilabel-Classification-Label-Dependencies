import os
import sys
import time

import pandas as pd

from data import DATASETS, load_dataset
from methods import ClassifierChainNetwork, DeepCCN
from metrics import evaluate
from .generate_splits import load_splits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

RANDOM_SEED = 26600
RESULTS_DIR = "results/e4"

MODELS = {
    "CCN_classic": lambda split_id: make_pipeline(StandardScaler(), PCA(n_components=0.9), ClassifierChainNetwork(random_state=RANDOM_SEED+split_id)),
    "CCN_as_BR": lambda split_id: make_pipeline(StandardScaler(), PCA(n_components=0.9), ClassifierChainNetwork(random_state=RANDOM_SEED+split_id, use_chain=False)),
    "DeepCCN": lambda split_id: make_pipeline(StandardScaler(), PCA(n_components=0.9), DeepCCN(random_state=RANDOM_SEED+split_id, hidden_units=16)),
}

def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for dataset_name in datasets:
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)
        rows = []

        for split_id, s in enumerate(splits):
            X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
            X_test,  Y_test  = X[s["test"]],        Y[s["test"]]

            for clf in MODELS:
                model = MODELS[clf](split_id)
                start = time.perf_counter()
                model.fit(X_train, Y_train)
                fit_time = time.perf_counter() - start
                Y_proba = model.predict_proba(X_test)
                Y_pred = (Y_proba >= 0.5).astype(int)
                row = {
                    "dataset": dataset_name,
                    "split": split_id,
                    "model": clf,
                    "fit_time_s": fit_time,
                }
                row.update(evaluate(Y_test, Y_pred, Y_proba))
                rows.append(row)
                print(f"{dataset_name} | split {split_id} | model {clf} done")

            pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
