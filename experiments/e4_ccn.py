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
import math

RANDOM_SEED = 26600
RESULTS_DIR = "results/e4"

MODELS = {
    "CCN_classic": lambda split_id, params: make_pipeline(StandardScaler(), PCA(n_components=0.9), ClassifierChainNetwork(q=params["q"], alpha=params["alpha"], random_state=RANDOM_SEED+split_id, max_iter=5000)),
    "CCN_as_BR": lambda split_id, params: make_pipeline(StandardScaler(), PCA(n_components=0.9), ClassifierChainNetwork(q=params["q"], alpha=params["alpha"], random_state=RANDOM_SEED+split_id, use_chain=False, max_iter=5000)),
    "DeepCCN": lambda split_id, params: make_pipeline(StandardScaler(), PCA(n_components=0.9), DeepCCN(random_state=RANDOM_SEED+split_id, hidden_units=params["hidden_units"], max_iter=5000, alpha=params["alpha"])),
}

def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for dataset_name in datasets:
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)
        rows = []

        for split_id, s in enumerate(splits):
            X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
            X_train_full, Y_train_full = X[s["train"]], Y[s["train"]]
            X_val,   Y_val   = X[s["val"]],         Y[s["val"]]
            X_test,  Y_test  = X[s["test"]],        Y[s["test"]]

            q_search = [1, 1.5, 2, 3, 5]
            alpha_search = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25]
            hidden_units_search = [4, 8, 16]

            for clf in MODELS:
                best_score = math.inf
                best_params = None

                if clf in ["CCN_classic", "CCN_as_BR"]:
                    for q in q_search:
                        for alpha in alpha_search:
                            params = {"q": q, "alpha": alpha, "hidden_units": 0}
                            model = MODELS[clf](split_id, params)
                            model.fit(X_train, Y_train)
                            Y_proba = model.predict_proba(X_val)
                            Y_pred = (Y_proba >= 0.5).astype(int)
                            ev = evaluate(Y_val, Y_pred, Y_proba) 
                            hamming_loss_val = ev["hamming_loss"]
                            if hamming_loss_val < best_score:
                                best_score = hamming_loss_val
                                best_params = params

                elif clf == "DeepCCN":
                    for hidden_units in hidden_units_search:
                        for alpha in alpha_search:
                            params = {"q": 1.0, "alpha": alpha, "hidden_units": hidden_units}
                            model = MODELS[clf](split_id, params)
                            model.fit(X_train, Y_train)
                            Y_proba = model.predict_proba(X_val)
                            Y_pred = (Y_proba >= 0.5).astype(int)
                            ev = evaluate(Y_val, Y_pred, Y_proba) 
                            hamming_loss_val = ev["hamming_loss"]
                            if hamming_loss_val < best_score:
                                best_score = hamming_loss_val
                                best_params = params

                final_model = MODELS[clf](split_id, best_params)
                start = time.perf_counter()
                final_model.fit(X_train_full, Y_train_full)
                fit_time = time.perf_counter() - start
                Y_proba = final_model.predict_proba(X_test)
                Y_pred = (Y_proba >= 0.5).astype(int)
                row = {
                    "dataset": dataset_name,
                    "split": split_id,
                    "model": clf,
                    "fit_time_s": fit_time,
                    "best_q": best_params["q"],
                    "best_alpha": best_params["alpha"],
                    "best_hidden_units": best_params["hidden_units"],
                    "hamming_loss_val": best_score,
                }
                row.update(evaluate(Y_test, Y_pred, Y_proba))
                rows.append(row)
                print(f"{dataset_name} | split {split_id} | model {clf} done")

            pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
