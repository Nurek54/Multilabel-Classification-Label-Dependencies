import os
import sys
import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data import DATASETS, load_dataset
from methods import BinaryRelevance, ClassifierChain, EnsembleClassifierChains
from metrics import evaluate
from .generate_splits import load_splits

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

RANDOM_SEED = 26600
RESULTS_DIR = "results/e1"
N_JOBS = -1  # liczba procesów, -1 = wszystkie rdzenie

multilabel_methods = {
    "BR":  lambda base: BinaryRelevance(base_estimator=base),
    "CC":  lambda base: ClassifierChain(base_estimator=base, random_state=RANDOM_SEED),
    "ECC": lambda base: EnsembleClassifierChains(base_estimator=base, n_chains=10,
                                                 random_state=RANDOM_SEED),
}

base_classifiers = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "decision_tree": DecisionTreeClassifier(random_state=RANDOM_SEED),
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED)),
}


def run_one(dataset_name, split_id, s, method_name, clf_name, X, Y):
    # każde zadanie liczy się w osobnym procesie, który nie dziedziczy filtrów ostrzeżeń
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
    X_train, Y_train = X[s["train_inner"]], Y[s["train_inner"]]
    X_test, Y_test = X[s["test"]], Y[s["test"]]

    model = multilabel_methods[method_name](clone(base_classifiers[clf_name]))
    model.fit(X_train, Y_train)
    Y_proba = model.predict_proba(X_test)
    Y_pred = (Y_proba >= 0.5).astype(int)

    row = {
        "dataset": dataset_name,
        "split": split_id,
        "method": method_name,
        "base_classifier": clf_name,
    }
    row.update(evaluate(Y_test, Y_pred, Y_proba))
    return row


def main(datasets):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for dataset_name in datasets:
        X, Y = load_dataset(dataset_name)
        splits = load_splits(dataset_name)

        # każda kombinacja (fold, metoda, klasyfikator bazowy) to niezależne zadanie
        rows = Parallel(n_jobs=N_JOBS, verbose=10)(
            delayed(run_one)(dataset_name, split_id, s, method_name, clf_name, X, Y)
            for split_id, s in enumerate(splits)
            for method_name in multilabel_methods
            for clf_name in base_classifiers
        )
        pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/{dataset_name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
