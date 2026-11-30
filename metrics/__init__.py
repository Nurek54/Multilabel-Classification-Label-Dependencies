"""
Miary jakości klasyfikacji wieloetykietowej.

Miary oparte na predykcjach 0/1 (zależą od progu):
    hamming_loss, subset_accuracy, macro_f1, micro_f1
Miary rankingowe, liczone z prawdopodobieństw (nie zależą od progu):
    ranking_loss, average_precision, one_error, coverage

Użycie:
    from metrics import evaluate
    wyniki = evaluate(Y_test, Y_pred, Y_proba)
"""
from .hamming_loss import hamming_loss
from .subset_accuracy import subset_accuracy
from .f1 import macro_f1, micro_f1
from .ranking_loss import ranking_loss
from .average_precision import average_precision
from .one_error import one_error
from .coverage import coverage

PREDICTION_METRICS = {
    "hamming_loss": hamming_loss,
    "subset_accuracy": subset_accuracy,
    "macro_F1": macro_f1,
    "micro_F1": micro_f1,
}

RANKING_METRICS = {
    "ranking_loss": ranking_loss,
    "average_precision": average_precision,
    "one_error": one_error,
    "coverage": coverage,
}


def evaluate(Y_true, Y_pred, Y_proba=None):
    # liczy wszystkie miary; rankingowe tylko wtedy, gdy podano prawdopodobieństwa
    wyniki = {name: float(fn(Y_true, Y_pred)) for name, fn in PREDICTION_METRICS.items()}
    if Y_proba is not None:
        wyniki.update({name: float(fn(Y_true, Y_proba)) for name, fn in RANKING_METRICS.items()})
    return wyniki
