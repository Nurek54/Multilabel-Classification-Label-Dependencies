import numpy as np


def one_error(Y_true, Y_proba):
    # odsetek próbek, dla których etykieta z najwyższym prawdopodobieństwem nie jest prawdziwa
    Y_true = np.asarray(Y_true)
    top = np.argmax(Y_proba, axis=1)
    return np.mean(Y_true[np.arange(len(Y_true)), top] == 0)
