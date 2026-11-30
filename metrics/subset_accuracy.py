import numpy as np


def subset_accuracy(Y_true, Y_pred):
    # odsetek próbek, dla których cały zbiór etykiet przewidziano bezbłędnie
    return np.mean(np.all(np.asarray(Y_true) == np.asarray(Y_pred), axis=1))
