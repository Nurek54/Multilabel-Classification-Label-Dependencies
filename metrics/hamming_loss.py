import numpy as np


def hamming_loss(Y_true, Y_pred):
    # odsetek błędnie przewidzianych par (próbka, etykieta), im mniej tym lepiej
    return np.mean(np.asarray(Y_true) != np.asarray(Y_pred))
