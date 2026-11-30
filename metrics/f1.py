from sklearn.metrics import f1_score


def macro_f1(Y_true, Y_pred):
    # średnia z F1 liczonych osobno dla każdej etykiety
    return f1_score(Y_true, Y_pred, average="macro", zero_division=0)


def micro_f1(Y_true, Y_pred):
    # F1 liczone na wszystkich parach (próbka, etykieta) łącznie
    return f1_score(Y_true, Y_pred, average="micro", zero_division=0)
