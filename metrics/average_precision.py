from sklearn.metrics import label_ranking_average_precision_score


def average_precision(Y_true, Y_proba):
    # dla każdej prawdziwej etykiety: jaka część etykiet ocenionych wyżej od niej też jest prawdziwa,
    # uśrednione po etykietach i próbkach; im więcej tym lepiej
    return label_ranking_average_precision_score(Y_true, Y_proba)
