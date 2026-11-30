from sklearn.metrics import coverage_error


def coverage(Y_true, Y_proba):
    # ile pozycji w rankingu etykiet trzeba średnio przejść, żeby objąć wszystkie prawdziwe etykiety;
    # odejmujemy 1 jak w literaturze (sklearn liczy pozycje od 1); im mniej tym lepiej
    return coverage_error(Y_true, Y_proba) - 1
