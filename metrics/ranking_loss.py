from sklearn.metrics import label_ranking_loss


def ranking_loss(Y_true, Y_proba):
    # odsetek par (etykieta prawdziwa, etykieta nieprawdziwa) ustawionych w złej kolejności,
    # czyli takich, w których nieprawdziwa dostała wyższe prawdopodobieństwo; im mniej tym lepiej
    return label_ranking_loss(Y_true, Y_proba)
