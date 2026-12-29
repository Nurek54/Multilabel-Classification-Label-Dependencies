from sklearn.base import BaseEstimator, ClassifierMixin


class ClassifierChainNetwork(BaseEstimator, ClassifierMixin):
    def __init__(
            self,
            q=1.0, # l-q norm in loss function
            alpha=0.01, # L2-regularization rate. Lambda in article
            max_iter=0,
            tol=0, # tolerance rate 
            label_order=None,
            init="zeros",
            random_state=None
        ):
        self.q = q
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.label_order = label_order
        self.init = init
        self.random_state = random_state

    def _init_params():
        pass

    def _forward():
        pass

    def _loss():
        pass

    def _fit_params():
        pass

    def fit():
        pass

    def predict_proba():
        pass

    def predict():
        pass