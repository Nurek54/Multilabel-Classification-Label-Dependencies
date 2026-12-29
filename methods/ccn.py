from sklearn.base import BaseEstimator, ClassifierMixin
import torch 

class ClassifierChainNetwork(BaseEstimator, ClassifierMixin):
    def __init__(
            self,
            q=1.0, # l-q norm in loss function
            alpha=0.01, # L2-regularization rate. Lambda in article
            max_iter=500,
            tol=1e-6, # tolerance rate 
            label_order=None,
            init="zeros",
            random_state=None,
            random_init_scale=0.1
        ):
        self.q = q
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.label_order = label_order
        self.init = init
        self.random_state = random_state
        self.random_init_scale = random_init_scale

    def _init_params(self, m, L):
        if self.init == "zeros":
            b = torch.zeros((L,), dtype=torch.float64, requires_grad=True) # label bias
            W = torch.zeros((L, m), dtype=torch.float64, requires_grad=True) # relation between labels and features
            C = torch.zeros((L, L), dtype=torch.float64, requires_grad=True) # dependencies between labels
        elif self.init == "random":
            gen = torch.Generator().manual_seed(self.random_state)
            b = torch.randn((L,), generator=gen, dtype=torch.float64) * self.random_init_scale
            b.requires_grad_()
            W = torch.randn((L, m), generator=gen, dtype=torch.float64) * self.random_init_scale
            W.requires_grad_()
            C = torch.randn((L, L), generator=gen, dtype=torch.float64) * self.random_init_scale
            C.requires_grad_()
        return (b, W, C)
        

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