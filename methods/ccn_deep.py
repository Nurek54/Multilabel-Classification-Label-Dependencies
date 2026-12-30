from .ccn import ClassifierChainNetwork
import torch
import math

class DeepCCN(ClassifierChainNetwork):
    def __init__(
            self,
            q=1.0, # l-q norm in loss function
            alpha=0.01, # L2-regularization rate. Lambda in article
            max_iter=500,
            tol=1e-6, # tolerance rate 
            label_order=None,
            init="zeros",
            random_state=26600,
            random_init_scale=0.1,
            hidden_units=0
        ):
        super().__init__(q, alpha, max_iter, tol, label_order, init, random_state, random_init_scale)
        self.hidden_units = hidden_units

    def _init_params(self, m, L):
        params = super()._init_params(self.hidden_units, L)

        gen = torch.Generator().manual_seed(self.random_state)
        V = torch.randn((m, self.hidden_units), generator=gen, dtype=torch.float64) * 1 / math.sqrt(m)
        V.requires_grad_()
        d = torch.randn((self.hidden_units,), generator=gen, dtype=torch.float64) * 1 / math.sqrt(m)
        d.requires_grad_()

        params["V"] = V
        params["d"] = d

        return params
        
    def _forward(self, X, params):
        V = params["V"]
        d = params["d"]

        u = torch.tanh( X @ V + d )
        return super()._forward(u, params)

    def _penalty(self, params):
        W = params["W"]
        C = params["C"]
        V = params["V"]

        m = V.shape[0]
        L = W.shape[1]

        r = m * self.hidden_units + self.hidden_units * L + L*(L-1)/2

        lower_triangular_C = torch.tril(C, -1)
        return (self.alpha / r) * ( pow(torch.norm(W), 2) + pow(torch.norm(lower_triangular_C.T.flatten()), 2) + pow(torch.norm(V), 2))