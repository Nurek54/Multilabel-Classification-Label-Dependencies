from sklearn.base import BaseEstimator, ClassifierMixin
import torch 
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
import numpy as np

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
            random_init_scale=0.1,
            use_chain=True
        ):
        self.q = q
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.label_order = label_order
        self.init = init
        self.random_state = random_state
        self.random_init_scale = random_init_scale
        self.use_chain = use_chain

    def _init_params(self, m, L):
        if self.init == "zeros":
            b = torch.zeros((L,), dtype=torch.float64, requires_grad=True) # label bias
            W = torch.zeros((m, L), dtype=torch.float64, requires_grad=True) # relation between labels and features
            C = torch.zeros((L, L), dtype=torch.float64, requires_grad=True) # dependencies between labels
        elif self.init == "random":
            gen = torch.Generator().manual_seed(self.random_state)
            b = torch.randn((L,), generator=gen, dtype=torch.float64) * self.random_init_scale
            b.requires_grad_()
            W = torch.randn((m, L), generator=gen, dtype=torch.float64) * self.random_init_scale
            W.requires_grad_()
            if self.use_chain == True:
                C = torch.randn((L, L), generator=gen, dtype=torch.float64) * self.random_init_scale
                C.requires_grad_()
            else:
                C = torch.zeros((L, L), dtype=torch.float64, requires_grad=True)
        params = {}
        params["b"] = b
        params["W"] = W
        params["C"] = C

        return params
        

    def _forward(self, X, params):
        W = params["W"]
        b = params["b"]
        C = params["C"]

        L = W.shape[1]
        z0 = b + X @ W
        p0 = torch.sigmoid(z0[:, 0])
        label_probabilites = [p0]

        for label in range(1, L):
            # Equation (2) in section 3.1. Delta function in this case is just standard multiplication as suggested in equation (4)
            previous = torch.stack(label_probabilites, dim=1)
            z_label = z0[:, label] + previous @ C[label, 0:label]
            p_label = torch.sigmoid(z_label)
            label_probabilites.append(p_label)

        return torch.stack(label_probabilites, dim=1) # (n, L) = probability for every label for every example

    def _label_losses(self, Y, P):
        P = torch.clip(P, 1e-12, 1 - 1e-12)
        H = -torch.log(P) * Y + (-1) * torch.log(1-P) * (1-Y)
        return H

    def _data_loss(self, H, q):
        L_i = pow( torch.sum( pow( torch.abs(H), q), dim=1 ), 1/q)
        L = 1 / (H.shape[0] * pow(H.shape[1], 1/q)) * torch.sum(L_i)
        return L


    def _penalty(self, params):
        W = params["W"]
        m = W.shape[0]
        L = W.shape[1]

        if self.use_chain == True:
            C = params["C"]
            r = m * L + L*(L-1)/2 # total number of elements in W and C (we treat C as lower triangular matrix)
            lower_triangular_C = torch.tril(C, -1)
            return (self.alpha / r) * ( pow(torch.norm(W), 2) + pow(torch.norm(lower_triangular_C.T.flatten()), 2))
        else:
            r = m * L
            return (self.alpha / r) * ( pow(torch.norm(W), 2) )



    def _loss(self, X, Y, params):
        P = self._forward(X, params)
        H = self._label_losses(Y, P)
        data_loss = self._data_loss(H, self.q)
        
        # Equation (3) in section 3.2.1
        final_loss = data_loss + self._penalty(params)
        return final_loss

    def _fit_params(self, X, Y, params):
        def closure():
            lbfgs.zero_grad()
            objective = self._loss(X, Y, params)
            objective.backward()
            return objective

        if self.use_chain == True:
            p = list(params.values())
        else:
            p = [v for k, v in params.items() if k != "C"]

        lbfgs = torch.optim.LBFGS(params=p, max_iter=self.max_iter, tolerance_change=self.tol, line_search_fn="strong_wolfe")
        lbfgs.step(closure)
        with torch.no_grad():
            self.loss_ = self._loss(X, Y, params).item()

    def fit(self, X, Y):
        X, Y = check_X_y(X, Y, multi_output=True)
        X = torch.tensor(X, dtype=torch.float64)
        Y = torch.tensor(Y, dtype=torch.float64)
        m = X.shape[1]
        L = Y.shape[1]

        params = self._init_params(m, L)
        self._fit_params(X, Y, params)

        self.coef_ = {}
        for key in params:
            if key == "C":
                self.coef_[key] = np.tril(params[key].detach().cpu().numpy(), -1) 
            else:
                self.coef_[key] = params[key].detach().cpu().numpy()

        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        X = torch.tensor(X, dtype=torch.float64)

        params = {}
        for key in self.coef_:
            params[key] = torch.from_numpy(self.coef_[key])

        with torch.no_grad():
            return self._forward(X, params).numpy()
    
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)