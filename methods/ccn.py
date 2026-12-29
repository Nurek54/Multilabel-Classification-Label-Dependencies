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
            W = torch.zeros((m, L), dtype=torch.float64, requires_grad=True) # relation between labels and features
            C = torch.zeros((L, L), dtype=torch.float64, requires_grad=True) # dependencies between labels
        elif self.init == "random":
            gen = torch.Generator().manual_seed(self.random_state)
            b = torch.randn((L,), generator=gen, dtype=torch.float64) * self.random_init_scale
            b.requires_grad_()
            W = torch.randn((m, L), generator=gen, dtype=torch.float64) * self.random_init_scale
            W.requires_grad_()
            C = torch.randn((L, L), generator=gen, dtype=torch.float64) * self.random_init_scale
            C.requires_grad_()
        return (b, W, C)
        

    def _forward(self, X, b, W, C):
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

    def _loss(self, X, Y, b, W, C):
        P = self._forward(X, b, W, C)
        H = self._label_losses(Y, P)
        data_loss = self._data_loss(H, self.q)
        m = X.shape[1]
        L = Y.shape[1]
        r = m * L + L*(L-1)/2 # total number of elements in W and C (we treat C as lower triangular matrix)
        
        lower_triangular_C = torch.tril(C, -1)
        # Equation (3) in section 3.2.1
        final_loss = data_loss + (self.alpha / r) * ( pow(torch.norm(W), 2) + pow(torch.norm(lower_triangular_C.T.flatten()), 2))
        return final_loss

    def _fit_params(self, X, Y, b, W, C):
        def closure():
            lbfgs.zero_grad()
            objective = self._loss(X, Y, b, W, C)
            objective.backward()
            return objective
        
        lbfgs = torch.optim.LBFGS(params=[b, W, C], max_iter=self.max_iter, tolerance_change=self.tol, line_search_fn="strong_wolfe")
        lbfgs.step(closure)
        with torch.no_grad():
            self.loss_ = self._loss(X, Y, b, W, C).item()

    def fit():
        pass

    def predict_proba():
        pass

    def predict():
        pass