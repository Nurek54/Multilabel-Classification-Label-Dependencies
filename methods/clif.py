"""
CLIF: Collaborative Learning of label semantIcs and deep label-specific Features.
J.-Y. Hang, M.-L. Zhang, IEEE TPAMI 44(12), 2022, s. 9860-9871.

Jak działa (w skrócie):
  1. Z danych treningowych liczymy, które etykiety często występują razem -> graf etykiet.
  2. Sieć grafowa (GIN) zamienia graf na wektory etykiet: podobne etykiety -> podobne wektory.
  3. Wektor etykiety mówi, które cechy próbki są ważne dla tej etykiety.
  4. Dla każdej etykiety osobny mały klasyfikator mówi "tak" albo "nie".
Wszystko uczy się naraz (jedna funkcja straty).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin

LEAKY_RELU_SLOPE = 0.1


def cooccurrence_graph(Y):
    # A[i][j] = (P(j | i) + P(i | j)) / 2
    n_labels = Y.shape[1]
    label_counts = Y.sum(axis=0)
    pair_counts = Y.T @ Y

    P = np.zeros((n_labels, n_labels))
    for i in range(n_labels):
        if label_counts[i] > 0:
            P[i] = pair_counts[i] / label_counts[i]

    A = (P + P.T) / 2
    np.fill_diagonal(A, 0)
    return A


def correlation_graph(Y):
    # modyfikacja: korelacja ze znakiem, uwzględnia też wykluczanie się etykiet
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.corrcoef(Y, rowvar=False)
    A = np.nan_to_num(A)  # etykiety stałe w zbiorze uczącym dają NaN
    np.fill_diagonal(A, 0)
    return A


def build_label_graph(Y, graph_type):
    if graph_type == "cooccurrence":
        return cooccurrence_graph(Y)
    if graph_type == "correlation":
        return correlation_graph(Y)
    if graph_type == "none":
        return np.zeros((Y.shape[1], Y.shape[1]))
    raise ValueError("adjacency musi być: 'cooccurrence', 'correlation' albo 'none'")


class GINLayer(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
        )

    def forward(self, H, A):
        return self.mlp((1 + self.eps) * H + A @ H)


class CLIFNetwork(nn.Module):

    def __init__(self, n_features, n_labels, d_e, d_z):
        super().__init__()
        self.register_buffer("H0", torch.randn(n_labels, n_labels))

        self.gin1 = GINLayer(n_labels, d_e)
        self.gin2 = GINLayer(d_e, d_e)

        self.feature_layer = nn.Linear(n_features, d_z)
        self.importance_layer = nn.Linear(d_e, d_z)
        self.output_layer = nn.Linear(d_z, d_z)
        # osobny klasyfikator liniowy dla każdej etykiety, trzymany jako jedna macierz wag
        self.classifier_weights = nn.Parameter(torch.empty(n_labels, d_z))
        self.classifier_bias = nn.Parameter(torch.zeros(n_labels))

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, a=LEAKY_RELU_SLOPE)
                nn.init.zeros_(layer.bias)
        nn.init.kaiming_normal_(self.classifier_weights, a=LEAKY_RELU_SLOPE)

    def compute_label_embeddings(self, A):
        H1 = self.gin1(self.H0, A)
        H2 = self.gin2(H1, A)
        return H2 + H1

    def forward(self, x, A):
        E = self.compute_label_embeddings(A)
        x_z = nn.functional.leaky_relu(self.feature_layer(x), LEAKY_RELU_SLOPE)

        # wszystkie etykiety naraz: importance ma wymiar (etykiety, d_z), z ma (próbki, etykiety, d_z)
        importance = torch.sigmoid(self.importance_layer(E))
        z = nn.functional.leaky_relu(self.output_layer(x_z[:, None, :] * importance[None]), LEAKY_RELU_SLOPE)
        logits = (z * self.classifier_weights).sum(dim=2) + self.classifier_bias
        return logits, E


def label_embedding_loss(E, A):
    # podobieństwo cosinusowe wektorów etykiet powinno odpowiadać grafowi A + I
    E_norm = E / E.norm(dim=1, keepdim=True)
    similarity = E_norm @ E_norm.T
    target = A + torch.eye(A.shape[0], device=A.device)
    return ((similarity - target) ** 2).mean()


class CLIF(BaseEstimator, ClassifierMixin):
    """
    adjacency: "cooccurrence" (artykuł), "correlation" (modyfikacja), "none" (ablacja)
    standardize: "auto" standaryzuje tylko cechy, które nie są binarne
    fit(X, Y, X_val, Y_val): jeśli podano zbiór walidacyjny, early stopping korzysta z niego,
    w przeciwnym razie odkładana jest część validation_fraction danych treningowych
    device: "auto" (GPU, jeśli jest dostępne), "cpu" albo "cuda"
    """

    def __init__(self, adjacency="cooccurrence", lambda_le=1.0, d_e=128, d_z=512,
                 n_epochs=500, patience=20, validation_fraction=0.1,
                 batch_size=1000, lr=1e-3, weight_decay=1e-5,
                 standardize="auto", device="auto", random_state=None, verbose=False):
        self.adjacency = adjacency
        self.lambda_le = lambda_le
        self.d_e = d_e
        self.d_z = d_z
        self.n_epochs = n_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.standardize = standardize
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _prepare_X(self, X):
        X = (X - self.mean_) / self.std_
        return torch.tensor(X, dtype=torch.float32, device=self.device_)

    def fit(self, X, Y, X_val=None, Y_val=None):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=int)

        if self.device == "auto":
            self.device_ = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device_ = self.device

        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(int(rng.integers(1_000_000)))

        if X_val is None:
            # brak osobnego zbioru walidacyjnego, więc odkładamy część danych treningowych
            sample_order = rng.permutation(len(X))
            n_held_out = int(self.validation_fraction * len(X))
            X_val, Y_val = X[sample_order[:n_held_out]], Y[sample_order[:n_held_out]]
            X, Y = X[sample_order[n_held_out:]], Y[sample_order[n_held_out:]]
        else:
            X_val = np.asarray(X_val, dtype=float)
            Y_val = np.asarray(Y_val, dtype=int)
        n_val = len(X_val)

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1
        if self.standardize == "auto":
            # standaryzacja rzadkich cech binarnych (medical, enron) pogarszała wyniki
            binary_features = np.all((X == 0) | (X == 1), axis=0)
            self.mean_[binary_features] = 0
            self.std_[binary_features] = 1
        elif not self.standardize:
            self.mean_[:] = 0
            self.std_[:] = 1

        X_train_t = self._prepare_X(X)
        Y_train_t = torch.tensor(Y, dtype=torch.float32, device=self.device_)
        X_val_t = self._prepare_X(X_val)
        Y_val_t = torch.tensor(Y_val, dtype=torch.float32, device=self.device_)

        self.A_ = torch.tensor(build_label_graph(Y, self.adjacency), dtype=torch.float32, device=self.device_)

        self.network_ = CLIFNetwork(X.shape[1], Y.shape[1], self.d_e, self.d_z).to(self.device_)
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)
        bce = nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(self.network_.state_dict())
        epochs_without_improvement = 0

        for epoch in range(self.n_epochs):
            self.network_.train()
            shuffled_idx = rng.permutation(len(X_train_t))
            for start in range(0, len(X_train_t), self.batch_size):
                batch = torch.as_tensor(shuffled_idx[start:start + self.batch_size], device=self.device_)
                logits, E = self.network_(X_train_t[batch], self.A_)
                loss = bce(logits, Y_train_t[batch]) + self.lambda_le * label_embedding_loss(E, self.A_)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if n_val == 0:
                continue
            self.network_.eval()
            with torch.no_grad():
                val_logits, _ = self.network_(X_val_t, self.A_)
                val_loss = bce(val_logits, Y_val_t).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.network_.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if self.verbose:
                print(f"epoka {epoch + 1}: strata walidacyjna = {val_loss:.4f}")
            if epochs_without_improvement >= self.patience:
                break

        if n_val > 0:
            self.network_.load_state_dict(best_weights)
        self.n_epochs_ = epoch + 1
        return self

    def predict_proba(self, X):
        X = self._prepare_X(np.asarray(X, dtype=float))
        self.network_.eval()
        with torch.no_grad():
            logits, _ = self.network_(X, self.A_)
        return torch.sigmoid(logits).cpu().numpy()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def label_embeddings(self):
        self.network_.eval()
        with torch.no_grad():
            return self.network_.compute_label_embeddings(self.A_).cpu().numpy()
