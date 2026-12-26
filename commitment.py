"""Estimate the share of thermal capacity online at each node."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def fit_ridge(
    X: sp.csr_matrix,
    y: np.ndarray,
    train_mask: np.ndarray,
    ridge: float,
    row_weights: np.ndarray,
) -> np.ndarray:
    X_train = X[train_mask]
    y_train = y[train_mask]
    weights = np.asarray(row_weights[train_mask], dtype=float)
    if len(weights) != len(y_train) or not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("Training row weights must be finite, positive, and aligned with the panel.")
    sqrt_weights = np.sqrt(weights)
    X_train = X_train.multiply(sqrt_weights[:, None]).tocsr()
    y_train = y_train * sqrt_weights
    diag = np.full(X.shape[1], float(ridge), dtype=float)
    if len(diag):
        diag[0] = 0.0
    penalty = sp.diags(diag, format="csr")
    lhs = X_train.T @ X_train + penalty
    rhs = X_train.T @ y_train
    return np.asarray(spla.spsolve(lhs.tocsc(), rhs), dtype=float)


def predict_online(market, train_hours):
    """Return baseline and ridge predictions in MW, one column per area."""
    net = market.load - market.renewable
    if not 0 < train_hours < len(net):
        raise ValueError("Both training and evaluation hours are required.")
    system = net.sum(axis=1)
    phase = np.arange(len(net)) * 2 * np.pi / 24
    train = np.arange(len(net)) < train_hours
    baseline = np.empty_like(net)
    ridge = np.empty_like(net)
    for area in range(2):
        features = np.column_stack([net[:, area], system, np.sin(phase), np.cos(phase)])
        means = features[train].mean(axis=0)
        scales = features[train].std(axis=0).clip(min=1e-9)
        design = sp.csr_matrix(np.column_stack([
            np.ones(len(net)), (features - means) / scales
        ]))
        capacity = market.gas[:, area]
        share = market.online[:, area] / capacity
        # Capacity squared converts squared share errors to squared MW errors.
        weights = (capacity / capacity[train].mean()) ** 2
        beta = fit_ridge(design, share, train, ridge=1., row_weights=weights)
        baseline[:, area] = capacity * np.average(share[train], weights=weights[train])
        ridge[:, area] = capacity * np.clip(design @ beta, 0., 1.)
    return baseline, ridge
