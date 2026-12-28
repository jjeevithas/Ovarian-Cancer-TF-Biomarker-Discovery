"""
GPU-accelerated deep neural network classifier (PyTorch).

Implemented as a scikit-learn–compatible estimator (fit / predict /
predict_proba, get_params / set_params) so it plugs directly into
train_test_split, cross_val_score and clone(). Training and inference run on the
GPU when one is available (config.get_torch_device()), otherwise on the CPU.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

import config as C


class TorchDNNClassifier(BaseEstimator, ClassifierMixin):
    """A small multi-layer perceptron trained with Adam on GPU/CPU."""

    def __init__(self, hidden=C.DNN_HIDDEN, epochs=C.DNN_EPOCHS, lr=C.DNN_LR,
                 batch_size=C.DNN_BATCH_SIZE, dropout=0.2,
                 random_state=C.RANDOM_SEED):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    def _build(self, n_features, n_classes):
        import torch
        import torch.nn as nn

        layers, prev = [], n_features
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        import torch

        torch.manual_seed(self.random_state)
        self.device_ = C.get_torch_device()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)

        Xt = torch.tensor(X, device=self.device_)
        yt = torch.tensor(y_idx, dtype=torch.long, device=self.device_)

        self.model_ = self._build(X.shape[1], len(self.classes_)).to(self.device_)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                               weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()

        n = X.shape[0]
        self.model_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device_)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                out = self.model_(Xt[idx])
                loss = loss_fn(out, yt[idx])
                loss.backward()
                opt.step()
        return self

    # ------------------------------------------------------------------ #
    def _forward_proba(self, X):
        import torch

        self.model_.eval()
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            logits = self.model_(torch.tensor(X, device=self.device_))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict_proba(self, X):
        return self._forward_proba(X)

    def predict(self, X):
        probs = self._forward_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
