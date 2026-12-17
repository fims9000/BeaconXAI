"""Self-explaining counterfactual concept architecture (BEACON-C).

The core is modality-agnostic: it accepts any finite 2-D representation
``X [N, D]`` (tabular vectors, flattened images, window features, embeddings).
Concepts are real training examples selected as class-wise medoids.  An MLP
encoder is trained to align each example with same-class concept references
and separate it from its hardest opposite-class counterfactual concept.

Prediction is computed directly from concept similarities::

    s_k(x) = cos(f(x), f(r_k)) / tau          (or -||f(x)-f(r_k)||^2 / tau)
    g_c(x) = logsumexp_{k: y_k = c} s_k(x)

Thus concept similarities are the model's own evidence, not a post-hoc
approximation.  For the predicted class ``c``, with responsibilities
``pi_k = softmax_{k: y_k=c}(s_k)``::

    g_c(x) = sum_k pi_k(x) * s_k(x) + H(pi(x))

exactly, where ``H`` is the Shannon entropy of the responsibility weights.
The nearest concept of a different class is the native counterfactual concept
of ``x``; every concept also stores its nearest opposite-class counterfactual
twin.  No additional model queries are required to explain a prediction.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans


def _validate_parameters(**kwargs: Any) -> None:
    if not isinstance(kwargs["k_per_class"], (int, np.integer)) or kwargs["k_per_class"] < 1:
        raise ValueError("k_per_class must be a positive integer")
    if not isinstance(kwargs["hidden"], (int, np.integer)) or kwargs["hidden"] < 1:
        raise ValueError("hidden must be a positive integer")
    if not isinstance(kwargs["embedding_dim"], (int, np.integer)) or kwargs["embedding_dim"] < 1:
        raise ValueError("embedding_dim must be a positive integer")
    if not np.isfinite(kwargs["tau"]) or kwargs["tau"] <= 0:
        raise ValueError("tau must be a positive finite number")
    if not np.isfinite(kwargs["lr"]) or kwargs["lr"] <= 0:
        raise ValueError("lr must be a positive finite number")
    if not isinstance(kwargs["epochs"], (int, np.integer)) or kwargs["epochs"] < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(kwargs["batch_size"], (int, np.integer)) or kwargs["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    if not np.isfinite(kwargs["counterfactual_margin"]) or kwargs["counterfactual_margin"] < 0:
        raise ValueError("counterfactual_margin must be nonnegative")
    if not np.isfinite(kwargs["counterfactual_weight"]) or kwargs["counterfactual_weight"] < 0:
        raise ValueError("counterfactual_weight must be nonnegative")
    if not np.isfinite(kwargs["weight_decay"]) or kwargs["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative")
    if not isinstance(kwargs["seed"], (int, np.integer)):
        raise ValueError("seed must be an integer")


def _validate_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D [n_samples, n_features]")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must contain at least two samples and one feature")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return arr


def _validate_labels(y: np.ndarray, n_samples: int) -> np.ndarray:
    lab = np.asarray(y)
    if lab.ndim != 1 or len(lab) != n_samples:
        raise ValueError("y must be 1-D with one label per sample")
    if len(np.unique(lab)) < 2:
        raise ValueError("at least two classes are required")
    return lab


def select_concept_references(X: np.ndarray, y: np.ndarray,
                              k_per_class: int, seed: int = 57) -> np.ndarray:
    """Select grounded prototype concepts: class-wise k-medoids of TRAIN rows.

    Returns sorted-by-class row indices into ``X``.  The references are actual
    observations, never synthetic centroids.
    """
    X = _validate_matrix(X)
    y = _validate_labels(y, len(X))
    if not isinstance(k_per_class, (int, np.integer)) or k_per_class < 1:
        raise ValueError("k_per_class must be a positive integer")
    chosen_all: list[int] = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        k = min(int(k_per_class), len(idx))
        if k == len(idx):
            chosen = list(map(int, idx))
        else:
            km = KMeans(n_clusters=k, n_init=5, random_state=int(seed), max_iter=100).fit(X[idx])
            chosen = []
            for cluster in range(k):
                members = idx[km.labels_ == cluster]
                if len(members) == 0:
                    continue
                sub = X[members]
                sq = ((sub * sub).sum(axis=1)[:, None]
                      + (sub * sub).sum(axis=1)[None, :]
                      - 2.0 * (sub @ sub.T))
                # Deterministic tie break by original row order.
                chosen.append(int(members[int(np.argmin(np.sum(sq, axis=1)))]))
            # Defensive fallback if an empty KMeans cluster occurred.
            if len(chosen) < k:
                for candidate in idx:
                    if int(candidate) not in chosen:
                        chosen.append(int(candidate))
                    if len(chosen) == k:
                        break
        chosen_all.extend(sorted(chosen))
    return np.asarray(chosen_all, dtype=int)


class ConceptArchitecture:
    """Counterfactual prototype concept classifier with exact native explanations."""

    def __init__(
        self,
        *,
        k_per_class: int = 8,
        hidden: int = 64,
        embedding_dim: int = 24,
        tau: float = 1.0,
        lr: float = 2e-3,
        epochs: int = 350,
        batch_size: int = 256,
        residual: bool = True,
        counterfactual_margin: float = 0.5,
        counterfactual_weight: float = 0.5,
        weight_decay: float = 1e-4,
        seed: int = 57,
        standardize: bool = True,
        normalize: bool = True,
    ):
        _validate_parameters(
            k_per_class=k_per_class, hidden=hidden, embedding_dim=embedding_dim,
            tau=tau, lr=lr, epochs=epochs, batch_size=batch_size,
            counterfactual_margin=counterfactual_margin,
            counterfactual_weight=counterfactual_weight,
            weight_decay=weight_decay, seed=seed,
        )
        if not isinstance(residual, (bool, np.bool_)):
            raise ValueError("residual must be boolean")
        if not isinstance(standardize, (bool, np.bool_)):
            raise ValueError("standardize must be boolean")
        if not isinstance(normalize, (bool, np.bool_)):
            raise ValueError("normalize must be boolean")
        self.k_per_class = int(k_per_class)
        self.hidden = int(hidden)
        self.embedding_dim = int(embedding_dim)
        self.tau = float(tau)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.residual = bool(residual)
        self.counterfactual_margin = float(counterfactual_margin)
        self.counterfactual_weight = float(counterfactual_weight)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.standardize = bool(standardize)
        self.normalize = bool(normalize)
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def get_params(self) -> dict[str, Any]:
        return {
            "k_per_class": self.k_per_class,
            "hidden": self.hidden,
            "embedding_dim": self.embedding_dim,
            "tau": self.tau,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "residual": self.residual,
            "counterfactual_margin": self.counterfactual_margin,
            "counterfactual_weight": self.counterfactual_weight,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "standardize": self.standardize,
            "normalize": self.normalize,
        }

    def _transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape [n_samples, {self.n_features_}]")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite")
        return (X - self.mean_) / self.scale_

    def _init_params(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        D, H, d = self.n_features_, self.hidden, self.embedding_dim
        params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / D), (D, H)),
            "b1": np.zeros(H),
            "W2": rng.normal(0.0, np.sqrt(2.0 / H), (H, d)),
            "b2": np.zeros(d),
        }
        if self.residual:
            params["Wl"] = rng.normal(0.0, np.sqrt(1.0 / D), (D, d))
        return params

    def _encode_batch(self, Xscaled: np.ndarray, params: dict[str, np.ndarray]
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return hidden pre-activation output, raw embedding, unit embedding, norm."""
        h = np.tanh(Xscaled @ params["W1"] + params["b1"])
        z_raw = h @ params["W2"] + params["b2"]
        if self.residual:
            z_raw = z_raw + Xscaled @ params["Wl"]
        if self.normalize:
            norms = np.linalg.norm(z_raw, axis=1, keepdims=True)
            z = z_raw / np.maximum(norms, 1e-12)
        else:
            norms = np.ones((len(Xscaled), 1), dtype=np.float64)
            z = z_raw
        return h, z_raw, z, norms

    def _similarities(self, Zx: np.ndarray, Zr: np.ndarray) -> np.ndarray:
        if self.normalize:
            return (Zx @ Zr.T) / self.tau
        diff = Zx[:, None, :] - Zr[None, :, :]
        return -np.sum(diff * diff, axis=2) / self.tau

    def _logits_from_similarities(self, s: np.ndarray) -> np.ndarray:
        out = np.empty((len(s), self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            sc = s[:, self.concept_class_indices_ == c]
            m = np.max(sc, axis=1, keepdims=True)
            out[:, c] = (m + np.log(np.sum(np.exp(sc - m), axis=1, keepdims=True)))[:, 0]
        return out

    @staticmethod
    def _softmax_rows(z: np.ndarray) -> np.ndarray:
        m = np.max(z, axis=1, keepdims=True)
        e = np.exp(z - m)
        return e / np.sum(e, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConceptArchitecture":
        X = _validate_matrix(X)
        y = _validate_labels(y, len(X))
        self.n_features_ = int(X.shape[1])
        self.classes_ = np.unique(y)
        self.n_classes_ = int(len(self.classes_))
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray([self.class_index_[int(v)] for v in y], dtype=int)

        if self.standardize:
            self.mean_ = X.mean(axis=0)
            scale = X.std(axis=0)
            scale = np.where(scale < 1e-12, 1.0, scale)
            self.scale_ = scale
        else:
            self.mean_ = np.zeros(self.n_features_)
            self.scale_ = np.ones(self.n_features_)
        Xs = (X - self.mean_) / self.scale_

        # Grounded concepts are selected on the training representation only.
        references = select_concept_references(Xs, y, self.k_per_class, self.seed)
        self.reference_indices_ = references.astype(int)
        self.reference_inputs_ = X[references].copy()
        self.reference_scaled_ = Xs[references].copy()
        self.concept_classes_ = y[references].copy()
        self.concept_class_indices_ = np.asarray(
            [self.class_index_[int(v)] for v in self.concept_classes_], dtype=int
        )
        self.n_concepts_ = int(len(references))
        class_masks = [self.concept_class_indices_ == c for c in range(self.n_classes_)]

        rng = np.random.default_rng(self.seed)
        params = self._init_params(rng)
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(val) for k, val in params.items()}
        step = 0
        N = len(Xs)
        B = min(self.batch_size, N)
        R = self.reference_scaled_
        self.loss_history_: list[float] = []

        for epoch in range(self.epochs):
            perm = rng.permutation(N)
            lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * epoch / self.epochs))
            epoch_ce = 0.0
            epoch_cf = 0.0
            epoch_batches = 0
            for start in range(0, N, B):
                idx = perm[start:start + B]
                xb = Xs[idx]
                yb = y_idx[idx]
                n_batch = len(xb)
                A = np.concatenate([xb, R], axis=0)
                h, z_raw, z, norms = self._encode_batch(A, params)
                Zx, Zr = z[:n_batch], z[n_batch:]
                s = self._similarities(Zx, Zr)
                logits = self._logits_from_similarities(s)
                prob = self._softmax_rows(logits)
                ar = np.arange(n_batch)
                ce = -np.mean(np.log(prob[ar, yb] + 1e-12))
                dlog = (prob.copy() - np.eye(self.n_classes_)[yb]) / n_batch

                cf_loss = 0.0
                if self.counterfactual_margin > 0 and self.counterfactual_weight > 0:
                    own = logits[ar, yb]
                    mask = np.ones_like(logits, dtype=bool)
                    mask[ar, yb] = False
                    other_scores = np.where(mask, logits, -np.inf)
                    other = np.max(other_scores, axis=1)
                    rival_arg = np.argmax(other_scores, axis=1)
                    hinge = np.maximum(0.0, self.counterfactual_margin - (own - other))
                    active = hinge > 0
                    if np.any(active):
                        cf_loss = float(np.mean(hinge))
                        coef = self.counterfactual_weight * active.astype(np.float64) / n_batch
                        dlog[ar, yb] -= coef
                        dlog[ar, rival_arg] += coef
                epoch_ce += float(ce)
                epoch_cf += self.counterfactual_weight * cf_loss
                epoch_batches += 1

                ds = np.zeros_like(s)
                for c, mask_c in enumerate(class_masks):
                    sc = s[:, mask_c]
                    mm = np.max(sc, axis=1, keepdims=True)
                    w = np.exp(sc - mm)
                    w = w / np.sum(w, axis=1, keepdims=True)
                    ds[:, mask_c] = w * dlog[:, [c]]

                if self.normalize:
                    dZx_unit = (ds @ Zr) / self.tau
                    dZr_unit = (ds.T @ Zx) / self.tau
                    dZx = (dZx_unit - Zx * np.sum(dZx_unit * Zx, axis=1, keepdims=True)
                           ) / np.maximum(norms[:n_batch], 1e-12)
                    dZr = (dZr_unit - Zr * np.sum(dZr_unit * Zr, axis=1, keepdims=True)
                           ) / np.maximum(norms[n_batch:], 1e-12)
                else:
                    diff = Zx[:, None, :] - Zr[None, :, :]
                    dd2 = -ds / self.tau
                    dZx = 2.0 * np.einsum("bm,bmd->bd", dd2, diff)
                    dZr = -2.0 * np.einsum("bm,bmd->md", dd2, diff)
                dZ = np.concatenate([dZx, dZr], axis=0)

                grads = {
                    "W2": h.T @ dZ,
                    "b2": np.sum(dZ, axis=0),
                }
                if self.residual:
                    grads["Wl"] = A.T @ dZ
                dh = dZ @ params["W2"].T
                dpre = dh * (1.0 - h * h)
                grads["W1"] = A.T @ dpre
                grads["b1"] = np.sum(dpre, axis=0)
                for name in list(grads):
                    if name.startswith("W") and self.weight_decay:
                        grads[name] = grads[name] + self.weight_decay * params[name]

                step += 1
                for name in params:
                    g = grads[name]
                    m[name] = 0.9 * m[name] + 0.1 * g
                    v[name] = 0.999 * v[name] + 0.001 * (g * g)
                    mhat = m[name] / (1.0 - 0.9 ** step)
                    vhat = v[name] / (1.0 - 0.999 ** step)
                    params[name] -= lr_t * mhat / (np.sqrt(vhat) + 1e-8)
            self.loss_history_.append(
                (epoch_ce + epoch_cf) / max(epoch_batches, 1)
            )

        self.encoder_params_ = {k: val.copy() for k, val in params.items()}
        self.train_loss_ = float(self.loss_history_[-1])
        _, _, Zr, _ = self._encode_batch(self.reference_scaled_, self.encoder_params_)
        self.reference_embeddings_ = Zr
        # Each concept gets its nearest opposite-class concept as counterfactual twin.
        sim_ref = self._similarities(Zr, Zr)
        cf_map = np.zeros(self.n_concepts_, dtype=int)
        for k in range(self.n_concepts_):
            row = sim_ref[k].copy()
            same = self.concept_class_indices_ == self.concept_class_indices_[k]
            row[same] = -np.inf
            cf_map[k] = int(np.argmax(row))
        self.counterfactual_map_ = cf_map
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Prediction and native explanations
    # ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")

    def encode(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        Xs = self._transform(X)
        _, _, z, _ = self._encode_batch(Xs, self.encoder_params_)
        return z

    def prototype_similarities(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        Zx = self.encode(X)
        return self._similarities(Zx, self.reference_embeddings_)

    def class_evidence(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._logits_from_similarities(self.prototype_similarities(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax_rows(self.class_evidence(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.class_evidence(X)
        return self.classes_[np.argmax(logits, axis=1)]

    def concept_cards(self) -> list[dict[str, Any]]:
        self._check_fitted()
        cards = []
        for k in range(self.n_concepts_):
            cf = int(self.counterfactual_map_[k])
            cards.append({
                "concept_id": k,
                "class_label": int(self.concept_classes_[k]),
                "reference_index": int(self.reference_indices_[k]),
                "counterfactual_concept_id": cf,
                "counterfactual_class_label": int(self.concept_classes_[cf]),
                "counterfactual_reference_index": int(self.reference_indices_[cf]),
            })
        return cards

    def explain(self, X: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        """Return prediction, exact concept contributions and counterfactual concept.

        The method calls the encoder once for the whole batch.  It performs no
        perturbations and does not query any external black-box model.
        """
        self._check_fitted()
        if not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape [n_samples, {self.n_features_}]")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        X = arr
        Zx = self.encode(X)
        s = self._similarities(Zx, self.reference_embeddings_)
        logits = self._logits_from_similarities(s)
        probs = self._softmax_rows(logits)
        pred_idx = np.argmax(logits, axis=1)
        N = len(X)
        responsibilities = np.zeros_like(s)
        contributions = np.zeros_like(s)
        entropies = np.zeros((N, self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            mask = self.concept_class_indices_ == c
            sc = s[:, mask]
            mm = np.max(sc, axis=1, keepdims=True)
            w = np.exp(sc - mm)
            w = w / np.sum(w, axis=1, keepdims=True)
            responsibilities[:, mask] = w
            contributions[:, mask] = w * sc
            logw = np.where(w > 0, np.log(np.maximum(w, 1e-300)), 0.0)
            entropies[:, c] = -np.sum(w * logw, axis=1)

        records = []
        cf_map = self.counterfactual_map_
        for i in range(N):
            yhat = int(pred_idx[i])
            own_mask = np.flatnonzero(self.concept_class_indices_ == yhat)
            other_mask = np.flatnonzero(self.concept_class_indices_ != yhat)
            matched = int(own_mask[np.argmax(s[i, own_mask])])
            cf_id = int(other_mask[np.argmax(s[i, other_mask])])
            other_logits = logits[i].copy()
            other_logits[yhat] = -np.inf
            rival = int(np.argmax(other_logits))
            order = own_mask[np.argsort(-s[i, own_mask], kind="stable")][:top_k]
            top_concepts = [{
                "concept_id": int(k),
                "class_label": int(self.concept_classes_[k]),
                "reference_index": int(self.reference_indices_[k]),
                "similarity": float(s[i, k]),
                "responsibility": float(responsibilities[i, k]),
                "contribution": float(contributions[i, k]),
                "counterfactual_twin_id": int(cf_map[k]),
            } for k in order]
            recon = float(np.sum(contributions[i, own_mask]) + entropies[i, yhat])
            pred_logit = float(logits[i, yhat])
            records.append({
                "sample_position": int(i),
                "predicted_label": int(self.classes_[yhat]),
                "predicted_class_index": yhat,
                "class_evidence": logits[i].tolist(),
                "probabilities": probs[i].tolist(),
                "class_margin": float(pred_logit - other_logits[rival]),
                "rival_class_label": int(self.classes_[rival]),
                "matched_concept_id": matched,
                "matched_class_label": int(self.concept_classes_[matched]),
                "matched_reference_index": int(self.reference_indices_[matched]),
                "matched_similarity": float(s[i, matched]),
                "matched_contribution": float(contributions[i, matched]),
                "concept_entropy": float(entropies[i, yhat]),
                "counterfactual_concept_id": cf_id,
                "counterfactual_class_label": int(self.concept_classes_[cf_id]),
                "counterfactual_reference_index": int(self.reference_indices_[cf_id]),
                "counterfactual_similarity": float(s[i, cf_id]),
                "concept_margin": float(s[i, matched] - s[i, cf_id]),
                "top_concepts": top_concepts,
                "exact_decomposition_error": float(abs(recon - pred_logit)),
            })
        return {
            "n_samples": N,
            "predicted_labels": self.classes_[pred_idx],
            "class_evidence": logits,
            "probabilities": probs,
            "similarities": s,
            "responsibilities": responsibilities,
            "contributions": contributions,
            "concept_entropies": entropies,
            "records": records,
        }

    def explain_one(self, x: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        self._check_fitted()
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError("explain_one expects a single vector or [1, D] array")
        return self.explain(arr, top_k=top_k)["records"][0]
