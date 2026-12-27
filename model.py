"""Small, inspectable NumPy implementation of logistic regression and FedAvg."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, log_loss)

CATEGORICAL = ["race", "gender", "age", "admission_type_id",
               "admission_source_id", "insulin", "change", "diabetesMed"]
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
FEATURES = CATEGORICAL + NUMERIC
SEED = 42


def load_data(path):
    frame = pd.read_csv(path, na_values=["?"], low_memory=False)
    required = set(FEATURES + ["readmitted", "patient_nbr"])
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.patient_nbr.isna().any():
        raise ValueError("Missing patient IDs prevent patient-disjoint splitting.")
    if not frame.readmitted.isin(["NO", "<30", ">30"]).all():
        raise ValueError("Unexpected or missing target label.")
    X = frame[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    y = (frame.readmitted != "NO").astype(int).to_numpy()
    return X, y, frame.patient_nbr.to_numpy()


def patient_splits(groups, seed=SEED):
    """Approx. 64/16/20 train/validation/test by patient, not encounter."""
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    pool, test = next(split.split(groups, groups=groups))
    split2 = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed+1)
    fit, val = next(split2.split(pool, groups=groups[pool]))
    return pool[fit], pool[val], test


def preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("impute", SimpleImputer(strategy="constant",
                                                        fill_value="Unknown")),
                               ("encode", OneHotEncoder(handle_unknown="ignore",
                                                        sparse_output=False))]), CATEGORICAL),
    ], sparse_threshold=0)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def probabilities(X, w, b):
    return sigmoid(X @ w + b)


def train_model(X, y, w, b, learning_rate=.05, epochs=5):
    if len(y) == 0:
        raise ValueError("Cannot train an empty client.")
    w = w.copy()
    for _ in range(epochs):
        error = probabilities(X, w, b) - y
        w -= learning_rate * (X.T @ error / len(y))
        b -= learning_rate * error.mean()
    return w, float(b)


def partition_clients(y, clients=3, alpha=.5, seed=SEED):
    """Distribute label classes separately, preserving every sample exactly once."""
    if alpha <= 0 or clients < 2 or len(y) < clients:
        raise ValueError("Invalid client count or Dirichlet alpha.")
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        buckets = [[] for _ in range(clients)]
        for label in (0, 1):
            indices = rng.permutation(np.flatnonzero(y == label))
            counts = rng.multinomial(len(indices), rng.dirichlet([alpha] * clients))
            for k, part in enumerate(np.split(indices, np.cumsum(counts)[:-1])):
                buckets[k].extend(part.tolist())
        if all(buckets):
            return [rng.permutation(bucket) for bucket in buckets]
    raise ValueError("Could not form nonempty clients; increase alpha or use fewer clients.")


def fedavg(updates, sizes):
    """Sample-count weighted model aggregation; weights and bias both averaged."""
    sizes = np.asarray(sizes, dtype=float)
    if len(updates) != len(sizes) or (sizes <= 0).any():
        raise ValueError("Every update needs a positive client size.")
    w = np.average(np.stack([u[0] for u in updates]), axis=0, weights=sizes)
    b = np.average([u[1] for u in updates], weights=sizes)
    return w, float(b)


def metrics(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1-1e-12), labels=[0, 1])),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def subgroup_metrics(X, y, predictions, min_count=30):
    """Descriptive fairness audit, not proof of fairness; suppress tiny groups."""
    rows = []
    for attr in ["race", "gender", "age"]:
        labels = X[attr].fillna("Unknown").astype(str).to_numpy()
        for value in sorted(set(labels)):
            mask = labels == value
            for name, p in predictions.items():
                target, pred = y[mask], (p[mask] >= .5).astype(int)
                n = int(mask.sum())
                tn, fp, fn, tp = confusion_matrix(target, pred, labels=[0, 1]).ravel()
                eligible = n >= min_count
                rows.append(dict(attribute=attr, group=value, model=name, n=n,
                                 positive_count=int(tp+fn), negative_count=int(tn+fp),
                                 recall=float(tp/(tp+fn)) if eligible and tp+fn >= min_count else None,
                                 false_positive_rate=float(fp/(fp+tn)) if eligible and fp+tn >= min_count else None,
                                 accuracy=float((tp+tn)/n) if eligible else None))
    return pd.DataFrame(rows)
