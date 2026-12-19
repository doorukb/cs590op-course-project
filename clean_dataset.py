import csv
import numpy as np

LOG_FEATURES = [
    "MDVP:Fhi(Hz)", 
    "MDVP:Jitter(%)", 
    "MDVP:Jitter(Abs)", 
    "MDVP:RAP",
    "MDVP:PPQ", 
    "Jitter:DDP", 
    "MDVP:APQ", 
    "NHR",
]

def load_recordings(path="parkinsons.data"):
    with open(path, newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    header, body = [h.strip() for h in rows[0]], rows[1:]
    name_col = header.index("name")
    status_col = header.index("status")      # in the middle of the file, not at the end
    feature_cols = [j for j in range(len(header)) if j not in (name_col, status_col)]
    X = np.array([[float(row[j]) for j in feature_cols] for row in body])
    y = np.array([int(row[status_col]) for row in body])
    pid = np.array([row[name_col].strip().rsplit("_", 1)[0] for row in body])
    return X, y, pid, [header[j] for j in feature_cols]

def log_transform(X, feature_names, which=LOG_FEATURES):
    cols = [feature_names.index(name) for name in which]
    if np.any(X[:, cols] <= 0):
        raise ValueError("log_transform needs strictly positive features")
    X_new = X.copy()
    X_new[:, cols] = np.log(X[:, cols])
    return X_new

def aggregate_by_person(X, y, pid):
    person_ids, first_row = np.unique(pid, return_index=True)
    X_per = np.array([X[pid == p].mean(axis=0) for p in person_ids])
    y_per = y[first_row]
    if not np.array_equal(y, y_per[np.searchsorted(person_ids, pid)]):
        raise ValueError("labels are not constant within a person")
    return X_per, y_per, person_ids

def standardize(X_train, X_test):
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std

def add_intercept(X):
    return np.column_stack([np.ones(len(X)), X])

def loo_folds(n):
    for i in range(n):
        yield np.delete(np.arange(n), i), np.array([i])

def group_folds(pid):
    for p in np.unique(pid):
        yield np.where(pid != p)[0], np.where(pid == p)[0]

def random_row_folds(n_rows, k=10, seed=0):
    order = np.random.default_rng(seed).permutation(n_rows)
    for test in np.array_split(order, k):
        yield np.setdiff1d(order, test), np.sort(test)

def between_person_share(X, pid):
    Z, _ = standardize(X, X)
    person_ids, person = np.unique(pid, return_inverse=True)
    means = np.array([Z[pid == p].mean(axis=0) for p in person_ids])
    within = Z - means[person]
    return 1 - (within**2).sum(axis=0) / (len(Z) - len(person_ids))