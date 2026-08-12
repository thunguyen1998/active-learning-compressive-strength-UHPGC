"""
Pool-based AL query strategies (Sec. 2.3, Eq. 5-7).

  I.   Random             - uniform random draw from the pool
  II.  Uncertainty        - max predictive std, Eq. 5
  III. Greedy X           - feature-space diversity, Eq. 6 (greedy batch)
  IV.  Greedy Y           - target-space diversity, Eq. 7 (greedy batch)

All strategies return the indices (into the *available* subset passed in)
of the k selected samples.
"""
import numpy as np


def query_random(rng, n_avail, k):
    return rng.choice(n_avail, size=min(k, n_avail), replace=False)


def query_uncertainty(model, X_avail, k):
    """Eq. 5: x* = argmax_{x in Pt} sigma(x). GPR gives a closed-form std."""
    _, std = model.predict(X_avail, return_std=True)
    k = min(k, len(X_avail))
    idx = np.argpartition(std, -k)[-k:]
    idx = idx[np.argsort(-std[idx])]  # sort selected batch by descending std
    return idx


def _pairwise_sq_dists(A, B):
    AA = np.sum(A * A, axis=1)[:, None]
    BB = np.sum(B * B, axis=1)[None, :]
    AB = A @ B.T
    return np.maximum(AA + BB - 2.0 * AB, 0.0)


def query_greedy_x(X_labeled, X_avail, k):
    """
    Eq. 6: greedy sequential batch construction. At each step, select the
    pool point maximizing its minimum squared distance to the current
    labeled set (including points already chosen within this batch).
    """
    k = min(k, len(X_avail))
    picked = []
    labeled = X_labeled.copy()

    if labeled.size == 0:
        # No labeled points yet: start from the point farthest from the pool centroid
        centroid = np.mean(X_avail, axis=0, keepdims=True)
        d2 = _pairwise_sq_dists(centroid, X_avail)[0]
        first = int(np.argmax(d2))
        picked.append(first)
        labeled = X_avail[first:first + 1]

    while len(picked) < k:
        d2 = _pairwise_sq_dists(X_avail, labeled)
        min_d2 = np.min(d2, axis=1)
        min_d2[picked] = -np.inf
        nxt = int(np.argmax(min_d2))
        picked.append(nxt)
        labeled = np.vstack([labeled, X_avail[nxt:nxt + 1]])

    return np.array(picked, dtype=int)


def query_greedy_y(y_labeled, y_pred_avail, k):
    """
    Eq. 7: greedy sequential batch construction. At each step, select the
    pool point whose predicted target deviates most from the mean of the
    current labeled outputs; the running mean is updated after each pick.
    """
    k = min(k, len(y_pred_avail))
    picked = []
    y_pred_avail = y_pred_avail.astype(float).copy()
    used = np.zeros_like(y_pred_avail, dtype=bool)

    n_labeled = y_labeled.size
    running_sum = float(np.sum(y_labeled)) if n_labeled > 0 else float(np.mean(y_pred_avail))
    n = max(n_labeled, 1)
    mu = running_sum / n

    for _ in range(k):
        dist = np.abs(y_pred_avail - mu)
        dist[used] = -np.inf
        j = int(np.argmax(dist))
        picked.append(j)
        used[j] = True
        running_sum += y_pred_avail[j]
        n += 1
        mu = running_sum / n

    return np.array(picked, dtype=int)
