import numpy as np


def turnbull(low, high, max_iter=5000, tol=1e-10):
    # low/high define (low, high] with +-inf for one-sided censoring
    finite = np.concatenate([low[np.isfinite(low)], high[np.isfinite(high)]])
    s = np.unique(finite)
    m = len(s)
    k = m + 1
    n = len(low)
    A = np.zeros((n, k), dtype=bool)
    for i in range(n):
        lo, hi = low[i], high[i]
        if not np.isfinite(lo):
            b = np.searchsorted(s, hi)
            A[i, :b + 1] = True
        elif not np.isfinite(hi):
            a = np.searchsorted(s, lo)
            A[i, a + 1:] = True
        else:
            a = np.searchsorted(s, lo)
            b = np.searchsorted(s, hi)
            A[i, a + 1:b + 1] = True
    p = np.full(k, 1.0 / k)
    for _ in range(max_iter):
        w = np.where(A, p, 0.0)
        w /= w.sum(axis=1, keepdims=True)
        p_new = w.mean(axis=0)
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
    return s, p


def turnbull_survival(s, p, thresholds):
    out = []
    for t in thresholds:
        count = int((s <= t).sum())
        out.append(1.0 - p[:count].sum())
    return np.asarray(out)


def turnbull_quantile(s, p, q):
    cum = np.cumsum(p[:len(s)])
    idx = np.where(cum >= q - 1e-12)[0]
    if len(idx) == 0:
        return np.nan
    return s[idx[0]]
