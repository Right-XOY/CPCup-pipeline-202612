import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm


def _components(theta, X, low, high, kind):
    p = X.shape[1]
    beta = theta[:p]
    sigma = np.exp(theta[p])
    mu = X @ beta
    n = len(mu)
    ll = np.zeros(n)
    dmu = np.zeros(n)
    dls = np.zeros(n)
    lo_fin = np.isfinite(low)
    hi_fin = np.isfinite(high)
    mid = lo_fin & hi_fin
    left = ~lo_fin
    right = ~hi_fin

    if kind == "lognormal":
        if mid.any():
            zl = (np.log(low[mid]) - mu[mid]) / sigma
            zu = (np.log(high[mid]) - mu[mid]) / sigma
            pl, pu = norm.cdf(zl), norm.cdf(zu)
            diff = np.maximum(pu - pl, 1e-300)
            ll[mid] = np.log(diff)
            dmu[mid] = -(norm.pdf(zu) - norm.pdf(zl)) / (sigma * diff)
            dls[mid] = -(norm.pdf(zu) * zu - norm.pdf(zl) * zl) / diff
        if left.any():
            zu = (np.log(high[left]) - mu[left]) / sigma
            pu = norm.cdf(zu)
            ll[left] = log_ndtr(zu)
            dmu[left] = -norm.pdf(zu) / (sigma * pu)
            dls[left] = -norm.pdf(zu) * zu / pu
        if right.any():
            zl = (np.log(low[right]) - mu[right]) / sigma
            sl = norm.sf(zl)
            ll[right] = log_ndtr(-zl)
            dmu[right] = norm.pdf(zl) / (sigma * sl)
            dls[right] = norm.pdf(zl) * zl / sl
    else:
        def ex(z):
            return np.exp(np.clip(z, -100.0, 100.0))
        if mid.any():
            zl = (np.log(low[mid]) - mu[mid]) / sigma
            zu = (np.log(high[mid]) - mu[mid]) / sigma
            sl = np.exp(-ex(zl))
            su = np.exp(-ex(zu))
            diff = np.maximum(sl - su, 1e-300)
            ll[mid] = np.log(diff)
            dmu[mid] = (sl * ex(zl) - su * ex(zu)) / (sigma * diff)
            dls[mid] = (sl * zl * ex(zl) - su * zu * ex(zu)) / diff
        if left.any():
            zu = (np.log(high[left]) - mu[left]) / sigma
            su = np.exp(-ex(zu))
            ll[left] = np.log(np.maximum(1.0 - su, 1e-300))
            dmu[left] = -su * ex(zu) / (sigma * (1.0 - su))
            dls[left] = -su * zu * ex(zu) / (1.0 - su)
        if right.any():
            zl = (np.log(low[right]) - mu[right]) / sigma
            ez = ex(zl)
            ll[right] = -ez
            dmu[right] = ez / sigma
            dls[right] = zl * ez
    return ll, dmu, dls


def nll_grad(theta, X, low, high, kind):
    ll, dmu, dls = _components(theta, X, low, high, kind)
    grad = np.concatenate([X.T @ dmu, [dls.sum()]])
    return -ll.sum(), -grad


def _hessian(theta, X, low, high, kind, eps=1e-5):
    k = len(theta)
    H = np.zeros((k, k))
    for j in range(k):
        h = eps * max(1.0, abs(theta[j]))
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += h
        tm[j] -= h
        gp = nll_grad(tp, X, low, high, kind)[1]
        gm = nll_grad(tm, X, low, high, kind)[1]
        H[:, j] = (gp - gm) / (2 * h)
    return (H + H.T) / 2


class AFTFit:
    def __init__(self, kind, theta, cov, terms, n, loglik, converged, n_iter):
        self.kind = kind
        self.terms = list(terms)
        self.theta = theta
        self.beta = theta[:-1]
        self.log_sigma = float(theta[-1])
        self.sigma = float(np.exp(self.log_sigma))
        self.cov = cov
        self.se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        self.n = n
        self.loglik = float(loglik)
        self.k = len(theta)
        self.converged = converged
        self.n_iter = n_iter

    @property
    def aic(self):
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self):
        return self.k * np.log(self.n) - 2 * self.loglik


def fit_aft(X, low, high, kind="lognormal"):
    Xv = np.asarray(X, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    lo_fin, hi_fin = np.isfinite(low), np.isfinite(high)
    imp = np.where(lo_fin & hi_fin, np.sqrt(np.maximum(low, 1.0) * high),
                   np.where(hi_fin, np.maximum(high, 1.0) * 0.95, low * 1.05))
    y = np.log(np.maximum(imp, 1.0))
    beta0, *_ = np.linalg.lstsq(Xv, y, rcond=None)
    resid = y - Xv @ beta0
    logs0 = np.log(max(float(resid.std(ddof=Xv.shape[1])), 0.05))
    theta0 = np.concatenate([beta0, [logs0]])
    bounds = [(None, None)] * Xv.shape[1] + [(-5.0, 3.0)]
    res = minimize(nll_grad, theta0, args=(Xv, low, high, kind), jac=True,
                   method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    theta = res.x
    nll, _ = nll_grad(theta, Xv, low, high, kind)
    H = _hessian(theta, Xv, low, high, kind)
    cov = np.linalg.pinv(H)
    cov = (cov + cov.T) / 2
    return AFTFit(kind, theta, cov, X.columns, len(low), -nll, bool(res.success), int(res.nit))


def quantile_wtp(fit, X, q):
    mu = np.asarray(X, dtype=float) @ fit.beta
    if fit.kind == "lognormal":
        return np.exp(mu + fit.sigma * norm.ppf(q))
    return np.exp(mu) * (-np.log1p(-q)) ** fit.sigma


def survival_wtp(fit, X, t):
    mu = np.asarray(X, dtype=float) @ fit.beta
    z = (np.log(t) - mu) / fit.sigma
    if fit.kind == "lognormal":
        return norm.sf(z)
    return np.exp(-np.exp(z))


def sample_params(fit, n_draws, seed):
    rng = np.random.default_rng(seed)
    w, V = np.linalg.eigh(fit.cov)
    w = np.maximum(w, 0.0)
    L = V * np.sqrt(w)
    return fit.theta + rng.standard_normal((n_draws, len(fit.theta))) @ L.T


def quantile_wtp_draws(draws, X, q, kind):
    beta = draws[:, :-1]
    sig = np.exp(draws[:, -1])
    mu = np.asarray(X, dtype=float) @ beta.T
    if kind == "lognormal":
        return np.exp(mu + sig[None, :] * norm.ppf(q))
    return np.exp(mu) * ((-np.log1p(-q)) ** sig)[None, :]


def survival_wtp_draws(draws, X, t, kind):
    beta = draws[:, :-1]
    sig = np.exp(draws[:, -1])
    mu = np.asarray(X, dtype=float) @ beta.T
    z = (np.log(t) - mu) / sig[None, :]
    if kind == "lognormal":
        return norm.sf(z)
    return np.exp(-np.exp(z))
