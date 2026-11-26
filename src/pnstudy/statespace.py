"""Maximum-likelihood fit of the stable + slow + fast + error model.

Input everywhere is a LONG person-week DataFrame with one row per answered
person-week and (by default) the columns

    uid    person identifier (any hashable)
    week   integer week index on a shared calendar (gaps = missing weeks)
    value  the score

Model (plan pages 10-11), for the score after removing a shared level::

    y_it = u_i + a_it + s_it + e_it
    a_it = phi_a a_i,t-1 + eta_it,   s_it = phi_s s_i,t-1 + zeta_it

with u ~ N(0, var_u), stationary a and s with variances var_a and var_s, and
white error with variance var_e.  All people share the six parameters.  The
likelihood is computed with a Kalman filter on the three-dimensional state
(u, a, s); weeks without an answer take a prediction step only, so missing
weeks are skipped exactly (no imputation).  ``phi_a > phi_s`` is imposed to
identify which part is "slow".

Main entry points
-----------------
fit_statespace      ML fit, robust (person-clustered sandwich) covariance
SSFit               result object: shares, phis, half-life, r(k), intervals
implied_r           r(k) from a parameter dict
memory_weights      optimal linear weights on past answers for a future week
rw_noise_lambda     lambda* = 0.5*(sqrt(q^2+4q) - q) for a random walk in noise
fit_with_nested     full model plus the two nested rivals, with LR tests
fit_bootstrap       person-level bootstrap of the fit (slow; real-data use)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

__all__ = [
    "fit_statespace", "SSFit", "implied_r", "autocov", "half_life",
    "memory_weights", "weight_share_older_than", "rw_noise_lambda",
    "remove_week_effect", "to_wide", "kalman_loglik", "moment_start",
    "fit_bootstrap", "fit_with_nested", "PARAM_NAMES",
]

PARAM_NAMES = ("var_u", "var_a", "var_s", "var_e", "phi_a", "phi_s")
_PHI_MAX = 0.9995          # phi_a upper limit (half-life about 1,386 weeks)
_LOGVAR_MIN = -13.8        # log(1e-6): variance floor, relative to unit scale
_LOGIT_MAX = 12.0


# --------------------------------------------------------------------------
# closed-form pieces
# --------------------------------------------------------------------------
def autocov(params: Dict[str, float], k) -> np.ndarray:
    """Model autocovariance at gap ``k`` weeks; k = 0 includes the error."""
    k = np.abs(np.asarray(k, dtype=float))
    g = (params["var_u"] + params["var_a"] * params["phi_a"] ** k
         + params["var_s"] * params["phi_s"] ** k)
    return g + params["var_e"] * (k == 0)


def implied_r(params: Dict[str, float], k) -> np.ndarray:
    """Model-implied retest correlation at gap ``k`` weeks (k >= 1):
    (var_u + var_a*phi_a^k + var_s*phi_s^k) / total."""
    tot = params["var_u"] + params["var_a"] + params["var_s"] + params["var_e"]
    return autocov(params, k) / tot


def half_life(phi: float) -> float:
    """ln 0.5 / ln phi in weeks; nan unless 0 < phi < 1."""
    if not (0.0 < phi < 1.0):
        return float("nan")
    return float(np.log(0.5) / np.log(phi))


def rw_noise_lambda(q) -> np.ndarray:
    """Best weight on the newest answer when a baseline is a random walk seen
    through noise: lambda* = 0.5*(sqrt(q^2 + 4q) - q), q = var_drift/var_noise.

    This is the steady-state Kalman gain of the local-level model, i.e. the
    smoothing constant of the optimal exponentially weighted mean.
    """
    q = np.asarray(q, dtype=float)
    return 0.5 * (np.sqrt(q * q + 4.0 * q) - q)


def memory_weights(params: Dict[str, float], lags: Sequence[int],
                   target: str = "observed") -> dict:
    """Optimal linear ('memory') weights on past answers.

    Parameters
    ----------
    params : dict with var_u, var_a, var_s, var_e, phi_a, phi_s
    lags   : positive integers; an answer exists ``lag`` weeks before the
             target week for each entry (any spacing, any order)
    target : 'observed' predicts the answer itself (error included);
             'true' predicts the error-free level u + a + s.

    Returns
    -------
    dict with
      lags            the lags as an array
      weights         best-linear-predictor weight on each past answer
                      (deviation from the population mean)
      weight_on_mean  1 - sum(weights): weight left on the population mean
      r               correlation between the predictor and the target
      r2              its square (share of target variance predicted)
    """
    lags = np.asarray(lags, dtype=float)
    if lags.size == 0:
        return dict(lags=lags, weights=np.zeros(0), weight_on_mean=1.0, r=0.0, r2=0.0)
    if np.any(lags <= 0):
        raise ValueError("lags must be positive (answers before the target week)")
    S = autocov(params, lags[:, None] - lags[None, :])
    c = autocov(params, lags)                 # lags > 0, so no error term
    w = np.linalg.solve(S, c)
    tot = params["var_u"] + params["var_a"] + params["var_s"]
    if target == "observed":
        tot = tot + params["var_e"]
    r2 = float(c @ w / tot)
    return dict(lags=lags, weights=w, weight_on_mean=float(1.0 - w.sum()),
                r=float(np.sqrt(max(r2, 0.0))), r2=r2)


def weight_share_older_than(mw: dict, age: float) -> float:
    """Share of the summed memory weights carried by answers more than ``age``
    weeks old (weights from :func:`memory_weights`)."""
    w, lags = mw["weights"], mw["lags"]
    s = w.sum()
    return float(w[lags > age].sum() / s) if s != 0 else float("nan")


# --------------------------------------------------------------------------
# data handling
# --------------------------------------------------------------------------
def to_wide(df: pd.DataFrame, uid: str = "uid", week: str = "week",
            value: str = "value") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Long -> (people x weeks) array with NaN for missing.

    Returns (Y, uids, weeks) where weeks is the contiguous integer range from
    the first to the last week present.  Duplicate (uid, week) rows raise.
    """
    d = df[[uid, week, value]].dropna(subset=[value])
    if d.duplicated([uid, week]).any():
        raise ValueError("more than one row per (uid, week); pick one answer per week first")
    wk = d[week].to_numpy()
    if not np.all(np.equal(np.mod(wk, 1), 0)):
        raise ValueError("week must be an integer index")
    wk = wk.astype(np.int64)
    w0, w1 = int(wk.min()), int(wk.max())
    codes, uids = pd.factorize(d[uid], sort=True)
    Y = np.full((len(uids), w1 - w0 + 1), np.nan)
    Y[codes, wk - w0] = d[value].to_numpy(dtype=float)
    return Y, np.asarray(uids), np.arange(w0, w1 + 1)


def remove_week_effect(df: pd.DataFrame, uid: str = "uid", week: str = "week",
                       value: str = "value", by: Optional[str] = None,
                       how: str = "mean", min_n: int = 5) -> pd.DataFrame:
    """Remove the shared week level mu_t.

    how='mean' subtracts the mean of everyone answering that week (within
    ``by`` groups, e.g. cohort, if given); how='loo' subtracts the mean of the
    OTHER people that week (the plan's 'shared calendar' rule).  Weeks with
    fewer than ``min_n`` answers in the group are dropped.  Returns a copy with
    ``value`` replaced by the residual.
    """
    keys = [week] if by is None else [by, week]
    d = df.dropna(subset=[value]).copy()
    g = d.groupby(keys)[value]
    n = g.transform("size")
    s = g.transform("sum")
    if how == "mean":
        resid = d[value] - s / n
    elif how == "loo":
        resid = d[value] - (s - d[value]) / (n - 1).where(n > 1)
    else:
        raise ValueError("how must be 'mean' or 'loo'")
    d[value] = resid
    return d[n >= min_n].reset_index(drop=True)


# --------------------------------------------------------------------------
# likelihood
# --------------------------------------------------------------------------
def kalman_loglik(params: Dict[str, float], Y: np.ndarray,
                  per_person: bool = False):
    """Gaussian log-likelihood of the model for a (people x weeks) array with
    NaN for missing weeks.  Values must already be centred (mean zero).

    The filter is run for all people at once; a missing week contributes a
    prediction step and nothing else.
    """
    vu, va, vs, ve = (params[k] for k in ("var_u", "var_a", "var_s", "var_e"))
    pa, ps = params["phi_a"], params["phi_s"]
    N, T = Y.shape
    M = np.isfinite(Y)
    Y0 = np.where(M, Y, 0.0)
    Tv = np.array([1.0, pa, ps])
    TT = np.outer(Tv, Tv)
    Q = np.diag([0.0, va * (1 - pa * pa), vs * (1 - ps * ps)])
    P = np.broadcast_to(np.diag([vu, va, vs]), (N, 3, 3)).copy()
    x = np.zeros((N, 3))
    Fs = np.ones((T, N))
    Vs = np.zeros((T, N))
    for t in range(T):
        if t:
            x *= Tv
            P *= TT
            P += Q
        m = M[:, t]
        Pz = P.sum(axis=2)
        F = Pz.sum(axis=1) + ve
        v = (Y0[:, t] - x.sum(axis=1)) * m
        Kg = Pz * (m / F)[:, None]
        x += Kg * v[:, None]
        P -= Kg[:, :, None] * Pz[:, None, :]
        Fs[t] = np.where(m, F, 1.0)
        Vs[t] = v
    ll_i = -0.5 * (np.log(Fs) + Vs * Vs / Fs).sum(axis=0) \
           - 0.5 * np.log(2 * np.pi) * M.sum(axis=1)
    return ll_i if per_person else float(ll_i.sum())


class _BatchFilter:
    """The same likelihood as :func:`kalman_loglik`, organised for speed.

    Steps run over each person's j-th ANSWER (not over calendar weeks); the
    transition between two answers ``g`` weeks apart uses phi**g, which is the
    exact g-step prediction.  Several parameter vectors are evaluated in one
    pass (used for finite-difference gradients, Hessians and per-person
    scores).  Checked against ``kalman_loglik`` and against the multivariate
    normal density in tests/test_statespace.py.
    """

    def __init__(self, Y: np.ndarray):
        M = np.isfinite(Y)
        N = Y.shape[0]
        n_i = M.sum(axis=1)
        J = int(n_i.max())
        yo = np.zeros((J, N))
        gap = np.zeros((J, N), dtype=np.int64)
        mask = np.zeros((J, N), dtype=bool)
        for i in range(N):
            t = np.flatnonzero(M[i])
            n = len(t)
            yo[:n, i] = Y[i, t]
            mask[:n, i] = True
            gap[1:n, i] = np.diff(t)
        self.y, self.gap, self.mask = yo, gap, mask
        self.maskf = mask.astype(float)
        self.N, self.J = N, J
        self.gmax = int(gap.max()) if J > 1 else 0
        self.n_obs = int(mask.sum())
        self.n_i = n_i

    def loglik(self, PM: np.ndarray) -> np.ndarray:
        """PM: (K, 6) rows of (var_u, var_a, var_s, var_e, phi_a, phi_s).
        Returns per-person log-likelihoods, shape (K, N).

        The 3x3 state covariance is carried as its six distinct elements,
        each a (K, N) array, so every numpy call runs along the long axis.
        """
        PM = np.atleast_2d(np.asarray(PM, dtype=float))
        K, N, J = PM.shape[0], self.N, self.J
        vu, va, vs, ve, pa, ps = (PM[:, i] for i in range(6))
        g = np.arange(self.gmax + 1)
        # (J, K, N) transition factors for the gap before each answer
        PA = np.ascontiguousarray((pa[:, None] ** g[None, :])[:, self.gap].transpose(1, 0, 2))
        PS = np.ascontiguousarray((ps[:, None] ** g[None, :])[:, self.gap].transpose(1, 0, 2))
        PAA, PSS, PAS = PA * PA, PS * PS, PA * PS
        QA = va[None, :, None] * (1.0 - PAA)
        QS = vs[None, :, None] * (1.0 - PSS)
        shp = (K, N)
        p00 = np.broadcast_to(vu[:, None], shp).copy()
        p11 = np.broadcast_to(va[:, None], shp).copy()
        p22 = np.broadcast_to(vs[:, None], shp).copy()
        p01, p02, p12 = np.zeros(shp), np.zeros(shp), np.zeros(shp)
        x0, x1, x2 = np.zeros(shp), np.zeros(shp), np.zeros(shp)
        Fs = np.ones((J, K, N))
        Vs = np.zeros((J, K, N))
        vee = ve[:, None]
        y, mk = self.y, self.maskf
        for j in range(J):
            if j:
                x1 *= PA[j]; x2 *= PS[j]
                p01 *= PA[j]; p02 *= PS[j]; p12 *= PAS[j]
                p11 *= PAA[j]; p11 += QA[j]
                p22 *= PSS[j]; p22 += QS[j]
            m = mk[j]
            z0 = p00 + p01; z0 += p02
            z1 = p01 + p11; z1 += p12
            z2 = p02 + p12; z2 += p22
            F = z0 + z1; F += z2; F += vee
            v = y[j] - x0; v -= x1; v -= x2; v *= m
            mf = m / F
            k0, k1, k2 = z0 * mf, z1 * mf, z2 * mf
            x0 += k0 * v; x1 += k1 * v; x2 += k2 * v
            p00 -= k0 * z0; p01 -= k0 * z1; p02 -= k0 * z2
            p11 -= k1 * z1; p12 -= k1 * z2; p22 -= k2 * z2
            Fs[j] = F
            Vs[j] = v
        ll = -0.5 * ((np.log(Fs) + Vs * Vs / Fs) * mk[:, None, :]).sum(axis=0)
        return ll - 0.5 * np.log(2 * np.pi) * self.n_i[None, :]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class _Spec:
    """Mapping between the unconstrained vector theta and the parameters.

    theta = [log var_u, log var_a, log var_s, log var_e, logit phi_s,
             logit((phi_a - phi_s)/(PHI_MAX - phi_s))]
    A component switched off (trait/slow/fast=False) has its variance fixed
    at 0 and its theta entries are not free.
    """

    def __init__(self, trait=True, slow=True, fast=True):
        self.trait, self.slow, self.fast = trait, slow, fast
        free = np.array([trait, slow, fast, True, fast, slow])
        self.free = free
        self.k = int(free.sum())

    def full(self, th_free, base):
        th = base.copy()
        th[self.free] = th_free
        return th

    def params(self, th) -> Dict[str, float]:
        vu, va, vs, ve = np.exp(np.clip(th[:4], -60, 60))
        ps = _sigmoid(th[4]) if self.fast else 0.0
        if self.slow:
            pa = ps + (_PHI_MAX - ps) * _sigmoid(th[5])
        else:
            pa = 0.0
        return dict(var_u=vu if self.trait else 0.0, var_a=va if self.slow else 0.0,
                    var_s=vs if self.fast else 0.0, var_e=ve,
                    phi_a=float(pa), phi_s=float(ps))

    def matrix(self, TH: np.ndarray) -> np.ndarray:
        """(K, 6) theta rows -> (K, 6) rows of natural parameters in the
        order var_u, var_a, var_s, var_e, phi_a, phi_s."""
        TH = np.atleast_2d(TH)
        out = np.zeros((TH.shape[0], 6))
        V = np.exp(np.clip(TH[:, :4], -60, 60))
        out[:, 0] = V[:, 0] if self.trait else 0.0
        out[:, 1] = V[:, 1] if self.slow else 0.0
        out[:, 2] = V[:, 2] if self.fast else 0.0
        out[:, 3] = V[:, 3]
        ps = _sigmoid(TH[:, 4]) if self.fast else np.zeros(TH.shape[0])
        out[:, 5] = ps
        out[:, 4] = ps + (_PHI_MAX - ps) * _sigmoid(TH[:, 5]) if self.slow else 0.0
        return out

    def theta(self, p: Dict[str, float]) -> np.ndarray:
        tiny = np.exp(_LOGVAR_MIN)
        th = np.zeros(6)
        for i, k in enumerate(("var_u", "var_a", "var_s", "var_e")):
            th[i] = np.log(max(p[k], tiny))
        ps = min(max(p["phi_s"], 1e-4), _PHI_MAX - 1e-3)
        th[4] = _logit(ps)
        frac = (p["phi_a"] - ps) / (_PHI_MAX - ps)
        th[5] = _logit(min(max(frac, 1e-4), 1 - 1e-4))
        return th

    def bounds(self, scale):
        lo = np.array([_LOGVAR_MIN + np.log(scale)] * 4 + [-_LOGIT_MAX, -_LOGIT_MAX])
        hi = np.array([np.log(scale) + 3.0] * 4 + [_LOGIT_MAX, _LOGIT_MAX])
        return lo[self.free], hi[self.free]


def moment_start(Y: np.ndarray, max_gap: int = 104) -> Dict[str, float]:
    """Starting values by least squares on the pooled autocovariance by gap.

    Used only to start the optimiser; not an estimator in its own right.
    """
    M = np.isfinite(Y)
    Y0 = np.where(M, Y, 0.0)
    T = Y.shape[1]
    max_gap = int(min(max_gap, T - 2))
    c0 = float((Y0 * Y0).sum() / M.sum())
    ks, cs, ns = [], [], []
    for k in range(1, max_gap + 1):
        n = (M[:, :-k] & M[:, k:]).sum()
        if n < 30:
            continue
        ks.append(k)
        cs.append((Y0[:, :-k] * Y0[:, k:]).sum() / n)
        ns.append(n)
    ks, cs, ns = np.array(ks, float), np.array(cs), np.array(ns, float)
    wt = np.sqrt(ns / ns.max())

    def resid(p):
        vu, va, vs, pa, ps = p
        return wt * (vu + va * pa ** ks + vs * ps ** ks - cs)

    best = None
    for pa0, ps0 in ((0.98, 0.6), (0.995, 0.7), (0.95, 0.4)):
        p0 = [0.3 * c0, 0.2 * c0, 0.2 * c0, pa0, ps0]
        try:
            sol = optimize.least_squares(
                resid, p0, bounds=([0, 0, 0, 0.90, 0.05], [2 * c0, 2 * c0, 2 * c0, _PHI_MAX, 0.90]))
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        vu, va, vs, pa, ps = 0.3 * c0, 0.2 * c0, 0.2 * c0, 0.98, 0.6
    else:
        vu, va, vs, pa, ps = best.x
    lo = 0.02 * c0
    ve = max(c0 - vu - va - vs, 0.05 * c0)
    return dict(var_u=max(vu, lo), var_a=max(va, lo), var_s=max(vs, lo), var_e=ve,
                phi_a=float(pa), phi_s=float(ps))


# --------------------------------------------------------------------------
# result object
# --------------------------------------------------------------------------
@dataclass
class SSFit:
    """Result of :func:`fit_statespace`.

    Attributes
    ----------
    params     dict var_u, var_a, var_s, var_e, phi_a, phi_s (score units)
    shares     dict of variance shares (fixed, slow, fast, error) summing to 1
    half_life  half-life of the slow part in weeks (nan without a slow part)
    loglik, n_obs, n_people, k (free parameters), aic, bic (uses n_people)
    theta, cov_theta, free   unconstrained estimate, its robust covariance
               over the free entries, and the free mask
    at_bound   names of parameters that ended on a boundary (variance ~ 0 or
               phi at its limit); their sampling variability is NOT in the
               intervals
    converged, n_starts, model (which components were switched on)
    """
    params: Dict[str, float]
    loglik: float
    n_obs: int
    n_people: int
    k: int
    theta: np.ndarray
    free: np.ndarray
    cov_theta: Optional[np.ndarray]
    at_bound: Tuple[str, ...]
    converged: bool
    n_starts: int
    model: Dict[str, bool]
    week_effect: Optional[str] = None
    _draws: Optional[np.ndarray] = field(default=None, repr=False)

    # -- point estimates ---------------------------------------------------
    @property
    def total(self) -> float:
        p = self.params
        return p["var_u"] + p["var_a"] + p["var_s"] + p["var_e"]

    @property
    def shares(self) -> Dict[str, float]:
        p, t = self.params, self.total
        return dict(fixed=p["var_u"] / t, slow=p["var_a"] / t,
                    fast=p["var_s"] / t, error=p["var_e"] / t)

    @property
    def half_life(self) -> float:
        return half_life(self.params["phi_a"]) if self.params["var_a"] > 0 else float("nan")

    @property
    def aic(self) -> float:
        return -2 * self.loglik + 2 * self.k

    @property
    def bic(self) -> float:
        return -2 * self.loglik + self.k * np.log(self.n_people)

    def r(self, k) -> np.ndarray:
        """Model-implied retest correlation at gap(s) k."""
        return implied_r(self.params, k)

    def memory_weights(self, lags, target="observed") -> dict:
        return memory_weights(self.params, lags, target)

    # -- uncertainty -------------------------------------------------------
    def param_draws(self, n: int = 2000, seed: int = 0) -> list:
        """Parameter dicts drawn from the asymptotic normal of the estimate in
        the unconstrained scale (robust covariance).  Parameters on a boundary
        are held fixed."""
        spec = _Spec(**self.model)
        if self.cov_theta is None:
            return [self.params] * n
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(self.free)
        act = [j for j, i in enumerate(idx) if not self._bound_mask[i]]
        th = np.tile(self.theta, (n, 1))
        if act:
            cov = self.cov_theta[np.ix_(act, act)]
            cov = 0.5 * (cov + cov.T)
            w, V = np.linalg.eigh(cov)
            L = V * np.sqrt(np.clip(w, 0, None))
            z = rng.standard_normal((n, len(act))) @ L.T
            th[:, idx[act]] += z
        return [spec.params(t) for t in th]

    @property
    def _bound_mask(self) -> np.ndarray:
        names = ("var_u", "var_a", "var_s", "var_e", "phi_s", "phi_a")
        return np.array([nm in self.at_bound for nm in names])

    def summary(self, gaps: Sequence[int] = (1, 13, 52, 156), level: float = 0.95,
                n_draws: int = 2000, seed: int = 0) -> pd.DataFrame:
        """Estimates with percentile intervals from :meth:`param_draws`.

        Rows: share_fixed, share_slow, share_fast, share_error, phi_a, phi_s,
        half_life, r_<k> for each gap.  Columns: estimate, lo, hi.
        """
        def derive(p):
            t = p["var_u"] + p["var_a"] + p["var_s"] + p["var_e"]
            out = [p["var_u"] / t, p["var_a"] / t, p["var_s"] / t, p["var_e"] / t,
                   p["phi_a"], p["phi_s"],
                   half_life(p["phi_a"]) if p["var_a"] > 0 else np.nan]
            out += list(np.atleast_1d(implied_r(p, np.asarray(gaps))))
            return out
        names = (["share_fixed", "share_slow", "share_fast", "share_error",
                  "phi_a", "phi_s", "half_life"] + [f"r_{k}" for k in gaps])
        est = np.array(derive(self.params), float)
        D = np.array([derive(p) for p in self.param_draws(n_draws, seed)], float)
        a = (1 - level) / 2
        with np.errstate(all="ignore"):
            lo = np.nanquantile(D, a, axis=0)
            hi = np.nanquantile(D, 1 - a, axis=0)
        return pd.DataFrame({"estimate": est, "lo": lo, "hi": hi}, index=names)


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def _fit_array(Y: np.ndarray, trait=True, slow=True, fast=True,
               starts: Optional[Sequence[Dict[str, float]]] = None,
               n_extra_starts: int = 1, robust: bool = True,
               maxiter: int = 300) -> SSFit:
    """Fit on a centred (people x weeks) array.  See :func:`fit_statespace`.

    Optimiser: L-BFGS-B on the unconstrained vector with central-difference
    gradients (all perturbed vectors evaluated in one filter pass).
    """
    spec = _Spec(trait, slow, fast)
    Y = Y[np.isfinite(Y).any(axis=1)]
    filt = _BatchFilter(Y)
    n_obs, n_people = filt.n_obs, filt.N
    scale = float(np.nanvar(Y))
    lo, hi = spec.bounds(scale)
    kf = spec.k
    eye = np.eye(kf)

    def ll_matrix(XF, base):
        """(K, kf) free vectors -> (K, N) per-person log-likelihoods."""
        TH = np.tile(base, (XF.shape[0], 1))
        TH[:, spec.free] = XF
        return filt.loglik(spec.matrix(TH))

    def fun_grad(xf, base, h=1e-4):
        X = np.vstack([xf[None, :], xf[None, :] + h * eye, xf[None, :] - h * eye])
        ll = ll_matrix(X, base).sum(axis=1)
        g = (ll[1:kf + 1] - ll[kf + 1:]) / (2 * h)
        return -ll[0], -g

    if starts is None:
        starts = [moment_start(Y)]
        if n_extra_starts >= 1:
            starts.append(dict(var_u=0.35 * scale, var_a=0.15 * scale, var_s=0.25 * scale,
                               var_e=0.25 * scale, phi_a=0.985, phi_s=0.6))
        if n_extra_starts >= 2:
            starts.append(dict(var_u=0.05 * scale, var_a=0.5 * scale, var_s=0.2 * scale,
                               var_e=0.25 * scale, phi_a=0.994, phi_s=0.6))
    best = None
    for st in starts:
        base = spec.theta(st)
        x0 = np.clip(base[spec.free], lo + 1e-6, hi - 1e-6)
        try:
            res = optimize.minimize(fun_grad, x0, args=(base,), jac=True, method="L-BFGS-B",
                                    bounds=list(zip(lo, hi)),
                                    options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-5))
        except Exception:      # pragma: no cover - numerical failure in a start
            continue
        if best is None or res.fun < best[0].fun:
            best = (res, base)
    if best is None:
        raise RuntimeError("all optimiser starts failed")
    res, base = best
    theta = spec.full(res.x, base)
    params = spec.params(theta)

    # boundary flags (theta order: var_u var_a var_s var_e phi_s phi_a)
    names = np.array(["var_u", "var_a", "var_s", "var_e", "phi_s", "phi_a"])
    free_idx = np.flatnonzero(spec.free)
    tot = sum(params[k] for k in ("var_u", "var_a", "var_s", "var_e"))
    at_bound = []
    for j, i in enumerate(free_idx):
        nm = names[i]
        if i < 4:
            if params[nm] / tot < 1e-4:
                at_bound.append(nm)
        elif abs(res.x[j]) > _LOGIT_MAX - 2.0 or (nm == "phi_a" and params["phi_a"] > _PHI_MAX - 1e-4):
            at_bound.append(nm)
    # a phi whose variance is on the boundary is not identified
    if "var_a" in at_bound and spec.slow and "phi_a" not in at_bound:
        at_bound.append("phi_a")
    if "var_s" in at_bound and spec.fast and "phi_s" not in at_bound:
        at_bound.append("phi_s")

    cov = None
    if robust:
        act = np.array([names[i] not in at_bound for i in free_idx])
        cov = np.zeros((kf, kf))
        na = int(act.sum())
        if na:
            try:
                h = 2e-3
                E = np.zeros((na, kf))
                E[np.arange(na), np.flatnonzero(act)] = h
                pts = [np.zeros(kf)]
                pts += [E[i] for i in range(na)] + [-E[i] for i in range(na)]
                pairs = [(i, j) for i in range(na) for j in range(i + 1, na)]
                for i, j in pairs:
                    pts += [E[i] + E[j], E[i] - E[j], -E[i] + E[j], -E[i] - E[j]]
                X = res.x[None, :] + np.array(pts)
                LL = np.vstack([ll_matrix(X[c:c + 16], base) for c in range(0, len(X), 16)])
                tot_ll = LL.sum(axis=1)
                S = (LL[1:na + 1] - LL[na + 1:2 * na + 1]).T / (2 * h)      # (N, na) scores
                H = np.zeros((na, na))
                for i in range(na):
                    H[i, i] = -(tot_ll[1 + i] - 2 * tot_ll[0] + tot_ll[1 + na + i]) / h ** 2
                for q, (i, j) in enumerate(pairs):
                    c = 2 * na + 1 + 4 * q
                    H[i, j] = H[j, i] = -(tot_ll[c] - tot_ll[c + 1] - tot_ll[c + 2] + tot_ll[c + 3]) / (4 * h * h)
                Hi = np.linalg.pinv(H)
                B = S.T @ S * (n_people / max(n_people - 1, 1))
                cov[np.ix_(act, act)] = Hi @ B @ Hi
            except Exception:  # pragma: no cover
                cov = None
    return SSFit(params=params, loglik=-float(res.fun), n_obs=n_obs, n_people=n_people,
                 k=spec.k, theta=theta, free=spec.free.copy(), cov_theta=cov,
                 at_bound=tuple(at_bound), converged=bool(res.success),
                 n_starts=len(starts), model=dict(trait=trait, slow=slow, fast=fast))


def fit_statespace(df: pd.DataFrame, uid: str = "uid", week: str = "week",
                   value: str = "value", week_effect: Optional[str] = "mean",
                   by: Optional[str] = None, min_week_n: int = 5,
                   trait: bool = True, slow: bool = True, fast: bool = True,
                   starts: Optional[Sequence[Dict[str, float]]] = None,
                   n_extra_starts: int = 1, robust: bool = True) -> SSFit:
    """Maximum-likelihood fit of the stable + slow + fast + error model.

    Parameters
    ----------
    df : long person-week DataFrame (uid, week, value); one row per answered
         person-week; weeks without a row are treated as missing and skipped.
    week_effect : 'mean' (default) removes mu_t by subtracting each week's
         mean over people, 'loo' subtracts the mean of the other people, None
         only centres on the grand mean.  ``by`` (e.g. 'cohort') makes the week
         mean cohort-specific.
    trait, slow, fast : switch components off to fit nested models (e.g.
         slow=False is the 'fixed baseline' model, trait=False the 'no fixed
         baseline' model) for likelihood-ratio / BIC comparisons.
    starts : optional list of parameter dicts to start from; by default a
         moment-based start plus ``n_extra_starts`` generic starts.
    robust : compute the person-clustered sandwich covariance.

    Returns
    -------
    SSFit (see its docstring): variance shares, phi's, half-life, r(k),
    memory weights, and percentile intervals via ``.summary()``.

    Notes
    -----
    People are assumed independent after removing the shared week level and
    to share all six parameters.  Removing a week mean estimated from n people
    shrinks the variance by about 1/n; this is not corrected.
    """
    d = df[[c for c in dict.fromkeys([uid, week, value, by]) if c is not None]]
    d = d.dropna(subset=[value])
    if week_effect is None:
        d = d.copy()
        d[value] = d[value] - d[value].mean()
    else:
        d = remove_week_effect(d, uid, week, value, by=by, how=week_effect, min_n=min_week_n)
    Y, _, _ = to_wide(d, uid, week, value)
    fit = _fit_array(Y, trait, slow, fast, starts, n_extra_starts, robust)
    fit.week_effect = week_effect
    return fit


def _centre(df, uid, week, value, week_effect, by, min_week_n=5):
    d = df[[c for c in dict.fromkeys([uid, week, value, by]) if c is not None]]
    d = d.dropna(subset=[value])
    if week_effect is None:
        d = d.copy()
        d[value] = d[value] - d[value].mean()
    else:
        d = remove_week_effect(d, uid, week, value, by=by, how=week_effect, min_n=min_week_n)
    return to_wide(d, uid, week, value)[0]


def fit_with_nested(df: pd.DataFrame, uid: str = "uid", week: str = "week",
                    value: str = "value", week_effect: Optional[str] = "mean",
                    by: Optional[str] = None, robust: bool = True) -> dict:
    """Fit the full model and its two nested rivals and compare them.

    * ``no_slow``  : stable + fast + error (the 'fixed baseline' model)
    * ``no_trait`` : slow + fast + error (the 'no fixed baseline' model)
    * ``full``     : stable + slow + fast + error

    The full model is restarted from each nested solution if it failed to
    reach at least their likelihood (a sign of a local optimum).

    Returns a dict with the three SSFit objects and
      lr_slow, p_slow    2*(ll_full - ll_no_slow); p from chi-square(2), a
                         conservative reference (the slow phi is not
                         identified under the null)
      lr_trait, p_trait  2*(ll_full - ll_no_trait); p from the 50:50 mixture
                         of chi-square(0) and chi-square(1) (variance on the
                         boundary)
      bic               dict of BIC per model (smaller is better)
    """
    from scipy import stats as _st
    Y = _centre(df, uid, week, value, week_effect, by)
    scale = float(np.nanvar(Y))
    no_slow = _fit_array(Y, slow=False, robust=False, n_extra_starts=0)
    no_trait = _fit_array(Y, trait=False, robust=False, n_extra_starts=0)
    full = _fit_array(Y, robust=robust)
    best_nested = max(no_slow.loglik, no_trait.loglik)
    if full.loglik < best_nested - 1e-6:
        tiny = 0.01 * scale
        st1 = dict(no_slow.params); st1.update(var_a=tiny, phi_a=0.98)
        st2 = dict(no_trait.params); st2.update(var_u=tiny)
        alt = _fit_array(Y, starts=[st1, st2], robust=robust)
        if alt.loglik > full.loglik:
            full = alt
    for f in (full, no_slow, no_trait):
        f.week_effect = week_effect
    lr_slow = max(2 * (full.loglik - no_slow.loglik), 0.0)
    lr_trait = max(2 * (full.loglik - no_trait.loglik), 0.0)
    return dict(full=full, no_slow=no_slow, no_trait=no_trait,
                lr_slow=lr_slow, p_slow=float(_st.chi2.sf(lr_slow, 2)),
                lr_trait=lr_trait, p_trait=float(0.5 * _st.chi2.sf(lr_trait, 1)) if lr_trait > 0 else 1.0,
                bic=dict(full=full.bic, no_slow=no_slow.bic, no_trait=no_trait.bic))


def fit_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                  gaps: Sequence[int] = (1, 13, 52, 156), level: float = 0.95,
                  uid: str = "uid", week: str = "week", value: str = "value",
                  week_effect: Optional[str] = "mean", by: Optional[str] = None,
                  **fit_kw) -> pd.DataFrame:
    """Person-level bootstrap of the fit (people resampled, never weeks).

    The week effect is removed once on the full sample; each draw resamples
    whole people with replacement and refits, starting from the full-sample
    estimate.  Slow (one optimisation per draw): about 2,000 x a few seconds.
    Returns a DataFrame like ``SSFit.summary`` (estimate, lo, hi) with the
    percentile interval of each quantity over the draws.
    """
    d = df.dropna(subset=[value])
    if week_effect is None:
        d = d.copy(); d[value] = d[value] - d[value].mean()
    else:
        d = remove_week_effect(d, uid, week, value, by=by, how=week_effect)
    Y, _, _ = to_wide(d, uid, week, value)
    fit_kw = {k: v for k, v in fit_kw.items() if k in ("trait", "slow", "fast")}
    full = _fit_array(Y, robust=False, **fit_kw)
    est = full.summary(gaps, n_draws=1)["estimate"]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, Y.shape[0], Y.shape[0])
        f = _fit_array(Y[idx], starts=[full.params], robust=False, **fit_kw)
        rows.append(f.summary(gaps, n_draws=1)["estimate"].to_numpy())
    D = np.array(rows)
    a = (1 - level) / 2
    with np.errstate(all="ignore"):
        lo, hi = np.nanquantile(D, a, axis=0), np.nanquantile(D, 1 - a, axis=0)
    return pd.DataFrame({"estimate": est.to_numpy(), "lo": lo, "hi": hi}, index=est.index)
