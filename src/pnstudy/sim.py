"""Four-world simulator for the 'Does a personal baseline expire?' audit.

Rebuild of the plan's ``stage0_shelf_life.py`` (the original script was not
available).  It uses NO real data.

Measurement model (plan, page 10-11)::

    y_it = mu_t + u_i + a_it + s_it + e_it
    a_it = phi_a * a_i,t-1 + eta_it      (slow part)
    s_it = phi_s * s_i,t-1 + zeta_it     (fast part)

    r(k) = (var_u + var_a*phi_a**k + var_s*phi_s**k) / total,   k >= 1
    half-life = ln 0.5 / ln phi_a

All variances here are shares of a total of 1 (the latent score is
standardised), so ``var_u + var_a + var_s + var_e == 1``.

Assumptions chosen where the plan does not fix a detail (see
docs/methods/methods_code.md):

* The PDF gives the fixed and slow shares as rounded percentages and the
  error share as 20%.  The fast share is the remainder and the fast phi is
  SOLVED so that the one-week retest is exactly 0.72.  The 15-week retest is
  then whatever the rounded shares imply (0.525-0.531, i.e. 0.53 to two
  decimals) and is not tuned further.
* The integer PHQ-4-like score is ``clip(round(m + sd*z), 0, 12)`` with
  ``m`` and ``sd`` set so that 34% of scores are 0 and 71.5% are 0-3 (the two
  marginal shares the plan reports on page 5).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter

__all__ = [
    "World", "four_worlds", "simulate_panel", "PHQ4Transform",
    "simulate_design", "wide_to_long", "transformed_corr", "WORLD_ORDER",
]

WORLD_ORDER = ("Fixed baseline", "Half-year season", "One-year drift",
               "No fixed baseline")


@dataclass(frozen=True)
class World:
    """One parameter set of the measurement model (variances as shares of 1)."""
    name: str
    var_u: float
    var_a: float
    var_s: float
    var_e: float
    phi_a: float
    phi_s: float

    @property
    def total(self) -> float:
        return self.var_u + self.var_a + self.var_s + self.var_e

    @property
    def half_life(self) -> float:
        """Half-life of the slow part in weeks (nan when there is no slow part)."""
        if self.var_a <= 0 or not (0 < self.phi_a < 1):
            return float("nan")
        return float(np.log(0.5) / np.log(self.phi_a))

    def autocov(self, k) -> np.ndarray:
        """Autocovariance at gap k weeks (k = 0 includes the error variance)."""
        k = np.abs(np.asarray(k, dtype=float))
        g = (self.var_u + self.var_a * self.phi_a ** k
             + self.var_s * self.phi_s ** k)
        return g + self.var_e * (k == 0)

    def r(self, k) -> np.ndarray:
        """Retest correlation at gap k weeks."""
        return self.autocov(k) / self.total

    def as_dict(self) -> dict:
        d = asdict(self)
        d["half_life"] = self.half_life
        return d


def _half_life_to_phi(h: float) -> float:
    return float(0.5 ** (1.0 / h))


def four_worlds(r1: float = 0.72, var_e: float = 0.20) -> Dict[str, World]:
    """The plan's four worlds (page 13), keyed by name.

    Fixed and slow shares and the half-lives are the PDF's printed values; the
    fast share is ``1 - var_e - fixed - slow`` and the fast phi is solved from
    ``r(1) = r1``.
    """
    spec = [
        ("Fixed baseline", 0.53, 0.00, None),
        ("Half-year season", 0.42, 0.16, 26.0),
        ("One-year drift", 0.32, 0.25, 52.0),
        ("No fixed baseline", 0.00, 0.58, 115.0),
    ]
    out = {}
    for name, vu, va, hl in spec:
        phi_a = _half_life_to_phi(hl) if hl else 0.0
        vs = 1.0 - var_e - vu - va
        phi_s = (r1 - vu - va * phi_a) / vs
        if not (0 < phi_s < 1):
            raise ValueError(f"no admissible fast phi for world {name!r}")
        out[name] = World(name, vu, va, vs, var_e, phi_a, float(phi_s))
    return out


def simulate_panel(world: World, n_people: int, n_weeks: int,
                   rng: np.random.Generator,
                   mu_t: Optional[np.ndarray] = None,
                   dtype=np.float64) -> np.ndarray:
    """Simulate a complete (n_people, n_weeks) panel of latent scores.

    Both AR(1) parts start in their stationary distribution, so every week has
    total variance ``world.total``.  ``mu_t`` (length n_weeks) is an optional
    shared week effect added to everyone.
    """
    def ar1(var, phi):
        if var <= 0:
            return np.zeros((n_people, n_weeks), dtype=dtype)
        inn = rng.standard_normal((n_people, n_weeks)).astype(dtype)
        inn *= np.sqrt(var * (1.0 - phi * phi))
        inn[:, 0] = rng.standard_normal(n_people) * np.sqrt(var)
        return lfilter([1.0], [1.0, -phi], inn, axis=1).astype(dtype)

    y = ar1(world.var_a, world.phi_a)
    y += ar1(world.var_s, world.phi_s)
    y += (rng.standard_normal(n_people) * np.sqrt(world.var_u))[:, None]
    y += rng.standard_normal((n_people, n_weeks)).astype(dtype) * np.sqrt(world.var_e)
    if mu_t is not None:
        y += np.asarray(mu_t, dtype=dtype)[None, :]
    return y


@dataclass(frozen=True)
class PHQ4Transform:
    """Map a standardised latent score z to an integer 0-12 score with a floor.

    ``score = clip(round(m + sd*z), lo, hi)``.  The default ``m`` and ``sd``
    give 34% zeros and 71.5% of scores in 0-3 for a standard normal z.
    """
    m: float
    sd: float
    lo: int = 0
    hi: int = 12

    @classmethod
    def from_shares(cls, p_zero: float = 0.34, p_le3: float = 0.715,
                    lo: int = 0, hi: int = 12) -> "PHQ4Transform":
        z0, z3 = stats.norm.ppf(p_zero), stats.norm.ppf(p_le3)
        sd = 3.0 / (z3 - z0)
        m = 0.5 - sd * z0
        return cls(float(m), float(sd), lo, hi)

    def __call__(self, z):
        return np.clip(np.rint(self.m + self.sd * np.asarray(z)), self.lo, self.hi)

    def cuts(self) -> np.ndarray:
        """z cut-points between adjacent integer scores (length hi-lo)."""
        return (np.arange(self.lo, self.hi) + 0.5 - self.m) / self.sd

    def pmf(self) -> np.ndarray:
        """Marginal probability of each integer score for standard normal z."""
        c = np.concatenate([[-np.inf], self.cuts(), [np.inf]])
        return np.diff(stats.norm.cdf(c))


def transformed_corr(rho, transform: PHQ4Transform, n_grid: int = 20001) -> np.ndarray:
    """Pearson correlation of transform(z1), transform(z2) for bivariate normal
    (z1, z2) with correlation ``rho`` (scalar or array).

    This is the population retest of the floored integer score when the latent
    retest is ``rho``.  Exact up to a one-dimensional numerical integral.
    """
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    vals = np.arange(transform.lo, transform.hi + 1, dtype=float)
    pmf = transform.pmf()
    mean = float(pmf @ vals)
    var = float(pmf @ vals ** 2) - mean ** 2
    z = np.linspace(-8.5, 8.5, n_grid)
    w = stats.norm.pdf(z) * (z[1] - z[0])
    h1 = transform(z)
    cuts = transform.cuts()
    out = np.empty_like(rho)
    for i, r in enumerate(rho):
        if r >= 1.0:
            out[i] = 1.0
            continue
        s = np.sqrt(1.0 - r * r)
        # P(score2 > v | z1) summed over cut-points gives E[score2 | z1] - lo
        e2 = transform.lo + stats.norm.sf((cuts[None, :] - r * z[:, None]) / s).sum(1)
        # covariance on the grid (the same grid for both means, so that the
        # discretisation error cancels and rho = 0 gives exactly 0)
        out[i] = (np.sum(w * h1 * e2) - np.sum(w * h1) * np.sum(w * e2) / w.sum()) / var
    return out


def wide_to_long(y: np.ndarray, weeks: Optional[np.ndarray] = None,
                 uid_prefix: str = "s", extra: Optional[dict] = None) -> pd.DataFrame:
    """Turn an (n_people, n_weeks) array with NaN for missing into the long
    person-week DataFrame the library expects (columns uid, week, value)."""
    n, t = y.shape
    weeks = np.arange(t) if weeks is None else np.asarray(weeks)
    ii, tt = np.nonzero(np.isfinite(y))
    df = pd.DataFrame({"uid": ii, "week": weeks[tt], "value": y[ii, tt]})
    if extra:
        for k, v in extra.items():
            df[k] = np.asarray(v)[ii]
    df["uid"] = [f"{uid_prefix}{i:04d}" for i in df["uid"].to_numpy()]
    return df


def simulate_design(world: World, rng: np.random.Generator,
                    n_people: int = 200, n_weeks: int = 200,
                    cohort_offset: int = 52, p_missing: float = 0.25,
                    p_complete: float = 0.60, min_stay: int = 20,
                    floor: bool = False,
                    transform: Optional[PHQ4Transform] = None,
                    mu_sd: float = 0.0, return_wide: bool = False):
    """Simulate a study shaped like the College Experience Study.

    * ``n_people`` in two cohorts of equal size; the second starts
      ``cohort_offset`` weeks later, so calendar weeks run 0 ..
      n_weeks + cohort_offset - 1 and each person is followed for up to
      ``n_weeks`` weeks.
    * Each scheduled week is missing completely at random with probability
      ``p_missing``.
    * Dropout: a share ``1 - p_complete`` of people leave at a week drawn
      uniformly from ``min_stay .. n_weeks-1`` (all later weeks missing); the
      rest reach the end.
    * ``floor=True`` applies ``transform`` (default PHQ4Transform.from_shares())
      to give integers 0-12 with about 34% zeros.
    * ``mu_sd`` > 0 adds a shared calendar-week effect (a slow random wave with
      that standard deviation) before any flooring.

    Returns the long DataFrame (uid, week, value, cohort), or with
    ``return_wide=True`` a tuple (long, wide_array, cohort_array) where the
    wide array is indexed [person, calendar week] with NaN for missing.
    """
    n_cal = n_weeks + cohort_offset
    cohort = (np.arange(n_people) >= (n_people + 1) // 2).astype(int)
    start = cohort * cohort_offset
    z = simulate_panel(world, n_people, n_cal, rng)
    if mu_sd > 0:
        # a smooth calendar wave: AR(1) with phi 0.9 scaled to mu_sd
        inn = rng.standard_normal(n_cal)
        mu = lfilter([1.0], [1.0, -0.9], inn)
        mu = (mu - mu.mean()) / mu.std() * mu_sd
        z = z + mu[None, :]
    y = transform(z) if (floor and transform is not None) else (
        PHQ4Transform.from_shares()(z) if floor else z.copy())
    cal = np.arange(n_cal)[None, :]
    rel = cal - start[:, None]
    observed = (rel >= 0) & (rel < n_weeks)
    observed &= rng.random((n_people, n_cal)) >= p_missing
    drops = rng.random(n_people) >= p_complete
    last = np.where(drops, rng.integers(min_stay, n_weeks, size=n_people), n_weeks)
    observed &= rel < last[:, None]
    y = np.where(observed, y, np.nan)
    long = wide_to_long(y, extra={"cohort": cohort})
    if return_wide:
        return long, y, cohort
    return long
