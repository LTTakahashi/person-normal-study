"""pnstudy - analysis code for 'Does a personal baseline expire?'.

A four-year audit of the public College Experience Study.  Every function
takes a LONG person-week DataFrame (columns uid, week, value unless stated).
Import with ``sys.path.insert(0, '<root>/src')``.

Modules
-------
sim         four-world simulator (no real data)
retest      retest correlation by gap for uneven, partly missing series
statespace  ML fit of stable + slow + fast + error; r(k); memory weights
decompose   person / term / week decomposition; shared-calendar removal
rci         reliable change index; two-SD alarm
bootstrap   person-level bootstrap (2,000 draws), paired differences
forward     forward-only splits, thinning, carry-forward, no-sensor predictors
similarity  self-similarity rate of feature profiles by gap
pdf_check   reproduces the plan's simulated table      (python -m pnstudy.pdf_check)
recovery    parameter-recovery study on simulated data (python -m pnstudy.recovery)
"""
__version__ = "0.1.0"
