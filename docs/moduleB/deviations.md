# Module B (Q2): deviations from the pre-registration and from the task

Pre-registration https://osf.io/r346m (2026-11-22 21:32 UTC). Every item below was decided before the single real
run (code frozen 2026-11-22T21:55:50Z; run 21:56:09-21:57:09 UTC) except where marked "after the run". No item was
changed after an outcome was seen.

| # | What | Registered / asked | Done | Magnitude and reason |
|---|---|---|---|---|
| 1 | Latent shares and half-life for the ordinal (floor) run | Section 8: "an ordinal model for the floor"; task: each run reports the shares and half-life where it fits | Polychoric retest curve and anchors only; no latent shares | A least-squares fit of the section-5 curve to a polychoric curve was not identified on simulated floored data (slow and fast parts swapped in the fixed-baseline world). Reported as not estimable rather than reported unreliably. |
| 2 | Late starters dropped (B6 sensitivity run) | B6: two late starters flagged and dropped in a sensitivity run | Not run as a separate row | Both late starters are outside the 178-person main set (structural count), so the run is identical to the main run. |
| 3 | Gaps that end before March 2020 | Section 8 | Weeks with period = pre_remote (to the boundary week 9-15 Mar 2020 inclusive, B9) | Follows B9's definition of pre-remote. The three-year anchor and r(term) - r(three years) cannot be computed (the pre-remote stretch is about 132 weeks; 0 pairs at 150-162). The pre-remote state-space fit has degenerate sandwich intervals (0 to 1 for the shares) and is uninformative. |
| 4 | State-space fits on further robustness curves | Task: "where it fits" | Fitted on the main set, completers, each cohort and pre-remote weeks; not on the Spearman or polychoric curves (no likelihood) or the first-year leavers/stayers curves | 52 weeks cannot identify a 26-104-week half-life. |
| 5 | Spearman intervals | Section 6: Spearman beside Pearson | Library default (`exact_spearman=False`): ranks computed once on the full sample, resampled in the bootstrap | Registered library behaviour; a small approximation of the Spearman interval only. Point estimates exact. |
| 6 | Observations entering the state-space fit | All 23,144 answered weeks of the main set | 23,143 | `remove_week_effect` drops cohort-weeks with fewer than 5 answers (library default): 1 answer removed. |
| 7 | Leavers against stayers | Section 8 | On all of B4 (stayers = 118 completers, leavers = the other 100 people; 99 to 96 contribute pairs at the summary gaps), not on the 178-person main set | Leavers mostly have fewer than 52 answered weeks, so restricting to the main set would remove most of them. |
| 8 | Completer count | B5: reported against the paper's 123 | 118 | Reported, not a deviation of method: the B5 rule on these files gives 118 (all of them in the main set). |
| 9 | Same-week exploratory row | (not registered) | Row "two answers on different days" labelled EXPLORATORY | It equals the main row because no same-week pair fell on a single day (found after the run; the row was specified before). |
| 10 | Library files | R6 | `retest.py`, `statespace.py` and every other registered file unchanged (hashes match section 9) | No bug was found that needed an edit. |
| 11 | Note column of robustness.csv | - | After the run, a leading "; " was stripped from note strings when the CSV was written | Formatting only; no number changed. |
| 12 | Anchors used by the verdict | Section 7 names "the four anchor values" | Model-free pooled Pearson anchors (D3), unrounded, closed ranges (D4) | Decision fixed before the run; Spearman, polychoric and model-implied values are reported beside them. |

Nothing for Modules C-F was computed.
