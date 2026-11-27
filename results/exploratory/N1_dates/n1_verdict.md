# N1. Dates in place of features (Feng task)

Status: EXPLORATORY (Amendment 2, https://osf.io/rf97d, registered 2026-11-27T00:54:32Z). Written by `pnstudy.explore_ladder`.

Rule (amendment N1): supports the reading if both accuracy intervals, (a) minus (b) and (a) minus (c), lie below +0.02. Counts against it if either interval lies wholly above 0. Anything else is not settled. The rule is applied under the primary 0-2 cut-points (B7). If both conditions hold, the result counts against the reading.

**Result: supports the reading** (both intervals lie below +0.02).

| Cut-points | (a) minus (b), accuracy | (a) minus (c), accuracy | rule | people | test samples |
|---|---|---|---|---|---|
| primary_0-2 | -0.0081 (-0.0204 to +0.0029) | -0.0029 (-0.0090 to +0.0031) | supports the reading | 213 | 5156 |
| alt_0-3 | -0.0072 (-0.0153 to +0.0002) | -0.0047 (-0.0104 to +0.0006) | supports the reading (beside, not deciding) | 213 | 5156 |

| Cut-points | Variant | Inputs | Model kept | Accuracy (95% interval) | Macro-F1 (95% interval) |
|---|---|---|---|---|---|
| primary_0-2 | (a) | six feature deviations + EWM level (as registered) | lr | 0.7151 (0.6811 to 0.7494) | 0.5639 (0.4948 to 0.6084) |
| primary_0-2 | (b) | date fields + EWM level | gbt | 0.7232 (0.6896 to 0.7570) | 0.5912 (0.5212 to 0.6390) |
| primary_0-2 | (c) | EWM level alone | lr | 0.7180 (0.6840 to 0.7524) | 0.5641 (0.4967 to 0.6103) |
| alt_0-3 | (a) | six feature deviations + EWM level (as registered) | lr | 0.7587 (0.7235 to 0.7915) | 0.5501 (0.4490 to 0.6078) |
| alt_0-3 | (b) | date fields + EWM level | lr | 0.7659 (0.7324 to 0.7978) | 0.5802 (0.4777 to 0.6338) |
| alt_0-3 | (c) | EWM level alone | lr | 0.7634 (0.7297 to 0.7953) | 0.5777 (0.4744 to 0.6370) |

Date inputs of (b), taken in the week of the forecast day (target day minus 7 days): week_of_term, days_break, phase_in_term, phase_exam, phase_break, period_remote. An indicator whose smaller group holds under 5% of the fitting samples is not used.

Check: variant (a) is the registered reference sensing model. Its test accuracy under the 0-2 cut-points is 0.7151.
Registered value: 0.7151. The two agree.

Sample: 213 people, 24824 samples (registered rule and split). Intervals: 2000-draw bootstrap that resamples people, seed 20261122, percentile 95%; differences are paired.
