# Module A deviations (22 Nov 2026)

Each item is a departure from the registration or the task, or a place where the registration left a detail open and a choice was made. Nothing here was decided after a real-data outcome was seen; see methods.md for times.

| # | Deviation | Size | Effect |
|---|---|---|---|
| D1 | **Feng's sample is rebuilt approximately.** The inclusion rule (M1: complete 14-day window with >= 8 h location data each day) is a structural fit, not Feng's documented rule, which is not public. | 213 users against 215 (-2); 24,824 samples against 24,778 (+0.19%); min 5 against 61 per user; max 432 against 432; class counts 15,706 / 6,449 / 1,808 / 861 against 15,477 / 6,524 / 1,795 / 982; lowest share 0.6327 against 0.6246. | Matched on the registered criterion with the primary cut-points. Users and min per user miss; the minimum of 61 is not reachable from these files with 215 users. |
| D2 | **The 0-3 cut-point run is APPROXIMATE.** | Lowest share 0.7229 against 0.6246 (+9.8 pp). | Reported beside, as registered; does not decide. |
| D3 | **Test split differs from the derived target.** | 5,156 against 5,171 (-15); 2,813 / 1,647 / 475 / 221 against 2,856 / 1,639 / 438 / 238; Normal 54.56% against 55.23%. | The target itself is derived, not printed. |
| D4 | **Split rounding** chosen as train floor(0.7n), validation floor(0.1n) (M2) instead of forward.chronological_split's cumulative rule. | Test 5,156 against 5,042 with the cumulative rule. | Implemented in feng_sample.assign_split; forward.py unchanged. |
| D5 | **EWM weight criterion** applied at the 7-day task horizon (M6), not forward.choose_lambda's next-answer error. | Same grid and squared-error criterion. Chosen weight 0.30 (train and train + validation, both cut-point sets). | ewm_predict is used unchanged. |
| D6 | **Everyone-else operationalised** as the last complete ISO week ending on or before the forecast day, first-of-week totals, all 218 students (M7). | n/a | The registration says "everyone else that week". |
| D7 | **ID-only can see labels up to 7 days after a test sample's forecast time** (M8), because Feng's split is by samples and several answers can fall in one week. | Affects early test samples of people with several answers per week. | Mirrors Feng's with-ID models, which train on the same samples. |
| D8 | **Reference sensing models use the 7-day input window in training as well as at test time** (Feng trained on 14 days). Hyper-parameters fixed without tuning (M13). | n/a | Keeps the reference model forward-only. |
| D9 | **Section 8 robustness runs limited to the two that apply to Module A** (B7 cut-points; B13 distance median). | The completers, cohort, pre-2020, and leaver/stayer runs were not run for Module A. | Those runs are defined for the curve modules. |
| D10 | **A simulation test was redesigned before the real run** (planted signal moved near the target day; simulator option `feature_lead_days`). | Test-only change. | See methods.md, Code. |
| D11 | **The Gala task was not built** (A1, by instruction). | One of two published tasks. | Q1 is decided on Feng only, as registered. |

No library file that existed before this phase was edited (forward.py and bootstrap.py hashes unchanged). Nothing was added to prereg/amendments.md (not a path this track owns); the lead may want to record D1-D8 there.


## Gala task deviations and notes (added 2026-11-26)

| # | Item | Size | Effect |
|---|---|---|---|
| D12 | **Record-definition tie.** Three definitions give exactly 121 people (the same people), so the amendment's tie-break by class shares decided: (b). | Shares differ in the fifth decimal (distance 0.00106 vs 0.00111 / 0.00114); records differ by at most 59. | Little effect on any result; the rule was applied mechanically. |
| D13 | **Tie-break cut-points.** The amendment does not say which cut-points the share tie-break uses; the primary 0-2 set was used (G2). | n/a | Under 0-3 all three are far from the printed shares (distance 0.18). |
| D14 | **'Everyone else that week' can see later answers within the week** (literal amendment text, G5). | 33.1% of targets fall in the same ISO week as the 4th input record. | That predictor is weak (0.4830) and was never chosen. |
| D15 | **Per-user choices are fixed inside the bootstrap** (EWM weight, best predictor; G8). | n/a | The interval covers user sampling, not re-selection. |
| D16 | **B20 not applied** in Module A (Feng or Gala; G3). Omitted from the Feng deviations list of 22 Nov. | Post-commencement records are kept. | Matches the published tasks. |
| D17 | **Gala sample status under 0-3.** The amendment's match rule uses the 0-2 share only, so the sample is 'matched' for both sets; its 0-3 class shares do not match Gala's printed ones (lowest 71.79% against 62.87%). | 8.9 pp | 0-3 results are reported beside, not deciding. |

## Correction (2026-11-26)

The Module A report of 22 Nov 2026 called the four auto-captured parquet copies (deleted with the user's approval) "byte-identical" to the files in data/derived/. Only file sizes were compared. Corrected wording: the copies had **the same file size** as the project files (188,116; 7,243,634; 1,295,131 bytes). Their contents were not compared.
