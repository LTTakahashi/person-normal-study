# Q1 verdict, Gala et al. 2026 task (Amendment 1)

Contract: Amendment 1 to https://osf.io/r346m, filed as OSF registration **https://osf.io/92kws** (date_registered **2026-11-26T18:31:45Z**). File `amendment_01_gala.md`, SHA-256 `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e` (5,859 bytes), written 2026-11-22 21:53 UTC. The lead verified it as public and identical to the hashed copy.
Structural pass (counts only, no score): 2026-11-26T18:39:00Z. Code frozen 2026-11-26T18:39:40Z (`gala_sample.py` a4130abf..., `module_a_gala.py` c6335e0e...).
**Single real-data run: started 2026-11-26T18:39:54Z, ended 18:40:04Z UTC**, after the registration time, from the folder's `src/`. Not repeated.
Paper: Gala et al., *From Detection to Forecasting*, 2026 IEEE/ACM CHASE, pp. 37-48, doi 10.1109/CHASE69719.2026.00011. Data: Nepal et al. 2024, doi 10.1145/3643501.
Intervals: 2,000-draw bootstrap resampling users (percentile 95%, seed 20261122). Per-user choices (EWM weight, best predictor) stay fixed within draws.

## Verdict, Gala task (primary cut-points 0-2 / 3-5 / 6-8 / 9-12): **HELD**

| Amendment 1, section 4 | Value | 95% interval | Users | Result |
|---|---|---|---|---|
| Best no-sensor user-averaged accuracy >= 0.757 | 0.7641 | [0.7372, 0.7909] | 121 | met on the point estimate (the interval reaches below 0.757) |
| Wrong if 0.777 - best > 0.03 with interval excluding zero | 0.0129 | [-0.0139, 0.0398] | 121 | not met (gap below 0.03; interval includes zero) |

For all 121 users the leave-one-user-out choice of best predictor was the weighted mean of past answers (ewm=121). The EWM weights chosen without each user ranged from 0.40 to 0.45 (median 0.45).
Gala's best model (generic XGBoost, 0.777) sees five activity scores plus the person's own last four PHQ-4 values at each input record. The person's PHQ-4 history alone, weighted, comes within 0.013 of it.

## Sample (Amendment 1, section 2): **matched**

| Definition | People with >= 160 records | Records kept | Samples | Lowest-class share, 0-2 | Lowest-class share, 0-3 |
|---|---|---|---|---|---|
| (a) every PHQ-4 answer | 121 | 26926 | 26442 | 0.6292 | 0.7180 |
| (b) every answer with a daily-sensing row for the same person and day | 121 | 26876 | 26392 | 0.6291 | 0.7179 |
| (c) (b) after the I-HOPE exclusions (day unlock time > 1,000 min; people whose PHQ-4 or unlock never varies) | 121 | 26867 | 26383 | 0.6292 | 0.7180 |
| (d) the first answer of each ISO week | 40 | 6816 | 6656 | 0.7259 | 0.8200 |

Definitions (a), (b) and (c) each give exactly 121 people, and the same 121 people. The tie went to the class shares (2.2). Under (b), the summed absolute difference from 62.87/26.03/7.24/3.87 is 0.00106, against 0.00111 for (a) and 0.00114 for (c); (b) is also closest at the printed two-decimal precision. **Chosen: (b), every answer with a daily-sensing row on the same day.** That is also the I-HOPE data point (35,289 records, 218 people before the 160-record rule).
(b) keeps 121 people (target 121) with 0-2 class shares 62.91 / 25.98 / 7.23 / 3.87%. The lowest share is within 0.05 pp of 62.87%, so the rebuild is **matched**. Under 0-3 the lowest share is 71.79%, 8.9 pp from Gala's printed share; so, as with Feng, Gala's printed counts come from the 0-2 rule, not the printed 0-3 rule.
Windows: 26,392 samples (n - 4 per person). In 23.2% of samples the 4th input record is more than 7 days before the target. In 33.1% the target falls in the same ISO week as the 4th input record; there the 'everyone else, week of 4th input' and 'target week' versions coincide.

## Test scores, primary cut-points

| Predictor | User-averaged accuracy [95%] | Lowest / highest user | Users | Samples |
|---|---|---|---|---|
| Best no-sensor (chosen per user, leave-one-user-out) | 0.7641 [0.7372, 0.7909] | 0.467 / 1.000 | 121 | 26392 |
| Weighted mean of past answers (EWM) | 0.7641 [0.7372, 0.7909] | 0.467 / 1.000 | 121 | 26392 |
| Last answer | 0.7585 [0.7329, 0.7839] | 0.449 / 1.000 | 121 | 26392 |
| ID-only (running modal class) | 0.6874 [0.6511, 0.7239] | 0.294 / 1.000 | 121 | 26392 |
| Everyone else, ISO week of 4th input record | 0.4830 [0.4584, 0.5072] | 0.057 / 0.689 | 121 | 26392 |
| Everyone else, target week (NOT available at forecast time) | 0.4846 [0.4602, 0.5078] | 0.053 / 0.693 | 121 | 26392 |
| Always Normal (check) | 0.6053 [0.5511, 0.6601] | 0.000 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov on value: class state, k = 4 | 0.7491 [0.7223, 0.7761] | 0.440 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: class, k = 5 | 0.7490 [0.7221, 0.7762] | 0.424 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: raw 0-12 state, k = 4 | 0.7511 [0.7256, 0.7772] | 0.442 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: raw, k = 5 | 0.7538 [0.7283, 0.7795] | 0.449 / 1.000 | 121 | 26392 |

Missing predictions filled: 0 for every registered predictor.

## Beside the verdict

- **Gala's no-sensor models.** Our best no-sensor score (0.7641) is above Gala's single-user Markov on value (0.708) and on delta (0.682), and above single-user PatchTST (0.744), which also sees sensing.
- **Always Normal** (user-averaged): 0.6053 [0.5511, 0.6601], against the about 0.60 inferred from Gala's Table II (0.596).
- **Fold check, 200 random 89/32 user splits** (weight and best predictor chosen on the 89, scored on the 32). Best no-sensor: mean 0.7670, SD 0.0237, central 95% of splits 0.7236-0.8079, range 0.7028-0.8269. EWM was chosen in 200 of 200 splits. A 32-user test fold moves the score by about ±0.05, so Gala's single fold-averaged figure carries similar uncertainty.
- **EXPLORATORY Markov-on-value reimplementation** (order-k chain on the person's own past values, updated online; unseen context repeats the previous value). Four variants score 0.7490 to 0.7538, all above Gala's printed 0.708: **0.708 is not reproduced** by any variant on this sample. Lowest user 0.440 (Gala 0.409), highest 1.000 (Gala 1.000).
- **EXPLORATORY correlation of per-user accuracy with per-user PHQ-4 SD** (121 users). Markov class k = 4: -0.7802 [-0.8532, -0.6874]; best no-sensor: -0.8071 [-0.8760, -0.7160]; last answer: -0.7657 [-0.8430, -0.6657]. Gala report -0.886 / -0.854 / -0.889. Same sign; ours are smaller in size, and their intervals exclude -0.886.

## Beside it: 0-3 / 4-6 / 7-9 / 10-12 cut-points (B7)

Verdict on this set: **HELD** (not deciding). Best no-sensor (EWM for all users) 0.8090 [0.7827, 0.8361]; 0.777 minus best -0.0320 [-0.0591, -0.0057]. The sample is the same 121 people, matched under 2.4, but its 0-3 class shares do not match Gala's printed shares (lowest 71.79% against 62.87%).

| Predictor | User-averaged accuracy [95%] | Lowest / highest user | Users | Samples |
|---|---|---|---|---|
| Best no-sensor (chosen per user, leave-one-user-out) | 0.8090 [0.7827, 0.8361] | 0.449 / 1.000 | 121 | 26392 |
| Weighted mean of past answers (EWM) | 0.8090 [0.7827, 0.8361] | 0.449 / 1.000 | 121 | 26392 |
| Last answer | 0.8038 [0.7789, 0.8301] | 0.485 / 1.000 | 121 | 26392 |
| ID-only (running modal class) | 0.7486 [0.7120, 0.7862] | 0.325 / 1.000 | 121 | 26392 |
| Everyone else, ISO week of 4th input record | 0.6939 [0.6425, 0.7444] | 0.024 / 1.000 | 121 | 26392 |
| Everyone else, target week (NOT available at forecast time) | 0.6941 [0.6429, 0.7446] | 0.024 / 1.000 | 121 | 26392 |
| Always Normal (check) | 0.6972 [0.6457, 0.7487] | 0.024 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov on value: class state, k = 4 | 0.8000 [0.7731, 0.8276] | 0.406 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: class, k = 5 | 0.7996 [0.7732, 0.8274] | 0.449 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: raw 0-12 state, k = 4 | 0.7974 [0.7716, 0.8241] | 0.479 / 1.000 | 121 | 26392 |
| EXPLORATORY Markov: raw, k = 5 | 0.8008 [0.7756, 0.8274] | 0.485 / 1.000 | 121 | 26392 |

## What this does and does not show

- On a rebuild that matches Gala's people and class shares, the person's own past PHQ-4 answers, weighted, reach within about 0.01 of Gala's best population model, which uses sensing plus the same answers. The difference's interval includes zero.
- The held verdict rests on the point estimate: the interval for our score (0.7372-0.7909) straddles the 0.757 threshold.
- Gala's 0.777 is a fold-averaged score on a different random user partition; it is treated as fixed (Amendment 1, section 4).
- The record definition was chosen by the registered tie-break among three definitions that keep the same 121 people and differ by at most 59 records.
