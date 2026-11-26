# Amendments and decision log for https://osf.io/r346m

Registered document SHA-256 `787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd` (registered 2026-11-22 21:32 UTC).
This log was compiled 2026-11-22 22:28 UTC.

## Amendments

| No. | Written | File | SHA-256 | Status |
|---|---|---|---|---|
| 1 | 2026-11-22 21:53 UTC | `prereg/amendment_01_gala.md` | `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e` | Approved; awaiting public posting. No Gala sample is built before then. |

## Operational decisions made before the real-data runs

The registration left these details open. Each module fixed them in code, tested that code on simulated data, and froze it before its single real-data run:

- **Module A:** code frozen 21:54:43 UTC, real run about 21:55 UTC.
- **Module B:** code frozen 21:55:50 UTC, real run 21:56:09 to 21:57:09 UTC.

Both runs came after the registration. The decisions are recorded with their reasons in each module's own files, written by the modules at the time. This log collects the ones that differ from, or go beyond, the wording of the registration. It was compiled after the runs.

**Module A (Q1, Feng task).** Full list in [deviations.md]({{artifact:e061d2f8-45dc-4adc-ae8a-3c5a55199619}}) and [methods.md]({{artifact:626e48c2-8a66-4ac8-ac54-823a23c95e90}}).

1. **Sample rule.** Chosen from a grid of 1,512 candidate rules on structural counts only: every answer whose 14-day window has 14 person-days with at least 8 h of location data, and no user filter. The result is 213 users and 24,824 samples, with a minimum of 5 samples per user (Feng: 215, 24,778 and 61). It meets the registered match rule.
2. **Split rounding.** Train is floor(0.7n), validation is floor(0.1n) and test is the rest: 5,156 test samples against the derived 5,171.
3. **Weighted-mean weight.** Chosen by squared error at the 7-day forecast horizon, not one step ahead.
4. **"Everyone else that week."** The last complete ISO week ending on or before the forecast day, over all 218 students.
5. **Reference sensing models.** Trained on the 7-day input window (Feng trains on 14 days), with hyper-parameters fixed in advance.
6. **Robustness runs.** Of the section 8 runs, only B7 (cut-points) and B13 (distance median) apply to Module A.

**Module B (Q2).** Full list in [deviations.md]({{artifact:ed28db02-d049-4662-9949-98b3158cec4e}}) and [methods.md]({{artifact:33d68eaa-b9d4-44f0-b473-1d100e09ef19}}).

1. **Anchors.** Model-free pooled Pearson in bins 1, 12-14, 50-54 and 150-162 weeks.
2. **"Supported by the LR test".** Read as p < 0.05. The shared calendar is removed within cohort and week (B14).
3. **Ordinal run.** A polychoric retest by gap. Latent shares were dropped because simulation showed they are not identified.
4. **One-week retest for Module E (B16).** The model-free gap-1 Pearson in the main set.
5. **Leavers against stayers.** Run on all 218 people (B4), not only the main set of 178.

None of these choices was changed after a real-data result was seen.
