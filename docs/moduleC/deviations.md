# Module C: deviations and interpretations

All items were fixed before the single real-data run. None was changed after a real-data result was seen.

1. **Verdict set is 166, not 178.** The main set's 12 platform switchers are excluded from the verdict curves and run separately as EXPLORATORY (B19). The verdict uses the pooled within-platform correlation of the 149 iOS-only and 17 Android-only people (C1, C2).
2. **Within-platform statistic.** The registration says "within platform" without a formula. Pairs must share a platform stratum, and correlations are pooled within platform: co-moments are taken about each platform's own means (C2). iOS and Android curves are given beside it.
3. **Shared-calendar pool is all platforms.** B14 is applied as worded: the other students in the same cohort and week, whatever their platform (C6). With at most 10 Android users per cohort, a platform-specific pool under the 20-others rule is impossible.
4. **Verdict overlap.** Section 7's "held" and "wrong" conditions can both be true (for example, all three place features 0.01-0.05 below the PHQ-4 and the others above). Decision C-V1: the falsification rule wins and the verdict is FAILED.
5. **Operating-system releases.** Every release listed in `os_releases.csv` for the pair's platform is counted except Android 12L, which B18 excludes. Android 8.1 (5 Dec 2017) is therefore counted (C10).
6. **Term change** is read as the first day of classes of each term, summer terms included (C10).
7. **Pairs that touch an event without straddling it** (the event falls inside one of the two weeks) are left out of both the event set and the comparison set (C10).
8. **Section 8 robustness runs not applied to Module C** (C14):
   - (a) The ordinal (polychoric) model for the PHQ-4 floor is a Q2 run; Module B reports it. Spearman is given beside every Pearson here.
   - (b) The two B7 class cut-point sets concern Module A's classes only.
   - (c) Leavers against stayers concerns dropout bias in the Q2 PHQ-4 curve. Module C's verdict compares features with the PHQ-4 on the same people and pairs, and a first-year curve cannot hold the full one-year bin.
9. **Self-similarity scaling.** Features are z-scored within platform, not over all person-weeks (the library default), so that platform differences do not count as personal distinctiveness (C11). Switchers are not included.
10. **Library.** No library file was edited. `retest.retest_bootstrap` builds a fresh person index for each input frame, so it cannot give joint draws across series. Module C therefore has its own bootstrap that uses one person index and one draw matrix per set (C7). This is a design limit, not a bug.

## Found after the real run (no choice changed, nothing re-run)

11. **The pooled within-platform Spearman is in effect the iOS Spearman.** Ranks are taken within each platform's pair sample (C7), and rank co-moments grow with roughly the cube of the number of pairs. So the iOS stratum (about 50,000-78,000 pairs at one year) swamps the Android stratum (about 8,000).
    - Example: one-year sleep Spearman is 0.4220 pooled, 0.4221 iOS and 0.3313 Android.
    - The Pearson statistic that decides the verdict pools raw co-moments, which grow only linearly with pairs, and is not affected.
    - The Spearman columns labelled `within_platform` should be read as iOS-weighted.
    - A fix (within-platform ranks scaled to percentiles) would be an amendment and is not applied here.
12. **Sleep: Pearson and Spearman disagree.**
    - At one year, the Pearson difference from the PHQ-4 is -0.232 (95% CI -0.372 to -0.070).
    - The (iOS-weighted) Spearman difference is -0.062.
    - So the sleep side of the verdict depends on the scale of the statistic. The registered statistic is Pearson, and the verdict stands as computed.
