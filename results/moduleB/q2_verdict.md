# Q2 verdict: how long does the PHQ-4 baseline last?

**Verdict: UNDETERMINED** (pre-registration section 7, Q2).

Analysis set: 178 people with at least 52 answered weeks; post-commencement weeks dropped (B20); first answer of each ISO week, total recomputed from items (B2, B3). Intervals: 2,000-draw person bootstrap for model-free quantities; person-clustered sandwich for the state-space fit (B17).

## Each condition of the 'held' rule

| condition | value | result |
|---|---|---|
| r(one term) - r(three years): 95% interval wholly above 0.05 | 0.251 [0.181, 0.325] | hit |
| anchor one_week in 0.65-0.75 | 0.776 | missed |
| anchor one_term in 0.50-0.55 | 0.597 | missed |
| anchor one_year in 0.40-0.50 | 0.507 | missed |
| anchor three_years in 0.30-0.42 | 0.346 | hit |
| slow half-life in 26-104 weeks | 49.6 weeks | hit |
| slow share >= 0.15 | 0.294 | hit |
| slow part supported by LR test (p < 0.05) | p = 1.23e-52 | hit |

## 'We are wrong' rule

The 95% interval of r(one term) - r(three years) is [0.181, 0.325] (178 people). It does not lie wholly within -0.05 to 0.05.

## State-space shares (observed-score shares)

| part | share | 95% interval |
|---|---|---|
| fixed | 0.327 | 0.126 to 0.596 |
| slow | 0.294 | 0.121 to 0.524 |
| fast | 0.213 | 0.144 to 0.258 |
| error | 0.165 | 0.119 to 0.197 |

Slow half-life 49.6 weeks (95% interval 10.7 to 221.6); phi_a 0.9861, phi_s 0.686; LR test for 'no slow part' p = 1.23e-52, for 'no stable part' p = 0.028 (178 people, 23143 answered weeks).

Known biases of observed-score shares (pre-registration section 8, limits 2-4; recovery study): with an integer score and a floor the error share reads about 0.04 too high and the stable and slow shares too low; a share whose true value is zero is over-estimated and is judged by the LR test; a six-month and a one-year half-life are confused in 7% to 20% of simulated studies. The half-life itself is nearly unaffected by the floor.
## Notes (written after the run, from the saved tables)

- The verdict anchors are the model-free pooled Pearson values (methods.md, D3). The same three anchors also fall above their predicted ranges in the Spearman and polychoric versions. In the state-space version (week level removed) the one-year anchor, 0.469, falls inside its range (anchors.csv).
- The slow part is clearly supported (LR 239.1, p = 1.2e-52; BIC lower by 228.7). The stable part is supported only weakly: LR p = 0.028, while BIC slightly prefers the model without it (85,380.8 against 85,382.3). Its share interval is wide (0.126 to 0.596).
- The slow half-life is 49.6 weeks with a 95% sandwich interval of 10.7 to 221.6 weeks (4.6-fold below and 4.5-fold above the estimate; 178 people). The recovery study's figure that this design places a half-life within about a factor of two did not hold on the real data: the interval contains six months, one year and two years (26, 52 and 104 weeks) alike.
- One-week retest for Module E (B16): 0.776 (0.729 to 0.816), the model-free Pearson r at gap 1 in the main set (178 people, 19,288 pairs).
- Robustness (robustness.csv): r(one term) - r(three years) stays above 0.05 in the completers (0.292; 0.219 to 0.360; 118 people), in the 2017 cohort (0.272; 0.185 to 0.377; 87), in the 2018 cohort (0.225; 0.095 to 0.325; 91) and in the polychoric curve (0.298; 0.221 to 0.378; 178). Stayers and leavers do not differ on their first-year curves (stayers minus leavers at gaps 1-26 pooled: 0.053; -0.083 to 0.177; 217 people).
