# N3. Change samples and per-person lift

Status: EXPLORATORY (Amendment 2, https://osf.io/rf97d, registered 2026-11-27T00:54:32Z). Written by `pnstudy.explore_ladder`.

Rule (amendment N3): on the Feng task, primary 0-2 cut-points, the paired difference in accuracy on change samples, sensing minus EWM. Supports the reading if the interval lies below +0.03. Counts against it if the interval lies wholly above 0. Anything else is not settled. If both conditions hold, the result counts against the reading.

**Result: counts against the reading** (the interval lies wholly above 0).

Deciding number: +0.0399 (+0.0166 to +0.0629); 179 people, 1529 change samples.

| Task | Cut-points | Share of change samples (95% interval) | people | samples | change samples |
|---|---|---|---|---|---|
| feng | primary_0-2 | 0.2965 (0.2635 to 0.3279) | 213 | 5156 | 1529 |
| feng | alt_0-3 | 0.2523 (0.2205 to 0.2868) | 213 | 5156 | 1301 |
| gala | primary_0-2 | 0.2279 (0.2017 to 0.2540) | 121 | 26392 | 6015 |
| gala | alt_0-3 | 0.1822 (0.1565 to 0.2071) | 121 | 26392 | 4808 |

| Task | Cut-points | Predictor | Accuracy, change samples | Accuracy, stay samples | Accuracy, all |
|---|---|---|---|---|---|
| feng | primary_0-2 | always_normal | 0.3126 (0.2753 to 0.3478) | 0.6438 (0.5740 to 0.7069) | 0.5456 (0.4838 to 0.6031) |
| feng | primary_0-2 | id_only | 0.3970 (0.3656 to 0.4262) | 0.7237 (0.6652 to 0.7774) | 0.6268 (0.5742 to 0.6777) |
| feng | primary_0-2 | last | 0.0000 (0.0000 to 0.0000) | 1.0000 (1.0000 to 1.0000) | 0.7035 (0.6721 to 0.7365) |
| feng | primary_0-2 | ewm | 0.2865 (0.2628 to 0.3099) | 0.8994 (0.8782 to 0.9179) | 0.7176 (0.6832 to 0.7522) |
| feng | primary_0-2 | sensing | 0.3264 (0.3038 to 0.3483) | 0.8790 (0.8524 to 0.9015) | 0.7151 (0.6811 to 0.7494) |
| feng | alt_0-3 | always_normal | 0.3436 (0.3074 to 0.3787) | 0.7463 (0.6817 to 0.8027) | 0.6447 (0.5847 to 0.7008) |
| feng | alt_0-3 | id_only | 0.3882 (0.3568 to 0.4184) | 0.8254 (0.7771 to 0.8685) | 0.7151 (0.6657 to 0.7608) |
| feng | alt_0-3 | last | 0.0000 (0.0000 to 0.0000) | 1.0000 (1.0000 to 1.0000) | 0.7477 (0.7132 to 0.7795) |
| feng | alt_0-3 | ewm | 0.3082 (0.2878 to 0.3298) | 0.9196 (0.9009 to 0.9357) | 0.7653 (0.7329 to 0.7968) |
| feng | alt_0-3 | sensing | 0.3520 (0.3288 to 0.3747) | 0.8960 (0.8709 to 0.9179) | 0.7587 (0.7235 to 0.7915) |
| gala | primary_0-2 | always_normal | 0.3207 (0.2906 to 0.3511) | 0.7205 (0.6626 to 0.7726) | 0.6294 (0.5735 to 0.6836) |
| gala | primary_0-2 | id_only | 0.3800 (0.3617 to 0.3974) | 0.7985 (0.7627 to 0.8308) | 0.7032 (0.6643 to 0.7404) |
| gala | primary_0-2 | last | 0.0000 (0.0000 to 0.0000) | 1.0000 (1.0000 to 1.0000) | 0.7721 (0.7460 to 0.7983) |
| gala | primary_0-2 | ewm | 0.2466 (0.2365 to 0.2569) | 0.9356 (0.9243 to 0.9457) | 0.7786 (0.7514 to 0.8048) |
| gala | alt_0-3 | always_normal | 0.3432 (0.3161 to 0.3721) | 0.8007 (0.7504 to 0.8465) | 0.7174 (0.6632 to 0.7684) |
| gala | alt_0-3 | id_only | 0.3829 (0.3628 to 0.4019) | 0.8504 (0.8197 to 0.8792) | 0.7653 (0.7281 to 0.8022) |
| gala | alt_0-3 | last | 0.0000 (0.0000 to 0.0000) | 1.0000 (1.0000 to 1.0000) | 0.8178 (0.7929 to 0.8435) |
| gala | alt_0-3 | ewm | 0.2708 (0.2581 to 0.2833) | 0.9469 (0.9365 to 0.9564) | 0.8237 (0.7982 to 0.8491) |

| Task | Cut-points | Part | Paired difference | Estimate (95% interval) | people | samples |
|---|---|---|---|---|---|---|
| feng | primary_0-2 | all | sensing minus ewm | -0.0025 (-0.0159 to +0.0107) | 213 | 5156 |
| feng | primary_0-2 | all | BESIDE: model (a) minus model (c), same model class | -0.0029 (-0.0090 to +0.0031) | 213 | 5156 |
| feng | primary_0-2 | all | BESIDE: model (a) minus model (b), same model class | -0.0081 (-0.0204 to +0.0029) | 213 | 5156 |
| feng | primary_0-2 | change | sensing minus ewm | +0.0399 (+0.0166 to +0.0629) | 179 | 1529 |
| feng | primary_0-2 | change | BESIDE: model (a) minus model (c), same model class | +0.0013 (-0.0117 to +0.0144) | 179 | 1529 |
| feng | primary_0-2 | change | BESIDE: model (a) minus model (b), same model class | +0.0118 (-0.0091 to +0.0327) | 179 | 1529 |
| feng | primary_0-2 | stay | sensing minus ewm | -0.0204 (-0.0367 to -0.0058) | 212 | 3627 |
| feng | primary_0-2 | stay | BESIDE: model (a) minus model (c), same model class | -0.0047 (-0.0121 to +0.0024) | 212 | 3627 |
| feng | primary_0-2 | stay | BESIDE: model (a) minus model (b), same model class | -0.0165 (-0.0313 to -0.0026) | 212 | 3627 |
| feng | alt_0-3 | all | sensing minus ewm | -0.0066 (-0.0188 to +0.0040) | 213 | 5156 |
| feng | alt_0-3 | all | BESIDE: model (a) minus model (c), same model class | -0.0047 (-0.0104 to +0.0006) | 213 | 5156 |
| feng | alt_0-3 | all | BESIDE: model (a) minus model (b), same model class | -0.0072 (-0.0153 to +0.0002) | 213 | 5156 |
| feng | alt_0-3 | change | sensing minus ewm | +0.0438 (+0.0237 to +0.0628) | 159 | 1301 |
| feng | alt_0-3 | change | BESIDE: model (a) minus model (c), same model class | +0.0054 (-0.0068 to +0.0172) | 159 | 1301 |
| feng | alt_0-3 | change | BESIDE: model (a) minus model (b), same model class | -0.0023 (-0.0196 to +0.0145) | 159 | 1301 |
| feng | alt_0-3 | stay | sensing minus ewm | -0.0236 (-0.0380 to -0.0113) | 213 | 3855 |
| feng | alt_0-3 | stay | BESIDE: model (a) minus model (c), same model class | -0.0080 (-0.0154 to -0.0016) | 213 | 3855 |
| feng | alt_0-3 | stay | BESIDE: model (a) minus model (b), same model class | -0.0088 (-0.0201 to +0.0010) | 213 | 3855 |
| gala | primary_0-2 | all | ewm minus last | +0.0065 (+0.0017 to +0.0109) | 121 | 26392 |
| gala | primary_0-2 | change | ewm minus last | +0.2466 (+0.2365 to +0.2569) | 118 | 6015 |
| gala | primary_0-2 | stay | ewm minus last | -0.0644 (-0.0757 to -0.0543) | 121 | 20377 |
| gala | alt_0-3 | all | ewm minus last | +0.0059 (+0.0012 to +0.0107) | 121 | 26392 |
| gala | alt_0-3 | change | ewm minus last | +0.2708 (+0.2581 to +0.2833) | 109 | 4808 |
| gala | alt_0-3 | stay | ewm minus last | -0.0531 (-0.0635 to -0.0436) | 121 | 21584 |

The last answer is wrong on every change sample and right on every stay sample by definition. Per-person lift is in `n3_person_lift.csv`.
Gala task: record definition (b), 121 people, 26876 records. Intervals: 2000-draw bootstrap that resamples people, seed 20261122, percentile 95%.
