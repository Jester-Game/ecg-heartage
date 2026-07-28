# Run summary

Aggregated from 8 run JSON(s) in `results/`. Values are mean +/- sample sd across seeds; a tag with one seed shows the bare value and is marked `n=1`.

| tag        | seeds   | split | age MAE (yrs) | sex AUC           | age r           | gap-vs-age r     | best epoch   | train (s)    |
|------------|---------|-------|---------------|-------------------|-----------------|------------------|--------------|--------------|
| archtest   | 1 (n=1) | val   | 9.91          | 0.7549            | 0.673           | -0.666           | 5.0          | 38.6         |
| baseline   | 3       | val   | 9.81 +/- 0.07 | 0.7512 +/- 0.0038 | 0.682 +/- 0.003 | -0.686 +/- 0.022 | 15.7 +/- 4.6 | 29.3 +/- 0.6 |
| w64_lr1e-3 | 1 (n=1) | val   | 9.82          | 0.7611            | 0.680           | -0.757           | 15.0         | 66.7         |
| w64_lr3e-3 | 1 (n=1) | val   | 9.80          | 0.7632            | 0.676           | -0.702           | 15.0         | 67.2         |
| w96_lr1e-3 | 1 (n=1) | val   | 9.86          | 0.7481            | 0.678           | -0.734           | 14.0         | 112.8        |
| w96_lr3e-3 | 1 (n=1) | val   | 9.85          | 0.7698            | 0.674           | -0.730           | 15.0         | 121.6        |

## Statistical guardrail

Power analysis on the held-out test fold (n = 2164), fixed in ROADMAP.md before any experiment was run:

- 95% CI half-width on MAE: about +/- 0.4 years.
- Minimum detectable paired difference: 0.27 to 0.6 years.
- Sex AUC precision: about +/- 0.014.
- Enforced here: any MAE difference below 0.5 years is reported as within noise.
- Observed bootstrap CI half-widths in these runs: 0.336 to 0.361 years, measured, not assumed.

## Pairwise MAE comparisons

| comparison               | mean MAE diff (a - b) | paired 95% CI    | verdict                                                     |
|--------------------------|-----------------------|------------------|-------------------------------------------------------------|
| archtest vs baseline     | +0.099                | [-0.060, +0.253] | WITHIN NOISE: |+0.099| < 0.5 yrs, do not claim a difference |
| archtest vs w64_lr1e-3   | +0.084                | [-0.096, +0.262] | WITHIN NOISE: |+0.084| < 0.5 yrs, do not claim a difference |
| archtest vs w64_lr3e-3   | +0.104                | [-0.067, +0.275] | WITHIN NOISE: |+0.104| < 0.5 yrs, do not claim a difference |
| archtest vs w96_lr1e-3   | +0.051                | [-0.160, +0.253] | WITHIN NOISE: |+0.051| < 0.5 yrs, do not claim a difference |
| archtest vs w96_lr3e-3   | +0.056                | [-0.129, +0.236] | WITHIN NOISE: |+0.056| < 0.5 yrs, do not claim a difference |
| baseline vs w64_lr1e-3   | -0.015                | [-0.156, +0.126] | WITHIN NOISE: |-0.015| < 0.5 yrs, do not claim a difference |
| baseline vs w64_lr3e-3   | +0.005                | [-0.120, +0.126] | WITHIN NOISE: |+0.005| < 0.5 yrs, do not claim a difference |
| baseline vs w96_lr1e-3   | -0.048                | [-0.190, +0.090] | WITHIN NOISE: |-0.048| < 0.5 yrs, do not claim a difference |
| baseline vs w96_lr3e-3   | -0.043                | [-0.184, +0.094] | WITHIN NOISE: |-0.043| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w64_lr3e-3 | +0.019                | [-0.112, +0.147] | WITHIN NOISE: |+0.019| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w96_lr1e-3 | -0.033                | [-0.212, +0.152] | WITHIN NOISE: |-0.033| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w96_lr3e-3 | -0.028                | [-0.158, +0.096] | WITHIN NOISE: |-0.028| < 0.5 yrs, do not claim a difference |
| w64_lr3e-3 vs w96_lr1e-3 | -0.053                | [-0.232, +0.134] | WITHIN NOISE: |-0.053| < 0.5 yrs, do not claim a difference |
| w64_lr3e-3 vs w96_lr3e-3 | -0.048                | [-0.180, +0.077] | WITHIN NOISE: |-0.048| < 0.5 yrs, do not claim a difference |
| w96_lr1e-3 vs w96_lr3e-3 | +0.005                | [-0.183, +0.191] | WITHIN NOISE: |+0.005| < 0.5 yrs, do not claim a difference |

Rows marked split `val` are validation-fold numbers, not test. The test fold is touched once, at the end.

