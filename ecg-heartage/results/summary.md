# Run summary

Aggregated from 31 run JSON(s) in `results/`. Values are mean +/- sample sd across seeds; a tag with one seed shows the bare value and is marked `n=1`.

| tag                | seeds   | split | age MAE (yrs)  | sex AUC           | age r           | gap-vs-age r     | best epoch   | train (s)     |
|--------------------|---------|-------|----------------|-------------------|-----------------|------------------|--------------|---------------|
| archtest           | 1 (n=1) | val   | 9.91           | 0.7549            | 0.673           | -0.666           | 5.0          | 38.6          |
| baseline           | 3       | val   | 9.81 +/- 0.07  | 0.7512 +/- 0.0038 | 0.682 +/- 0.003 | -0.686 +/- 0.022 | 15.7 +/- 4.6 | 29.3 +/- 0.6  |
| deg_ad8232_good    | 3       | val   | 9.85 +/- 0.03  | 0.7553 +/- 0.0017 | 0.685 +/- 0.008 | -0.642 +/- 0.047 | 20.0 +/- 3.6 | 29.5 +/- 0.1  |
| deg_ad8232_poor    | 3       | val   | 10.44 +/- 0.24 | 0.7209 +/- 0.0113 | 0.632 +/- 0.021 | -0.719 +/- 0.051 | 12.0 +/- 4.4 | 29.0 +/- 0.2  |
| deg_ad8232_typical | 3       | val   | 9.97 +/- 0.13  | 0.7478 +/- 0.0121 | 0.677 +/- 0.006 | -0.700 +/- 0.035 | 11.0 +/- 1.7 | 29.1 +/- 0.1  |
| lp15               | 1 (n=1) | val   | 10.03          | 0.7502            | 0.677           | -0.636           | 22.0         | 29.0          |
| lp25               | 1 (n=1) | val   | 9.80           | 0.7438            | 0.686           | -0.684           | 21.0         | 29.0          |
| lp40               | 1 (n=1) | val   | 9.78           | 0.7564            | 0.699           | -0.581           | 16.0         | 28.8          |
| resnet             | 3       | val   | 10.02 +/- 0.08 | 0.7469 +/- 0.0096 | 0.673 +/- 0.004 | -0.658 +/- 0.040 | 16.0 +/- 1.7 | 152.4 +/- 1.7 |
| snr10              | 1 (n=1) | val   | 10.06          | 0.7155            | 0.669           | -0.634           | 16.0         | 28.7          |
| snr15              | 1 (n=1) | val   | 10.05          | 0.7310            | 0.676           | -0.754           | 10.0         | 29.0          |
| snr20              | 1 (n=1) | val   | 9.86           | 0.7379            | 0.678           | -0.709           | 20.0         | 28.6          |
| snr30              | 1 (n=1) | val   | 9.73           | 0.7486            | 0.696           | -0.612           | 16.0         | 29.0          |
| snr5               | 1 (n=1) | val   | 10.82          | 0.6957            | 0.602           | -0.807           | 8.0          | 29.0          |
| w32_ep100          | 1 (n=1) | val   | 9.87           | 0.7469            | 0.687           | -0.590           | 17.0         | 74.3          |
| w64_lr1e-3         | 1 (n=1) | val   | 9.82           | 0.7611            | 0.680           | -0.757           | 15.0         | 66.7          |
| w64_lr3e-3         | 1 (n=1) | val   | 9.80           | 0.7632            | 0.676           | -0.702           | 15.0         | 67.2          |
| w96_lr1e-3         | 1 (n=1) | val   | 9.86           | 0.7481            | 0.678           | -0.734           | 14.0         | 112.8         |
| w96_lr3e-3         | 3       | val   | 9.89 +/- 0.09  | 0.7536 +/- 0.0141 | 0.679 +/- 0.007 | -0.666 +/- 0.088 | 12.0 +/- 2.6 | 115.7 +/- 5.1 |

## Statistical guardrail

Power analysis on the held-out test fold (n = 2164), fixed in ROADMAP.md before any experiment was run:

- 95% CI half-width on MAE: about +/- 0.4 years.
- Minimum detectable paired difference: 0.27 to 0.6 years.
- Sex AUC precision: about +/- 0.014.
- Enforced here: any MAE difference below 0.5 years is reported as within noise.
- Observed bootstrap CI half-widths in these runs: 0.320 to 0.383 years, measured, not assumed.

## Pairwise MAE comparisons

| comparison                            | mean MAE diff (a - b) | paired 95% CI    | verdict                                                     |
|---------------------------------------|-----------------------|------------------|-------------------------------------------------------------|
| archtest vs baseline                  | +0.099                | [-0.060, +0.253] | WITHIN NOISE: |+0.099| < 0.5 yrs, do not claim a difference |
| archtest vs deg_ad8232_good           | +0.052                | [-0.129, +0.238] | WITHIN NOISE: |+0.052| < 0.5 yrs, do not claim a difference |
| archtest vs deg_ad8232_poor           | -0.537                | [-0.733, -0.335] | archtest is better by 0.54 yrs                              |
| archtest vs deg_ad8232_typical        | -0.063                | [-0.223, +0.102] | WITHIN NOISE: |-0.063| < 0.5 yrs, do not claim a difference |
| archtest vs lp15                      | -0.119                | [-0.358, +0.098] | WITHIN NOISE: |-0.119| < 0.5 yrs, do not claim a difference |
| archtest vs lp25                      | +0.105                | [-0.091, +0.298] | WITHIN NOISE: |+0.105| < 0.5 yrs, do not claim a difference |
| archtest vs lp40                      | +0.129                | [-0.067, +0.320] | WITHIN NOISE: |+0.129| < 0.5 yrs, do not claim a difference |
| archtest vs resnet                    | -0.118                | [-0.255, +0.016] | WITHIN NOISE: |-0.118| < 0.5 yrs, do not claim a difference |
| archtest vs snr10                     | -0.149                | [-0.368, +0.064] | WITHIN NOISE: |-0.149| < 0.5 yrs, do not claim a difference |
| archtest vs snr15                     | -0.148                | [-0.331, +0.036] | WITHIN NOISE: |-0.148| < 0.5 yrs, do not claim a difference |
| archtest vs snr20                     | +0.042                | [-0.141, +0.221] | WITHIN NOISE: |+0.042| < 0.5 yrs, do not claim a difference |
| archtest vs snr30                     | +0.172                | [-0.008, +0.346] | WITHIN NOISE: |+0.172| < 0.5 yrs, do not claim a difference |
| archtest vs snr5                      | -0.918                | [-1.182, -0.657] | archtest is better by 0.92 yrs                              |
| archtest vs w32_ep100                 | +0.036                | [-0.137, +0.211] | WITHIN NOISE: |+0.036| < 0.5 yrs, do not claim a difference |
| archtest vs w64_lr1e-3                | +0.084                | [-0.096, +0.262] | WITHIN NOISE: |+0.084| < 0.5 yrs, do not claim a difference |
| archtest vs w64_lr3e-3                | +0.104                | [-0.067, +0.275] | WITHIN NOISE: |+0.104| < 0.5 yrs, do not claim a difference |
| archtest vs w96_lr1e-3                | +0.051                | [-0.160, +0.253] | WITHIN NOISE: |+0.051| < 0.5 yrs, do not claim a difference |
| archtest vs w96_lr3e-3                | +0.014                | [-0.122, +0.151] | WITHIN NOISE: |+0.014| < 0.5 yrs, do not claim a difference |
| baseline vs deg_ad8232_good           | -0.047                | [-0.180, +0.088] | WITHIN NOISE: |-0.047| < 0.5 yrs, do not claim a difference |
| baseline vs deg_ad8232_poor           | -0.637                | [-0.797, -0.467] | baseline is better by 0.64 yrs                              |
| baseline vs deg_ad8232_typical        | -0.163                | [-0.286, -0.043] | WITHIN NOISE: |-0.163| < 0.5 yrs, do not claim a difference |
| baseline vs lp15                      | -0.218                | [-0.440, -0.011] | WITHIN NOISE: |-0.218| < 0.5 yrs, do not claim a difference |
| baseline vs lp25                      | +0.006                | [-0.162, +0.178] | WITHIN NOISE: |+0.006| < 0.5 yrs, do not claim a difference |
| baseline vs lp40                      | +0.030                | [-0.155, +0.210] | WITHIN NOISE: |+0.030| < 0.5 yrs, do not claim a difference |
| baseline vs resnet                    | -0.217                | [-0.364, -0.070] | WITHIN NOISE: |-0.217| < 0.5 yrs, do not claim a difference |
| baseline vs snr10                     | -0.248                | [-0.437, -0.056] | WITHIN NOISE: |-0.248| < 0.5 yrs, do not claim a difference |
| baseline vs snr15                     | -0.247                | [-0.429, -0.065] | WITHIN NOISE: |-0.247| < 0.5 yrs, do not claim a difference |
| baseline vs snr20                     | -0.057                | [-0.227, +0.109] | WITHIN NOISE: |-0.057| < 0.5 yrs, do not claim a difference |
| baseline vs snr30                     | +0.073                | [-0.095, +0.234] | WITHIN NOISE: |+0.073| < 0.5 yrs, do not claim a difference |
| baseline vs snr5                      | -1.017                | [-1.254, -0.792] | baseline is better by 1.02 yrs                              |
| baseline vs w32_ep100                 | -0.063                | [-0.240, +0.107] | WITHIN NOISE: |-0.063| < 0.5 yrs, do not claim a difference |
| baseline vs w64_lr1e-3                | -0.015                | [-0.156, +0.126] | WITHIN NOISE: |-0.015| < 0.5 yrs, do not claim a difference |
| baseline vs w64_lr3e-3                | +0.005                | [-0.120, +0.126] | WITHIN NOISE: |+0.005| < 0.5 yrs, do not claim a difference |
| baseline vs w96_lr1e-3                | -0.048                | [-0.190, +0.090] | WITHIN NOISE: |-0.048| < 0.5 yrs, do not claim a difference |
| baseline vs w96_lr3e-3                | -0.085                | [-0.186, +0.018] | WITHIN NOISE: |-0.085| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs deg_ad8232_poor    | -0.590                | [-0.766, -0.418] | deg_ad8232_good is better by 0.59 yrs                       |
| deg_ad8232_good vs deg_ad8232_typical | -0.116                | [-0.242, +0.006] | WITHIN NOISE: |-0.116| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs lp15               | -0.171                | [-0.388, +0.036] | WITHIN NOISE: |-0.171| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs lp25               | +0.053                | [-0.131, +0.247] | WITHIN NOISE: |+0.053| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs lp40               | +0.077                | [-0.087, +0.239] | WITHIN NOISE: |+0.077| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs resnet             | -0.170                | [-0.327, -0.009] | WITHIN NOISE: |-0.170| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs snr10              | -0.201                | [-0.437, +0.024] | WITHIN NOISE: |-0.201| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs snr15              | -0.200                | [-0.399, -0.007] | WITHIN NOISE: |-0.200| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs snr20              | -0.010                | [-0.206, +0.190] | WITHIN NOISE: |-0.010| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs snr30              | +0.120                | [-0.029, +0.269] | WITHIN NOISE: |+0.120| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs snr5               | -0.970                | [-1.249, -0.708] | deg_ad8232_good is better by 0.97 yrs                       |
| deg_ad8232_good vs w32_ep100          | -0.016                | [-0.195, +0.161] | WITHIN NOISE: |-0.016| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs w64_lr1e-3         | +0.032                | [-0.142, +0.203] | WITHIN NOISE: |+0.032| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs w64_lr3e-3         | +0.052                | [-0.127, +0.226] | WITHIN NOISE: |+0.052| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs w96_lr1e-3         | -0.001                | [-0.183, +0.170] | WITHIN NOISE: |-0.001| < 0.5 yrs, do not claim a difference |
| deg_ad8232_good vs w96_lr3e-3         | -0.038                | [-0.183, +0.108] | WITHIN NOISE: |-0.038| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs deg_ad8232_typical | +0.474                | [+0.361, +0.585] | WITHIN NOISE: |+0.474| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs lp15               | +0.418                | [+0.171, +0.658] | WITHIN NOISE: |+0.418| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs lp25               | +0.643                | [+0.433, +0.859] | lp25 is better by 0.64 yrs                                  |
| deg_ad8232_poor vs lp40               | +0.667                | [+0.441, +0.888] | lp40 is better by 0.67 yrs                                  |
| deg_ad8232_poor vs resnet             | +0.420                | [+0.243, +0.604] | WITHIN NOISE: |+0.420| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs snr10              | +0.388                | [+0.189, +0.591] | WITHIN NOISE: |+0.388| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs snr15              | +0.389                | [+0.204, +0.577] | WITHIN NOISE: |+0.389| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs snr20              | +0.580                | [+0.381, +0.776] | snr20 is better by 0.58 yrs                                 |
| deg_ad8232_poor vs snr30              | +0.709                | [+0.499, +0.912] | snr30 is better by 0.71 yrs                                 |
| deg_ad8232_poor vs snr5               | -0.380                | [-0.574, -0.190] | WITHIN NOISE: |-0.380| < 0.5 yrs, do not claim a difference |
| deg_ad8232_poor vs w32_ep100          | +0.574                | [+0.368, +0.781] | w32_ep100 is better by 0.57 yrs                             |
| deg_ad8232_poor vs w64_lr1e-3         | +0.622                | [+0.455, +0.789] | w64_lr1e-3 is better by 0.62 yrs                            |
| deg_ad8232_poor vs w64_lr3e-3         | +0.641                | [+0.455, +0.809] | w64_lr3e-3 is better by 0.64 yrs                            |
| deg_ad8232_poor vs w96_lr1e-3         | +0.589                | [+0.409, +0.765] | w96_lr1e-3 is better by 0.59 yrs                            |
| deg_ad8232_poor vs w96_lr3e-3         | +0.552                | [+0.381, +0.708] | w96_lr3e-3 is better by 0.55 yrs                            |
| deg_ad8232_typical vs lp15            | -0.056                | [-0.274, +0.153] | WITHIN NOISE: |-0.056| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs lp25            | +0.169                | [-0.007, +0.358] | WITHIN NOISE: |+0.169| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs lp40            | +0.193                | [+0.012, +0.385] | WITHIN NOISE: |+0.193| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs resnet          | -0.054                | [-0.206, +0.105] | WITHIN NOISE: |-0.054| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs snr10           | -0.086                | [-0.281, +0.115] | WITHIN NOISE: |-0.086| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs snr15           | -0.085                | [-0.238, +0.074] | WITHIN NOISE: |-0.085| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs snr20           | +0.106                | [-0.075, +0.287] | WITHIN NOISE: |+0.106| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs snr30           | +0.235                | [+0.070, +0.412] | WITHIN NOISE: |+0.235| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs snr5            | -0.854                | [-1.089, -0.627] | deg_ad8232_typical is better by 0.85 yrs                    |
| deg_ad8232_typical vs w32_ep100       | +0.100                | [-0.070, +0.278] | WITHIN NOISE: |+0.100| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs w64_lr1e-3      | +0.148                | [+0.005, +0.298] | WITHIN NOISE: |+0.148| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs w64_lr3e-3      | +0.167                | [+0.019, +0.321] | WITHIN NOISE: |+0.167| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs w96_lr1e-3      | +0.115                | [-0.041, +0.277] | WITHIN NOISE: |+0.115| < 0.5 yrs, do not claim a difference |
| deg_ad8232_typical vs w96_lr3e-3      | +0.078                | [-0.037, +0.199] | WITHIN NOISE: |+0.078| < 0.5 yrs, do not claim a difference |
| lp15 vs lp25                          | +0.224                | [+0.060, +0.416] | WITHIN NOISE: |+0.224| < 0.5 yrs, do not claim a difference |
| lp15 vs lp40                          | +0.249                | [+0.042, +0.461] | WITHIN NOISE: |+0.249| < 0.5 yrs, do not claim a difference |
| lp15 vs resnet                        | +0.002                | [-0.186, +0.196] | WITHIN NOISE: |+0.002| < 0.5 yrs, do not claim a difference |
| lp15 vs snr10                         | -0.030                | [-0.288, +0.239] | WITHIN NOISE: |-0.030| < 0.5 yrs, do not claim a difference |
| lp15 vs snr15                         | -0.029                | [-0.266, +0.200] | WITHIN NOISE: |-0.029| < 0.5 yrs, do not claim a difference |
| lp15 vs snr20                         | +0.161                | [-0.049, +0.368] | WITHIN NOISE: |+0.161| < 0.5 yrs, do not claim a difference |
| lp15 vs snr30                         | +0.291                | [+0.080, +0.495] | WITHIN NOISE: |+0.291| < 0.5 yrs, do not claim a difference |
| lp15 vs snr5                          | -0.799                | [-1.123, -0.493] | lp15 is better by 0.80 yrs                                  |
| lp15 vs w32_ep100                     | +0.155                | [-0.065, +0.380] | WITHIN NOISE: |+0.155| < 0.5 yrs, do not claim a difference |
| lp15 vs w64_lr1e-3                    | +0.204                | [-0.009, +0.420] | WITHIN NOISE: |+0.204| < 0.5 yrs, do not claim a difference |
| lp15 vs w64_lr3e-3                    | +0.223                | [+0.012, +0.450] | WITHIN NOISE: |+0.223| < 0.5 yrs, do not claim a difference |
| lp15 vs w96_lr1e-3                    | +0.170                | [-0.084, +0.431] | WITHIN NOISE: |+0.170| < 0.5 yrs, do not claim a difference |
| lp15 vs w96_lr3e-3                    | +0.134                | [-0.060, +0.335] | WITHIN NOISE: |+0.134| < 0.5 yrs, do not claim a difference |
| lp25 vs lp40                          | +0.024                | [-0.165, +0.213] | WITHIN NOISE: |+0.024| < 0.5 yrs, do not claim a difference |
| lp25 vs resnet                        | -0.223                | [-0.388, -0.053] | WITHIN NOISE: |-0.223| < 0.5 yrs, do not claim a difference |
| lp25 vs snr10                         | -0.254                | [-0.489, -0.008] | WITHIN NOISE: |-0.254| < 0.5 yrs, do not claim a difference |
| lp25 vs snr15                         | -0.253                | [-0.447, -0.064] | WITHIN NOISE: |-0.253| < 0.5 yrs, do not claim a difference |
| lp25 vs snr20                         | -0.063                | [-0.236, +0.105] | WITHIN NOISE: |-0.063| < 0.5 yrs, do not claim a difference |
| lp25 vs snr30                         | +0.066                | [-0.129, +0.248] | WITHIN NOISE: |+0.066| < 0.5 yrs, do not claim a difference |
| lp25 vs snr5                          | -1.023                | [-1.313, -0.740] | lp25 is better by 1.02 yrs                                  |
| lp25 vs w32_ep100                     | -0.069                | [-0.268, +0.125] | WITHIN NOISE: |-0.069| < 0.5 yrs, do not claim a difference |
| lp25 vs w64_lr1e-3                    | -0.021                | [-0.204, +0.153] | WITHIN NOISE: |-0.021| < 0.5 yrs, do not claim a difference |
| lp25 vs w64_lr3e-3                    | -0.001                | [-0.195, +0.193] | WITHIN NOISE: |-0.001| < 0.5 yrs, do not claim a difference |
| lp25 vs w96_lr1e-3                    | -0.054                | [-0.280, +0.153] | WITHIN NOISE: |-0.054| < 0.5 yrs, do not claim a difference |
| lp25 vs w96_lr3e-3                    | -0.091                | [-0.253, +0.073] | WITHIN NOISE: |-0.091| < 0.5 yrs, do not claim a difference |
| lp40 vs resnet                        | -0.247                | [-0.406, -0.086] | WITHIN NOISE: |-0.247| < 0.5 yrs, do not claim a difference |
| lp40 vs snr10                         | -0.278                | [-0.507, -0.044] | WITHIN NOISE: |-0.278| < 0.5 yrs, do not claim a difference |
| lp40 vs snr15                         | -0.277                | [-0.469, -0.075] | WITHIN NOISE: |-0.277| < 0.5 yrs, do not claim a difference |
| lp40 vs snr20                         | -0.087                | [-0.291, +0.119] | WITHIN NOISE: |-0.087| < 0.5 yrs, do not claim a difference |
| lp40 vs snr30                         | +0.042                | [-0.073, +0.157] | WITHIN NOISE: |+0.042| < 0.5 yrs, do not claim a difference |
| lp40 vs snr5                          | -1.047                | [-1.360, -0.753] | lp40 is better by 1.05 yrs                                  |
| lp40 vs w32_ep100                     | -0.093                | [-0.267, +0.083] | WITHIN NOISE: |-0.093| < 0.5 yrs, do not claim a difference |
| lp40 vs w64_lr1e-3                    | -0.045                | [-0.244, +0.141] | WITHIN NOISE: |-0.045| < 0.5 yrs, do not claim a difference |
| lp40 vs w64_lr3e-3                    | -0.026                | [-0.233, +0.167] | WITHIN NOISE: |-0.026| < 0.5 yrs, do not claim a difference |
| lp40 vs w96_lr1e-3                    | -0.078                | [-0.320, +0.152] | WITHIN NOISE: |-0.078| < 0.5 yrs, do not claim a difference |
| lp40 vs w96_lr3e-3                    | -0.115                | [-0.278, +0.046] | WITHIN NOISE: |-0.115| < 0.5 yrs, do not claim a difference |
| resnet vs snr10                       | -0.031                | [-0.243, +0.184] | WITHIN NOISE: |-0.031| < 0.5 yrs, do not claim a difference |
| resnet vs snr15                       | -0.031                | [-0.212, +0.146] | WITHIN NOISE: |-0.031| < 0.5 yrs, do not claim a difference |
| resnet vs snr20                       | +0.160                | [-0.013, +0.332] | WITHIN NOISE: |+0.160| < 0.5 yrs, do not claim a difference |
| resnet vs snr30                       | +0.289                | [+0.134, +0.438] | WITHIN NOISE: |+0.289| < 0.5 yrs, do not claim a difference |
| resnet vs snr5                        | -0.800                | [-1.065, -0.544] | resnet is better by 0.80 yrs                                |
| resnet vs w32_ep100                   | +0.154                | [-0.024, +0.333] | WITHIN NOISE: |+0.154| < 0.5 yrs, do not claim a difference |
| resnet vs w64_lr1e-3                  | +0.202                | [+0.042, +0.358] | WITHIN NOISE: |+0.202| < 0.5 yrs, do not claim a difference |
| resnet vs w64_lr3e-3                  | +0.221                | [+0.061, +0.377] | WITHIN NOISE: |+0.221| < 0.5 yrs, do not claim a difference |
| resnet vs w96_lr1e-3                  | +0.169                | [-0.028, +0.375] | WITHIN NOISE: |+0.169| < 0.5 yrs, do not claim a difference |
| resnet vs w96_lr3e-3                  | +0.132                | [-0.001, +0.265] | WITHIN NOISE: |+0.132| < 0.5 yrs, do not claim a difference |
| snr10 vs snr15                        | +0.001                | [-0.215, +0.228] | WITHIN NOISE: |+0.001| < 0.5 yrs, do not claim a difference |
| snr10 vs snr20                        | +0.191                | [-0.034, +0.401] | WITHIN NOISE: |+0.191| < 0.5 yrs, do not claim a difference |
| snr10 vs snr30                        | +0.321                | [+0.096, +0.536] | WITHIN NOISE: |+0.321| < 0.5 yrs, do not claim a difference |
| snr10 vs snr5                         | -0.769                | [-1.006, -0.537] | snr10 is better by 0.77 yrs                                 |
| snr10 vs w32_ep100                    | +0.185                | [-0.042, +0.419] | WITHIN NOISE: |+0.185| < 0.5 yrs, do not claim a difference |
| snr10 vs w64_lr1e-3                   | +0.233                | [+0.020, +0.450] | WITHIN NOISE: |+0.233| < 0.5 yrs, do not claim a difference |
| snr10 vs w64_lr3e-3                   | +0.253                | [+0.050, +0.463] | WITHIN NOISE: |+0.253| < 0.5 yrs, do not claim a difference |
| snr10 vs w96_lr1e-3                   | +0.200                | [-0.028, +0.441] | WITHIN NOISE: |+0.200| < 0.5 yrs, do not claim a difference |
| snr10 vs w96_lr3e-3                   | +0.163                | [-0.020, +0.357] | WITHIN NOISE: |+0.163| < 0.5 yrs, do not claim a difference |
| snr15 vs snr20                        | +0.190                | [+0.014, +0.369] | WITHIN NOISE: |+0.190| < 0.5 yrs, do not claim a difference |
| snr15 vs snr30                        | +0.320                | [+0.132, +0.504] | WITHIN NOISE: |+0.320| < 0.5 yrs, do not claim a difference |
| snr15 vs snr5                         | -0.770                | [-1.029, -0.521] | snr15 is better by 0.77 yrs                                 |
| snr15 vs w32_ep100                    | +0.184                | [-0.003, +0.372] | WITHIN NOISE: |+0.184| < 0.5 yrs, do not claim a difference |
| snr15 vs w64_lr1e-3                   | +0.232                | [+0.081, +0.397] | WITHIN NOISE: |+0.232| < 0.5 yrs, do not claim a difference |
| snr15 vs w64_lr3e-3                   | +0.252                | [+0.055, +0.456] | WITHIN NOISE: |+0.252| < 0.5 yrs, do not claim a difference |
| snr15 vs w96_lr1e-3                   | +0.199                | [-0.013, +0.403] | WITHIN NOISE: |+0.199| < 0.5 yrs, do not claim a difference |
| snr15 vs w96_lr3e-3                   | +0.163                | [+0.002, +0.330] | WITHIN NOISE: |+0.163| < 0.5 yrs, do not claim a difference |
| snr20 vs snr30                        | +0.129                | [-0.058, +0.319] | WITHIN NOISE: |+0.129| < 0.5 yrs, do not claim a difference |
| snr20 vs snr5                         | -0.960                | [-1.199, -0.714] | snr20 is better by 0.96 yrs                                 |
| snr20 vs w32_ep100                    | -0.006                | [-0.207, +0.191] | WITHIN NOISE: |-0.006| < 0.5 yrs, do not claim a difference |
| snr20 vs w64_lr1e-3                   | +0.042                | [-0.129, +0.211] | WITHIN NOISE: |+0.042| < 0.5 yrs, do not claim a difference |
| snr20 vs w64_lr3e-3                   | +0.062                | [-0.120, +0.244] | WITHIN NOISE: |+0.062| < 0.5 yrs, do not claim a difference |
| snr20 vs w96_lr1e-3                   | +0.009                | [-0.197, +0.214] | WITHIN NOISE: |+0.009| < 0.5 yrs, do not claim a difference |
| snr20 vs w96_lr3e-3                   | -0.028                | [-0.182, +0.131] | WITHIN NOISE: |-0.028| < 0.5 yrs, do not claim a difference |
| snr30 vs snr5                         | -1.089                | [-1.385, -0.814] | snr30 is better by 1.09 yrs                                 |
| snr30 vs w32_ep100                    | -0.136                | [-0.302, +0.035] | WITHIN NOISE: |-0.136| < 0.5 yrs, do not claim a difference |
| snr30 vs w64_lr1e-3                   | -0.087                | [-0.272, +0.100] | WITHIN NOISE: |-0.087| < 0.5 yrs, do not claim a difference |
| snr30 vs w64_lr3e-3                   | -0.068                | [-0.258, +0.126] | WITHIN NOISE: |-0.068| < 0.5 yrs, do not claim a difference |
| snr30 vs w96_lr1e-3                   | -0.121                | [-0.343, +0.102] | WITHIN NOISE: |-0.121| < 0.5 yrs, do not claim a difference |
| snr30 vs w96_lr3e-3                   | -0.157                | [-0.298, -0.014] | WITHIN NOISE: |-0.157| < 0.5 yrs, do not claim a difference |
| snr5 vs w32_ep100                     | +0.954                | [+0.661, +1.254] | w32_ep100 is better by 0.95 yrs                             |
| snr5 vs w64_lr1e-3                    | +1.002                | [+0.800, +1.221] | w64_lr1e-3 is better by 1.00 yrs                            |
| snr5 vs w64_lr3e-3                    | +1.022                | [+0.802, +1.248] | w64_lr3e-3 is better by 1.02 yrs                            |
| snr5 vs w96_lr1e-3                    | +0.969                | [+0.723, +1.210] | w96_lr1e-3 is better by 0.97 yrs                            |
| snr5 vs w96_lr3e-3                    | +0.932                | [+0.716, +1.170] | w96_lr3e-3 is better by 0.93 yrs                            |
| w32_ep100 vs w64_lr1e-3               | +0.048                | [-0.143, +0.242] | WITHIN NOISE: |+0.048| < 0.5 yrs, do not claim a difference |
| w32_ep100 vs w64_lr3e-3               | +0.068                | [-0.131, +0.273] | WITHIN NOISE: |+0.068| < 0.5 yrs, do not claim a difference |
| w32_ep100 vs w96_lr1e-3               | +0.015                | [-0.182, +0.210] | WITHIN NOISE: |+0.015| < 0.5 yrs, do not claim a difference |
| w32_ep100 vs w96_lr3e-3               | -0.022                | [-0.178, +0.131] | WITHIN NOISE: |-0.022| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w64_lr3e-3              | +0.019                | [-0.112, +0.147] | WITHIN NOISE: |+0.019| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w96_lr1e-3              | -0.033                | [-0.212, +0.152] | WITHIN NOISE: |-0.033| < 0.5 yrs, do not claim a difference |
| w64_lr1e-3 vs w96_lr3e-3              | -0.070                | [-0.196, +0.062] | WITHIN NOISE: |-0.070| < 0.5 yrs, do not claim a difference |
| w64_lr3e-3 vs w96_lr1e-3              | -0.053                | [-0.232, +0.134] | WITHIN NOISE: |-0.053| < 0.5 yrs, do not claim a difference |
| w64_lr3e-3 vs w96_lr3e-3              | -0.089                | [-0.201, +0.023] | WITHIN NOISE: |-0.089| < 0.5 yrs, do not claim a difference |
| w96_lr1e-3 vs w96_lr3e-3              | -0.037                | [-0.213, +0.136] | WITHIN NOISE: |-0.037| < 0.5 yrs, do not claim a difference |

Rows marked split `val` are validation-fold numbers, not test. The test fold is touched once, at the end.

