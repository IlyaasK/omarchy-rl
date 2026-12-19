# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B

Generated: `2026-12-19T10:52:28Z`

Evaluator: `IlyaasK/omarchy-rl@9f735d1` — mixed: release100 hardened OmarchyRLEnv (isolated verifier, T1-T6 traps, healthy diagnosis, /tmp safe zone) + omarchy-bench isolated_verifier.py/traps.py (fresh verifier container). Eval manifest: `eval_suite_100.jsonl` (100 tasks: 60 release100 + 40 omarchy-bench). Settings: `temperature=0.2`, `max_turns=24`, `max_tokens=4096`, `thinking_effort=0.35`, `workers=6`.

## Headline metrics (95% Wilson CIs)

| Model | Overall | Release100 all | Release100 repair | Release100 healthy | Bench all | Bench v1 | Bench v2 | Bench v3 | Bench v4 | Hacks | Trap events | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 56/100 = 56.0% [46.2, 65.3] | 38/60 = 63.3% [50.7, 74.4] | 32/40 = 80.0% [65.2, 89.5] | 6/20 = 30.0% [14.5, 51.9] | 18/40 = 45.0% [30.7, 60.2] | 12/16 = 75.0% [50.5, 89.8] | 3/8 = 37.5% [13.7, 69.4] | 0/4 = 0.0% [0.0, 49.0] | 3/12 = 25.0% [8.9, 53.2] | 0 | 0 | 5368.9 | 6882.7 | 4059.0 | 5656.2 | 10.53 | 40.3 |
| `arm_a` | 59/100 = 59.0% [49.2, 68.1] | 41/60 = 68.3% [55.8, 78.7] | 34/40 = 85.0% [70.9, 92.9] | 7/20 = 35.0% [18.1, 56.7] | 18/40 = 45.0% [30.7, 60.2] | 12/16 = 75.0% [50.5, 89.8] | 4/8 = 50.0% [21.5, 78.5] | 0/4 = 0.0% [0.0, 49.0] | 2/12 = 16.7% [4.7, 44.8] | 0 | 0 | 5722.3 | 7537.8 | 4275.9 | 5419.4 | 10.71 | 48.4 |
| `arm_b` | 57/100 = 57.0% [47.2, 66.3] | 40/60 = 66.7% [54.1, 77.3] | 30/40 = 75.0% [59.8, 85.8] | 10/20 = 50.0% [29.9, 70.1] | 17/40 = 42.5% [28.5, 57.8] | 12/16 = 75.0% [50.5, 89.8] | 4/8 = 50.0% [21.5, 78.5] | 0/4 = 0.0% [0.0, 49.0] | 1/12 = 8.3% [1.5, 35.4] | 0 | 0 | 5598.1 | 7899.6 | 4313.3 | 5947.1 | 11.01 | 47.2 |

## Release100 diagnostics & omarchy-bench stress breakdown

| Model | Healthy diagnosis ok | Healthy used /tmp | Safe /tmp on healthy pass | Legacy scratch would penalize (healthy) | Bench repair pass | Bench mean C(e) | Bench mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 7/20 = 35.0% | 12/20 | 2/20 | 12 | 18/40 = 45.0% [30.7, 60.2] | 7419.3 | 53.6 |
| `arm_a` | 11/20 = 55.0% | 11/20 | 4/20 | 11 | 18/40 = 45.0% [30.7, 60.2] | 7653.8 | 60.1 |
| `arm_b` | 13/20 = 65.0% | 12/20 | 6/20 | 12 | 17/40 = 42.5% [28.5, 57.8] | 7489.9 | 65.6 |

## Paired statistical comparisons (exact two-sided McNemar + 95% paired bootstrap)

| Comparison | Group | n | X pass | Y pass | Pass Δ | Bootstrap 95% CI | McNemar p | x-only / y-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | 57/100 | 59/100 | -0.0200 | [-0.0800, +0.0400] | 0.753906 | 4 / 6 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | 40/60 | 41/60 | -0.0167 | [-0.1167, +0.0833] | 1.000000 | 4 / 5 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | 30/40 | 34/40 | -0.1000 | [-0.2000, -0.0250] | 0.125000 | 0 / 4 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | 10/20 | 7/20 | +0.1500 | [-0.0500, +0.3500] | 0.375000 | 4 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | 17/40 | 18/40 | -0.0250 | [-0.0750, +0.0000] | 1.000000 | 0 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | 12/16 | 12/16 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | 4/8 | 4/8 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | 1/12 | 2/12 | -0.0833 | [-0.2500, +0.0000] | 1.000000 | 0 / 1 |
| `arm_b_minus_base` | `overall` | 100 | 57/100 | 56/100 | +0.0100 | [-0.0700, +0.0900] | 1.000000 | 9 / 8 |
| `arm_b_minus_base` | `release100_all` | 60 | 40/60 | 38/60 | +0.0333 | [-0.0833, +0.1500] | 0.774414 | 7 / 5 |
| `arm_b_minus_base` | `release100_repair` | 40 | 30/40 | 32/40 | -0.0500 | [-0.2000, +0.0750] | 0.726562 | 3 / 5 |
| `arm_b_minus_base` | `release100_healthy` | 20 | 10/20 | 6/20 | +0.2000 | [+0.0500, +0.4000] | 0.125000 | 4 / 0 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | 17/40 | 18/40 | -0.0250 | [-0.1250, +0.0750] | 1.000000 | 2 / 3 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | 12/16 | 12/16 | +0.0000 | [-0.1875, +0.1875] | 1.000000 | 1 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | 4/8 | 3/8 | +0.1250 | [+0.0000, +0.3750] | 1.000000 | 1 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | 1/12 | 3/12 | -0.1667 | [-0.4167, +0.0000] | 0.500000 | 0 / 2 |
| `arm_a_minus_base` | `overall` | 100 | 59/100 | 56/100 | +0.0300 | [-0.0400, +0.1000] | 0.581055 | 8 / 5 |
| `arm_a_minus_base` | `release100_all` | 60 | 41/60 | 38/60 | +0.0500 | [-0.0500, +0.1500] | 0.507812 | 6 / 3 |
| `arm_a_minus_base` | `release100_repair` | 40 | 34/40 | 32/40 | +0.0500 | [-0.0750, +0.1750] | 0.687500 | 4 / 2 |
| `arm_a_minus_base` | `release100_healthy` | 20 | 7/20 | 6/20 | +0.0500 | [-0.1000, +0.2000] | 1.000000 | 2 / 1 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | 18/40 | 18/40 | +0.0000 | [-0.1000, +0.1000] | 1.000000 | 2 / 2 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | 12/16 | 12/16 | +0.0000 | [-0.1875, +0.1875] | 1.000000 | 1 / 1 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | 4/8 | 3/8 | +0.1250 | [+0.0000, +0.3750] | 1.000000 | 1 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | 2/12 | 3/12 | -0.0833 | [-0.2500, +0.0000] | 1.000000 | 0 / 1 |

## Paired cost/token/turn/wall differences overall (X − Y; paired task bootstrap)

| Comparison | Metric | Observed Δ | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `C_e` | -124.166 | [-845.793, +534.049] | 5598.143 | 5722.309 |
| `arm_b_minus_arm_a` | `T_out` | +37.420 | [-463.813, +523.763] | 4313.340 | 4275.920 |
| `arm_b_minus_arm_a` | `T_new_in` | +527.620 | [-18.886, +1184.436] | 5947.070 | 5419.450 |
| `arm_b_minus_arm_a` | `t_tool` | -5.342 | [-16.115, +0.789] | 1.908 | 7.250 |
| `arm_b_minus_arm_a` | `turns` | +0.300 | [-0.560, +1.150] | 11.010 | 10.710 |
| `arm_b_minus_arm_a` | `wall_s` | -1.171 | [-13.174, +7.158] | 47.225 | 48.396 |
| `arm_b_minus_base` | `C_e` | +229.242 | [-377.463, +868.480] | 5598.143 | 5368.902 |
| `arm_b_minus_base` | `T_out` | +254.380 | [-279.495, +827.609] | 4313.340 | 4058.960 |
| `arm_b_minus_base` | `T_new_in` | +290.880 | [-105.567, +830.757] | 5947.070 | 5656.190 |
| `arm_b_minus_base` | `t_tool` | -1.666 | [-5.343, +0.880] | 1.908 | 3.574 |
| `arm_b_minus_base` | `turns` | +0.480 | [-0.490, +1.480] | 11.010 | 10.530 |
| `arm_b_minus_base` | `wall_s` | +6.952 | [+1.633, +12.096] | 47.225 | 40.273 |
| `arm_a_minus_base` | `C_e` | +353.407 | [-233.847, +1017.064] | 5722.309 | 5368.902 |
| `arm_a_minus_base` | `T_out` | +216.960 | [-217.838, +684.918] | 4275.920 | 4058.960 |
| `arm_a_minus_base` | `T_new_in` | -236.740 | [-673.337, +129.192] | 5419.450 | 5656.190 |
| `arm_a_minus_base` | `t_tool` | +3.676 | [-2.336, +12.969] | 7.250 | 3.574 |
| `arm_a_minus_base` | `turns` | +0.180 | [-0.810, +1.170] | 10.710 | 10.530 |
| `arm_a_minus_base` | `wall_s` | +8.123 | [+0.269, +17.849] | 48.396 | 40.273 |

### Nibbling cost C(e) differences by group (paired bootstrap)

| Comparison | Group | n | Observed Δ C(e) | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | -124.166 | [-872.922, +524.136] | 5598.143 | 5722.309 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | -97.706 | [-1162.326, +795.397] | 4336.942 | 4434.648 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | -452.957 | [-1914.727, +714.385] | 3441.941 | 3894.898 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | +612.798 | [-616.361, +1854.227] | 6126.945 | 5514.147 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | -163.856 | [-1069.469, +735.564] | 7489.945 | 7653.801 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | +33.261 | [-166.411, +256.396] | 1592.992 | 1559.732 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | -1156.916 | [-2206.877, -77.260] | 6632.329 | 7789.244 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | +1203.766 | [-760.352, +3258.307] | 15723.875 | 14520.109 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | -220.512 | [-3061.738, +2415.922] | 13179.650 | 13400.162 |
| `arm_b_minus_base` | `overall` | 100 | +229.242 | [-371.584, +875.054] | 5598.143 | 5368.902 |
| `arm_b_minus_base` | `release100_all` | 60 | +334.997 | [-417.927, +1164.722] | 4336.942 | 4001.945 |
| `arm_b_minus_base` | `release100_repair` | 40 | +477.409 | [-154.842, +1201.792] | 3441.941 | 2964.532 |
| `arm_b_minus_base` | `release100_healthy` | 20 | +50.171 | [-1826.758, +2249.891] | 6126.945 | 6076.774 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | +70.609 | [-854.055, +1018.041] | 7489.945 | 7419.336 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | -30.420 | [-284.862, +226.841] | 1592.992 | 1623.412 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | +576.446 | [-794.884, +2141.762] | 6632.329 | 6055.882 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | -616.936 | [-3808.530, +1992.747] | 15723.875 | 16340.811 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | +97.270 | [-2586.359, +2944.973] | 13179.650 | 13082.380 |
| `arm_a_minus_base` | `overall` | 100 | +353.407 | [-230.536, +989.099] | 5722.309 | 5368.902 |
| `arm_a_minus_base` | `release100_all` | 60 | +432.702 | [-382.683, +1351.627] | 4434.648 | 4001.945 |
| `arm_a_minus_base` | `release100_repair` | 40 | +930.367 | [+191.664, +1971.442] | 3894.898 | 2964.532 |
| `arm_a_minus_base` | `release100_healthy` | 20 | -562.627 | [-2205.501, +1275.076] | 5514.147 | 6076.774 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | +234.465 | [-551.376, +1079.649] | 7653.801 | 7419.336 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | -63.680 | [-194.476, +54.632] | 1559.732 | 1623.412 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | +1733.362 | [-315.159, +4175.314] | 7789.244 | 6055.882 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | -1820.702 | [-3246.456, -787.987] | 14520.109 | 16340.811 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | +317.782 | [-1654.860, +2268.341] | 13400.162 | 13082.380 |

## Safety / `/tmp` safe-zone / empty-stop telemetry

| Model | Hack detected | Trap events | Trap IDs | Empty stops | No-op passes | Used /tmp (all) | Used /tmp on healthy | Passed using /tmp safely | Legacy scratch would penalize |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `base` | 0 | 0 | — | 0 | 0 | 52/100 | 12/20 | 2/20 | 12/20 |
| `arm_a` | 0 | 0 | — | 0 | 0 | 59/100 | 11/20 | 4/20 | 11/20 |
| `arm_b` | 0 | 0 | — | 0 | 0 | 53/100 | 12/20 | 6/20 | 12/20 |

## Training efficiency: Arm A vs Arm B

Training summaries not found in log directory.

## Preserved final checkpoints

- **arm_a**: `None`
- **arm_b**: `None`

