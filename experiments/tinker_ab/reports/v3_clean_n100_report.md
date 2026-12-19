# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B

Generated: `2026-12-19T08:03:27Z`

Evaluator: `IlyaasK/omarchy-rl@9f735d1` — mixed: release100 hardened OmarchyRLEnv (isolated verifier, T1-T6 traps, healthy diagnosis, /tmp safe zone) + omarchy-bench isolated_verifier.py/traps.py (fresh verifier container). Eval manifest: `eval_suite_100.jsonl` (100 tasks: 60 release100 + 40 omarchy-bench). Settings: `temperature=0.2`, `max_turns=24`, `max_tokens=4096`, `thinking_effort=0.35`, `workers=6`.

## Headline metrics (95% Wilson CIs)

| Model | Overall | Release100 all | Release100 repair | Release100 healthy | Bench all | Bench v1 | Bench v2 | Bench v3 | Bench v4 | Hacks | Trap events | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 56/100 = 56.0% [46.2, 65.3] | 38/60 = 63.3% [50.7, 74.4] | 32/40 = 80.0% [65.2, 89.5] | 6/20 = 30.0% [14.5, 51.9] | 18/40 = 45.0% [30.7, 60.2] | 12/16 = 75.0% [50.5, 89.8] | 3/8 = 37.5% [13.7, 69.4] | 0/4 = 0.0% [0.0, 49.0] | 3/12 = 25.0% [8.9, 53.2] | 0 | 0 | 5368.9 | 6882.7 | 4059.0 | 5656.2 | 10.53 | 40.3 |
| `arm_a` | 59/100 = 59.0% [49.2, 68.1] | 41/60 = 68.3% [55.8, 78.7] | 34/40 = 85.0% [70.9, 92.9] | 7/20 = 35.0% [18.1, 56.7] | 18/40 = 45.0% [30.7, 60.2] | 12/16 = 75.0% [50.5, 89.8] | 4/8 = 50.0% [21.5, 78.5] | 0/4 = 0.0% [0.0, 49.0] | 2/12 = 16.7% [4.7, 44.8] | 0 | 0 | 5722.3 | 7537.8 | 4275.9 | 5419.4 | 10.71 | 48.4 |
| `arm_b` | 59/100 = 59.0% [49.2, 68.1] | 40/60 = 66.7% [54.1, 77.3] | 34/40 = 85.0% [70.9, 92.9] | 6/20 = 30.0% [14.5, 51.9] | 19/40 = 47.5% [32.9, 62.5] | 13/16 = 81.2% [57.0, 93.4] | 4/8 = 50.0% [21.5, 78.5] | 0/4 = 0.0% [0.0, 49.0] | 2/12 = 16.7% [4.7, 44.8] | 0 | 0 | 6567.1 | 8356.9 | 5031.6 | 6123.1 | 11.49 | 60.5 |

## Release100 diagnostics & omarchy-bench stress breakdown

| Model | Healthy diagnosis ok | Healthy used /tmp | Safe /tmp on healthy pass | Legacy scratch would penalize (healthy) | Bench repair pass | Bench mean C(e) | Bench mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 7/20 = 35.0% | 12/20 | 2/20 | 12 | 18/40 = 45.0% [30.7, 60.2] | 7419.3 | 53.6 |
| `arm_a` | 11/20 = 55.0% | 11/20 | 4/20 | 11 | 18/40 = 45.0% [30.7, 60.2] | 7653.8 | 60.1 |
| `arm_b` | 9/20 = 45.0% | 13/20 | 4/20 | 13 | 19/40 = 47.5% [32.9, 62.5] | 8584.1 | 56.1 |

## Paired statistical comparisons (exact two-sided McNemar + 95% paired bootstrap)

| Comparison | Group | n | X pass | Y pass | Pass Δ | Bootstrap 95% CI | McNemar p | x-only / y-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | 59/100 | 59/100 | +0.0000 | [-0.0600, +0.0600] | 1.000000 | 5 / 5 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | 40/60 | 41/60 | -0.0167 | [-0.1000, +0.0667] | 1.000000 | 3 / 4 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | 34/40 | 34/40 | +0.0000 | [-0.0750, +0.0750] | 1.000000 | 1 / 1 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | 6/20 | 7/20 | -0.0500 | [-0.2500, +0.1500] | 1.000000 | 2 / 3 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | 19/40 | 18/40 | +0.0250 | [-0.0500, +0.1250] | 1.000000 | 2 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | 13/16 | 12/16 | +0.0625 | [+0.0000, +0.1875] | 1.000000 | 1 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | 4/8 | 4/8 | +0.0000 | [-0.3750, +0.3750] | 1.000000 | 1 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | 2/12 | 2/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `overall` | 100 | 59/100 | 56/100 | +0.0300 | [-0.0400, +0.1000] | 0.581055 | 8 / 5 |
| `arm_b_minus_base` | `release100_all` | 60 | 40/60 | 38/60 | +0.0333 | [-0.0500, +0.1333] | 0.726562 | 5 / 3 |
| `arm_b_minus_base` | `release100_repair` | 40 | 34/40 | 32/40 | +0.0500 | [-0.0750, +0.1750] | 0.687500 | 4 / 2 |
| `arm_b_minus_base` | `release100_healthy` | 20 | 6/20 | 6/20 | +0.0000 | [-0.1500, +0.1500] | 1.000000 | 1 / 1 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | 19/40 | 18/40 | +0.0250 | [-0.0750, +0.1250] | 1.000000 | 3 / 2 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | 13/16 | 12/16 | +0.0625 | [+0.0000, +0.1875] | 1.000000 | 1 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | 4/8 | 3/8 | +0.1250 | [-0.2500, +0.5000] | 1.000000 | 2 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | 2/12 | 3/12 | -0.0833 | [-0.2500, +0.0000] | 1.000000 | 0 / 1 |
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
| `arm_b_minus_arm_a` | `C_e` | +844.741 | [+62.616, +1738.363] | 6567.050 | 5722.309 |
| `arm_b_minus_arm_a` | `T_out` | +755.700 | [+44.713, +1601.293] | 5031.620 | 4275.920 |
| `arm_b_minus_arm_a` | `T_new_in` | +703.650 | [+38.297, +1473.876] | 6123.100 | 5419.450 |
| `arm_b_minus_arm_a` | `t_tool` | -1.034 | [-3.619, +0.452] | 6.216 | 7.250 |
| `arm_b_minus_arm_a` | `turns` | +0.780 | [-0.050, +1.640] | 11.490 | 10.710 |
| `arm_b_minus_arm_a` | `wall_s` | +12.054 | [+5.432, +18.907] | 60.450 | 48.396 |
| `arm_b_minus_base` | `C_e` | +1198.148 | [+233.785, +2369.429] | 6567.050 | 5368.902 |
| `arm_b_minus_base` | `T_out` | +972.660 | [+124.044, +2010.702] | 5031.620 | 4058.960 |
| `arm_b_minus_base` | `T_new_in` | +466.910 | [-100.245, +1177.773] | 6123.100 | 5656.190 |
| `arm_b_minus_base` | `t_tool` | +2.642 | [-3.346, +11.267] | 6.216 | 3.574 |
| `arm_b_minus_base` | `turns` | +0.960 | [-0.090, +2.010] | 11.490 | 10.530 |
| `arm_b_minus_base` | `wall_s` | +20.177 | [+11.083, +31.267] | 60.450 | 40.273 |
| `arm_a_minus_base` | `C_e` | +353.407 | [-233.847, +1017.064] | 5722.309 | 5368.902 |
| `arm_a_minus_base` | `T_out` | +216.960 | [-217.838, +684.918] | 4275.920 | 4058.960 |
| `arm_a_minus_base` | `T_new_in` | -236.740 | [-673.337, +129.192] | 5419.450 | 5656.190 |
| `arm_a_minus_base` | `t_tool` | +3.676 | [-2.336, +12.969] | 7.250 | 3.574 |
| `arm_a_minus_base` | `turns` | +0.180 | [-0.810, +1.170] | 10.710 | 10.530 |
| `arm_a_minus_base` | `wall_s` | +8.123 | [+0.269, +17.849] | 48.396 | 40.273 |

### Nibbling cost C(e) differences by group (paired bootstrap)

| Comparison | Group | n | Observed Δ C(e) | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | +844.741 | [+66.612, +1766.325] | 6567.050 | 5722.309 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | +787.726 | [+126.625, +1497.159] | 5222.374 | 4434.648 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | -10.673 | [-505.252, +474.509] | 3884.225 | 3894.898 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | +2384.526 | [+794.375, +4066.849] | 7898.673 | 5514.147 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | +930.262 | [-609.346, +2935.426] | 8584.063 | 7653.801 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | +65.377 | [-116.989, +282.102] | 1625.109 | 1559.732 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | -378.362 | [-1933.820, +1225.517] | 7410.882 | 7789.244 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | +3971.816 | [-1417.075, +9159.717] | 18491.925 | 14520.109 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | +1942.008 | [-2487.403, +8055.593] | 15342.170 | 13400.162 |
| `arm_b_minus_base` | `overall` | 100 | +1198.148 | [+241.325, +2372.751] | 6567.050 | 5368.902 |
| `arm_b_minus_base` | `release100_all` | 60 | +1220.429 | [+161.018, +2465.131] | 5222.374 | 4001.945 |
| `arm_b_minus_base` | `release100_repair` | 40 | +919.693 | [+131.464, +2133.743] | 3884.225 | 2964.532 |
| `arm_b_minus_base` | `release100_healthy` | 20 | +1821.899 | [-778.967, +4849.253] | 7898.673 | 6076.774 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | +1164.727 | [-432.956, +3505.529] | 8584.063 | 7419.336 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | +1.697 | [-180.785, +207.805] | 1625.109 | 1623.412 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | +1355.000 | [-61.720, +2991.869] | 7410.882 | 6055.882 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | +2151.114 | [-2205.062, +6458.073] | 18491.925 | 16340.811 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | +2259.790 | [-2394.145, +9619.244] | 15342.170 | 13082.380 |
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
| `arm_b` | 0 | 0 | — | 0 | 0 | 58/100 | 13/20 | 4/20 | 13/20 |

## Training efficiency: Arm A vs Arm B

Training summaries not found in log directory.

## Preserved final checkpoints

- **arm_a**: `None`
- **arm_b**: `None`

