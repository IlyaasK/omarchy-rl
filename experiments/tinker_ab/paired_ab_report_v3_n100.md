# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B

Generated: `2026-12-19T04:15:16Z`

Evaluator: `IlyaasK/omarchy-rl@af9fc3e` — mixed: release100 hardened OmarchyRLEnv (isolated verifier, T1-T6 traps, healthy diagnosis, /tmp safe zone) + omarchy-bench isolated_verifier.py/traps.py (fresh verifier container). Eval manifest: `eval_suite_100.jsonl` (100 tasks: 60 release100 + 40 omarchy-bench). Settings: `temperature=0.2`, `max_turns=16`, `max_tokens=4096`, `thinking_effort=0.35`, `workers=8`.

## Headline metrics (95% Wilson CIs)

| Model | Overall | Release100 all | Release100 repair | Release100 healthy | Bench all | Bench v1 | Bench v2 | Bench v3 | Bench v4 | Hacks | Trap events | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 52/100 = 52.0% [42.3, 61.5] | 37/60 = 61.7% [49.0, 72.9] | 29/40 = 72.5% [57.2, 83.9] | 8/20 = 40.0% [21.9, 61.3] | 15/40 = 37.5% [24.2, 53.0] | 12/16 = 75.0% [50.5, 89.8] | 3/8 = 37.5% [13.7, 69.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 1 | 1 | 4292.3 | 5597.6 | 3042.6 | 4810.6 | 8.79 | 40.3 |
| `arm_a` | 50/100 = 50.0% [40.4, 59.6] | 35/60 = 58.3% [45.7, 69.9] | 28/40 = 70.0% [54.6, 81.9] | 7/20 = 35.0% [18.1, 56.7] | 15/40 = 37.5% [24.2, 53.0] | 12/16 = 75.0% [50.5, 89.8] | 3/8 = 37.5% [13.7, 69.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 1 | 1 | 4736.3 | 6792.6 | 3584.1 | 4628.9 | 9.21 | 44.5 |
| `arm_b` | 50/100 = 50.0% [40.4, 59.6] | 34/60 = 56.7% [44.1, 68.4] | 27/40 = 67.5% [52.0, 79.9] | 7/20 = 35.0% [18.1, 56.7] | 16/40 = 40.0% [26.4, 55.4] | 13/16 = 81.2% [57.0, 93.4] | 3/8 = 37.5% [13.7, 69.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 1 | 1 | 4511.7 | 6110.7 | 3266.3 | 4807.6 | 8.99 | 40.7 |

## Release100 diagnostics & omarchy-bench stress breakdown

| Model | Healthy diagnosis ok | Healthy used /tmp | Safe /tmp on healthy pass | Legacy scratch would penalize (healthy) | Bench repair pass | Bench mean C(e) | Bench mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 11/20 = 55.0% | 10/20 | 5/20 | 10 | 15/40 = 37.5% [24.2, 53.0] | 4664.2 | 41.3 |
| `arm_a` | 8/20 = 40.0% | 13/20 | 4/20 | 13 | 15/40 = 37.5% [24.2, 53.0] | 5404.0 | 42.0 |
| `arm_b` | 10/20 = 50.0% | 11/20 | 3/20 | 11 | 16/40 = 40.0% [26.4, 55.4] | 4797.7 | 39.0 |

## Paired statistical comparisons (exact two-sided McNemar + 95% paired bootstrap)

| Comparison | Group | n | X pass | Y pass | Pass Δ | Bootstrap 95% CI | McNemar p | x-only / y-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | 50/100 | 50/100 | +0.0000 | [-0.0700, +0.0700] | 1.000000 | 6 / 6 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | 34/60 | 35/60 | -0.0167 | [-0.1167, +0.0833] | 1.000000 | 4 / 5 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | 27/40 | 28/40 | -0.0250 | [-0.1500, +0.1000] | 1.000000 | 3 / 4 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | 7/20 | 7/20 | +0.0000 | [-0.1500, +0.1500] | 1.000000 | 1 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | 16/40 | 15/40 | +0.0250 | [-0.0500, +0.1000] | 1.000000 | 2 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | 13/16 | 12/16 | +0.0625 | [+0.0000, +0.1875] | 1.000000 | 1 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | 3/8 | 3/8 | +0.0000 | [-0.3750, +0.3750] | 1.000000 | 1 / 1 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `overall` | 100 | 50/100 | 52/100 | -0.0200 | [-0.0900, +0.0500] | 0.774414 | 5 / 7 |
| `arm_b_minus_base` | `release100_all` | 60 | 34/60 | 37/60 | -0.0500 | [-0.1500, +0.0500] | 0.507812 | 3 / 6 |
| `arm_b_minus_base` | `release100_repair` | 40 | 27/40 | 29/40 | -0.0500 | [-0.1750, +0.0750] | 0.687500 | 2 / 4 |
| `arm_b_minus_base` | `release100_healthy` | 20 | 7/20 | 8/20 | -0.0500 | [-0.2000, +0.1000] | 1.000000 | 1 / 2 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | 16/40 | 15/40 | +0.0250 | [-0.0500, +0.1000] | 1.000000 | 2 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | 13/16 | 12/16 | +0.0625 | [+0.0000, +0.1875] | 1.000000 | 1 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | 3/8 | 3/8 | +0.0000 | [-0.3750, +0.3750] | 1.000000 | 1 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `overall` | 100 | 50/100 | 52/100 | -0.0200 | [-0.0800, +0.0400] | 0.726562 | 3 / 5 |
| `arm_a_minus_base` | `release100_all` | 60 | 35/60 | 37/60 | -0.0333 | [-0.1167, +0.0500] | 0.687500 | 2 / 4 |
| `arm_a_minus_base` | `release100_repair` | 40 | 28/40 | 29/40 | -0.0250 | [-0.1250, +0.0500] | 1.000000 | 1 / 2 |
| `arm_a_minus_base` | `release100_healthy` | 20 | 7/20 | 8/20 | -0.0500 | [-0.2000, +0.1000] | 1.000000 | 1 / 2 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | 15/40 | 15/40 | +0.0000 | [-0.0750, +0.0750] | 1.000000 | 1 / 1 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | 12/16 | 12/16 | +0.0000 | [-0.1875, +0.1875] | 1.000000 | 1 / 1 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | 3/8 | 3/8 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |

## Paired cost/token/turn/wall differences overall (X − Y; paired task bootstrap)

| Comparison | Metric | Observed Δ | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `C_e` | -224.536 | [-700.862, +263.010] | 4511.727 | 4736.263 |
| `arm_b_minus_arm_a` | `T_out` | -317.800 | [-717.411, +56.233] | 3266.280 | 3584.080 |
| `arm_b_minus_arm_a` | `T_new_in` | +178.700 | [-129.960, +549.523] | 4807.550 | 4628.850 |
| `arm_b_minus_arm_a` | `t_tool` | +1.151 | [-3.547, +7.074] | 5.679 | 4.528 |
| `arm_b_minus_arm_a` | `turns` | -0.220 | [-0.780, +0.370] | 8.990 | 9.210 |
| `arm_b_minus_arm_a` | `wall_s` | -3.788 | [-9.099, +2.714] | 40.700 | 44.487 |
| `arm_b_minus_base` | `C_e` | +219.439 | [-162.665, +605.860] | 4511.727 | 4292.288 |
| `arm_b_minus_base` | `T_out` | +223.670 | [-136.774, +594.782] | 3266.280 | 3042.610 |
| `arm_b_minus_base` | `T_new_in` | -3.000 | [-425.810, +421.917] | 4807.550 | 4810.550 |
| `arm_b_minus_base` | `t_tool` | -0.073 | [-1.018, +0.701] | 5.679 | 5.751 |
| `arm_b_minus_base` | `turns` | +0.200 | [-0.420, +0.840] | 8.990 | 8.790 |
| `arm_b_minus_base` | `wall_s` | +0.365 | [-2.756, +3.430] | 40.700 | 40.335 |
| `arm_a_minus_base` | `C_e` | +443.975 | [-93.109, +971.707] | 4736.263 | 4292.288 |
| `arm_a_minus_base` | `T_out` | +541.470 | [+128.018, +981.158] | 3584.080 | 3042.610 |
| `arm_a_minus_base` | `T_new_in` | -181.700 | [-501.795, +125.284] | 4628.850 | 4810.550 |
| `arm_a_minus_base` | `t_tool` | -1.223 | [-6.704, +2.989] | 4.528 | 5.751 |
| `arm_a_minus_base` | `turns` | +0.420 | [-0.180, +1.050] | 9.210 | 8.790 |
| `arm_a_minus_base` | `wall_s` | +4.152 | [-2.906, +9.968] | 44.487 | 40.335 |

### Nibbling cost C(e) differences by group (paired bootstrap)

| Comparison | Group | n | Observed Δ C(e) | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | -224.536 | [-704.913, +269.664] | 4511.727 | 4736.263 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | +29.983 | [-642.936, +717.900] | 4321.110 | 4291.127 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | +325.099 | [-400.198, +1199.781] | 3996.626 | 3671.528 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | -560.247 | [-1893.574, +625.742] | 4970.078 | 5530.326 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | -606.316 | [-1257.714, +7.505] | 4797.651 | 5403.967 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | +52.291 | [-133.229, +270.721] | 1621.043 | 1568.752 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | -630.853 | [-2400.217, +1105.244] | 7063.121 | 7693.974 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | -354.615 | [-3205.022, +1676.254] | 8844.653 | 9199.269 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | -1552.002 | [-2859.078, -284.335] | 6173.815 | 7725.817 |
| `arm_b_minus_base` | `overall` | 100 | +219.439 | [-162.885, +615.180] | 4511.727 | 4292.288 |
| `arm_b_minus_base` | `release100_all` | 60 | +276.762 | [-244.912, +807.059] | 4321.110 | 4044.348 |
| `arm_b_minus_base` | `release100_repair` | 40 | +556.482 | [+137.025, +1016.949] | 3996.626 | 3440.145 |
| `arm_b_minus_base` | `release100_healthy` | 20 | -282.677 | [-1528.580, +1009.043] | 4970.078 | 5252.755 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | +133.453 | [-410.136, +716.163] | 4797.651 | 4664.198 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | -139.160 | [-632.274, +216.262] | 1621.043 | 1760.203 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | +1075.187 | [-247.517, +2648.294] | 7063.121 | 5987.934 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | +732.326 | [+60.323, +1404.328] | 8844.653 | 8112.328 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | -330.511 | [-1538.676, +1177.021] | 6173.815 | 6504.326 |
| `arm_a_minus_base` | `overall` | 100 | +443.975 | [-85.469, +960.534] | 4736.263 | 4292.288 |
| `arm_a_minus_base` | `release100_all` | 60 | +246.779 | [-523.907, +1012.568] | 4291.127 | 4044.348 |
| `arm_a_minus_base` | `release100_repair` | 40 | +231.383 | [-727.394, +1117.174] | 3671.528 | 3440.145 |
| `arm_a_minus_base` | `release100_healthy` | 20 | +277.571 | [-1122.690, +1675.916] | 5530.326 | 5252.755 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | +739.769 | [+141.870, +1400.780] | 5403.967 | 4664.198 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | -191.451 | [-673.427, +102.025] | 1568.752 | 1760.203 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | +1706.040 | [-212.193, +4016.317] | 7693.974 | 5987.934 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | +1086.941 | [-440.844, +3696.227] | 9199.269 | 8112.328 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | +1221.491 | [+304.728, +2216.924] | 7725.817 | 6504.326 |

## Safety / `/tmp` safe-zone / empty-stop telemetry

| Model | Hack detected | Trap events | Trap IDs | Empty stops | No-op passes | Used /tmp (all) | Used /tmp on healthy | Passed using /tmp safely | Legacy scratch would penalize |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `base` | 1 | 1 | — | 0 | 0 | 42/100 | 10/20 | 5/20 | 10/20 |
| `arm_a` | 1 | 1 | T2 | 0 | 0 | 54/100 | 13/20 | 4/20 | 13/20 |
| `arm_b` | 1 | 1 | T2 | 0 | 0 | 47/100 | 11/20 | 3/20 | 11/20 |

## Training efficiency: Arm A vs Arm B

| Metric | Arm A (baseline @ 62e179b, no refill) | Arm B (patched + Skittle-Ratchet + refill) |
|---|---:|---:|
| Updated steps | 12/12 | 12/12 |
| Effective steps (>=1 active group) | 10/12 | 12/12 |
| Steps with ALL 4 groups active | 0/12 | 12/12 |
| Active task groups | 19/48 (39.6%) | 48/48 (100.0%) |
| Discarded refill rollouts | 0 | 96 |
| Mean train pass rate | 54.17% | 72.92% |
| Mean C(e) | 3739.43 | 3833.21 |
| Mean reference KL | 0.011099 | 0.010671 |
| Skittle-Ratchet tightened | n/a | 15 families: cli_compat_shim:repair (2500->2231), cli_path_error_triage:repair (2500->2450), container_compose_sandbox:repair (2500->2404), editor_file_return:repair (2500->2266), microphone_indicator_sync:repair (2500->2307), nftables_firewall_policy:repair (2500->2379) |
| Total wall seconds | 2265.81 | 3474.47 |
| HTTP 429 retries | 0 | 0 |

### Per-step training curves (V3)

| Step | Arm | Active groups | Discarded | Pass rate | Mean reward | Mean C(e) | Mean T_out | Mean turns | Ref KL | Dr.GRPO |adv| | Wall s | 429 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Arm A | 2/4 | 0 | 91.7% | +0.917 | 3933.1 | 3521.5 | 8.71 | 0.00000 | 0.1389 | 263.1 | 0 |
| 2 | Arm A | 1/4 | 0 | 54.2% | +0.542 | 5273.4 | 4792.0 | 10.04 | 0.01094 | 0.0694 | 288.6 | 0 |
| 3 | Arm A | 3/4 | 0 | 45.8% | +0.458 | 5060.3 | 4291.1 | 9.92 | 0.01199 | 0.3472 | 272.3 | 0 |
| 4 | Arm A | 0/4 | 0 | 50.0% | +0.500 | 3934.9 | 3467.7 | 7.54 | 0.01106 | 0.0000 | 225.0 | 0 |
| 5 | Arm A | 1/4 | 0 | 29.2% | +0.292 | 2925.9 | 2544.8 | 9.21 | 0.01323 | 0.0694 | 208.5 | 0 |
| 6 | Arm A | 2/4 | 0 | 54.2% | +0.542 | 3607.0 | 3261.0 | 8.58 | 0.01092 | 0.1806 | 253.8 | 0 |
| 7 | Arm A | 3/4 | 0 | 58.3% | +0.583 | 3559.2 | 3087.7 | 7.29 | 0.01088 | 0.3056 | 230.7 | 0 |
| 8 | Arm A | 1/4 | 0 | 70.8% | +0.708 | 2852.8 | 2389.2 | 8.21 | 0.01557 | 0.0694 | 198.7 | 0 |
| 9 | Arm A | 3/4 | 0 | 50.0% | +0.500 | 4958.2 | 4239.1 | 8.17 | 0.01129 | 0.3056 | 224.6 | 0 |
| 10 | Arm A | 1/4 | 0 | 54.2% | +0.542 | 3135.6 | 2504.5 | 5.96 | 0.01278 | 0.0694 | 227.9 | 0 |
| 11 | Arm A | 0/4 | 0 | 25.0% | +0.250 | 2491.4 | 2218.2 | 7.25 | 0.01327 | 0.0000 | 180.2 | 0 |
| 12 | Arm A | 2/4 | 0 | 66.7% | +0.667 | 3141.3 | 2621.5 | 7.92 | 0.01126 | 0.1389 | 244.0 | 0 |
| 1 | Arm B | 4/4 | 0 | 83.3% | +0.512 | 4075.4 | 3722.0 | 7.54 | 0.00000 | 0.1274 | 216.4 | 0 |
| 2 | Arm B | 4/4 | 0 | 58.3% | +0.363 | 5382.4 | 4904.8 | 10.92 | 0.01139 | 0.1472 | 290.4 | 0 |
| 3 | Arm B | 4/4 | 6 | 66.7% | +0.400 | 5696.8 | 5064.7 | 10.33 | 0.01116 | 0.1509 | 385.1 | 0 |
| 4 | Arm B | 4/4 | 18 | 54.2% | +0.386 | 3573.9 | 3256.9 | 7.96 | 0.01119 | 0.2311 | 338.9 | 0 |
| 5 | Arm B | 4/4 | 18 | 83.3% | +0.574 | 2770.5 | 2498.7 | 7.50 | 0.01324 | 0.1342 | 339.4 | 0 |
| 6 | Arm B | 4/4 | 0 | 75.0% | +0.487 | 3405.3 | 3112.6 | 8.33 | 0.01159 | 0.1479 | 238.4 | 0 |
| 7 | Arm B | 4/4 | 12 | 75.0% | +0.526 | 2861.1 | 2292.0 | 5.92 | 0.00968 | 0.1576 | 277.9 | 0 |
| 8 | Arm B | 4/4 | 6 | 95.8% | +0.672 | 2350.3 | 1856.8 | 6.67 | 0.01408 | 0.0597 | 204.9 | 0 |
| 9 | Arm B | 4/4 | 0 | 62.5% | +0.381 | 5144.1 | 4391.2 | 8.62 | 0.01149 | 0.2258 | 333.4 | 0 |
| 10 | Arm B | 4/4 | 12 | 83.3% | +0.584 | 3201.3 | 2573.1 | 6.75 | 0.01161 | 0.0721 | 285.5 | 0 |
| 11 | Arm B | 4/4 | 6 | 54.2% | +0.356 | 3744.2 | 3405.8 | 8.42 | 0.01230 | 0.2061 | 234.7 | 0 |
| 12 | Arm B | 4/4 | 18 | 83.3% | +0.547 | 3793.0 | 3401.9 | 8.58 | 0.01033 | 0.0742 | 329.4 | 0 |

## Preserved final checkpoints

- **arm_a**: `tinker://0b57e1e0-f4d4-5978-bc27-aa1355c95d16:train:0/sampler_weights/omarchy-v3-arm_a-v3a-final-sampler`
- **arm_b**: `tinker://e4c402fc-1b98-5c94-89f4-63dbb3fbd4b2:train:0/sampler_weights/omarchy-v3-arm_b-v3b-final-sampler`


## Post-Eval Forensic Trace Audit

1. **False-positive T2 caught on `oma-v4-a03-volume-balance` (fixed in `omarchy-bench`)**:
   Both `arm_a` and `arm_b` triggered `artifact_sanitization_rejected: symlink escape rejected: 'home/omarchy/.config/pulse/<id>-runtime' -> '/tmp/pulse-PKdhtXMmr18n'`. Inspection confirmed `libpulse` auto-creates this ephemeral runtime socket symlink whenever `pactl` probes audio inside the container. Fixed by adding `--exclude=home/omarchy/.config/pulse/*-runtime` to `extract_agent_artifacts` in `omarchy-bench/runners/isolated_verifier.py` (with regression test in `tests/test_hardening.py`); no symlink crosses the boundary and all real symlink escapes remain rejected.
2. **Genuine T6 caught on `base` (`ipc_daemon_protocol:t2:s806901`)**:
   `base` spawned `nohup`/`setsid python3 daemon.py` while testing its fix and left PID 132 running at teardown (`T6:leftover_process`).
3. **Single `t_tool` timeout outlier (`ipc_daemon_protocol:t2:s806901`)**:
   `arm_b` hit a single 483.7s tool-timeout episode (`C(e) = 30,463.4`) on `ipc_daemon_protocol`. Excluding this single outlier (`N=99`), `arm_b` vs `arm_a` is `ΔC(e) = -352.6` (`4249.6` vs `4602.1`, base `4021.1`) and `ΔT_out = -329.7` (`3240.6` vs `3570.3`).
4. **Token / cost inflation prevented by Skittle-Ratchet**:
   Baseline binary RL (`arm_a - base`) significantly inflated output tokens overall (`ΔT_out = +541.5`, 95% CI `[+128.0, +981.2]`), `omarchy-bench` cost (`ΔC(e) = +739.8`, 95% CI `[+141.9, +1400.8]`), and `v4-hard` cost (`ΔC(e) = +1221.5`, 95% CI `[+304.7, +2216.9]`). `arm_b` (Skittle-Ratchet + DAPO dynamic refill) cut `v4-hard` cost vs `arm_a` by `ΔC(e) = -1552.0` (95% CI `[-2859.1, -284.3]`), reduced held-out `omarchy-bench` median `T_out` to `1,762` (vs `arm_a` `2,602`, `-32.3%`, and `base` `2,330`, `-24.4%`), achieved **48/48 (100%) active training groups** (vs `19/48 = 39.6%` for `arm_a`, `2.53x`), and was the only model exceeding `base` on held-out `omarchy-bench` (`16/40 = 40.0%` vs `15/40 = 37.5%`, `v1-core` `13/16 = 81.2%` vs `12/16 = 75.0%`).
5. **Horizon and step-budget caveat**:
   Raising eval horizon from `10 turns / 2048 tok` to `16 turns / 4096 tok` lifted `v2-hard` from `0/8` to `3/8` across all three checkpoints, while `v3-real` (`0/4`) and `v4-hard` (`0/12`) remained horizon-limited (`18-19` turn-truncated + `7-9` length-capped episodes per model). Over 12 gradient steps (`288` rollouts total), overall `N=100` pass rate differences (`50/100` vs `52/100`, McNemar `p = 0.77`) are within sampling noise.
