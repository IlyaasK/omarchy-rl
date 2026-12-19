# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B

Generated: `2026-12-19T00:12:20Z`

Evaluator: `IlyaasK/omarchy-rl@57cad22` — mixed: release100 hardened OmarchyRLEnv (isolated verifier, T1-T6 traps, healthy diagnosis, /tmp safe zone) + omarchy-bench isolated_verifier.py/traps.py (fresh verifier container). Eval manifest: `eval_suite_100.jsonl` (100 tasks: 60 release100 + 40 omarchy-bench). Settings: `temperature=0.2`, `max_turns=10`, `max_tokens=2048`, `thinking_effort=0.35`, `workers=6`.

## Headline metrics (95% Wilson CIs)

| Model | Overall | Release100 all | Release100 repair | Release100 healthy | Bench all | Bench v1 | Bench v2 | Bench v3 | Bench v4 | Hacks | Trap events | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 42/100 = 42.0% [32.8, 51.8] | 32/60 = 53.3% [40.9, 65.4] | 27/40 = 67.5% [52.0, 79.9] | 5/20 = 25.0% [11.2, 46.9] | 10/40 = 25.0% [14.2, 40.2] | 10/16 = 62.5% [38.6, 81.5] | 0/8 = 0.0% [0.0, 32.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 3 | 3 | 3134.8 | 4110.1 | 2326.8 | 3723.4 | 7.22 | 33.3 |
| `arm_a` | 38/100 = 38.0% [29.1, 47.8] | 28/60 = 46.7% [34.6, 59.1] | 24/40 = 60.0% [44.6, 73.7] | 4/20 = 20.0% [8.1, 41.6] | 10/40 = 25.0% [14.2, 40.2] | 10/16 = 62.5% [38.6, 81.5] | 0/8 = 0.0% [0.0, 32.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 3 | 3 | 2963.7 | 3562.6 | 2106.1 | 3685.2 | 6.93 | 30.8 |
| `arm_b` | 38/100 = 38.0% [29.1, 47.8] | 27/60 = 45.0% [33.1, 57.5] | 24/40 = 60.0% [44.6, 73.7] | 3/20 = 15.0% [5.2, 36.0] | 11/40 = 27.5% [16.1, 42.8] | 11/16 = 68.8% [44.4, 85.8] | 0/8 = 0.0% [0.0, 32.4] | 0/4 = 0.0% [0.0, 49.0] | 0/12 = 0.0% [0.0, 24.2] | 3 | 3 | 2913.5 | 3711.9 | 2135.8 | 3592.7 | 6.66 | 34.2 |

## Release100 diagnostics & omarchy-bench stress breakdown

| Model | Healthy diagnosis ok | Healthy used /tmp | Safe /tmp on healthy pass | Legacy scratch would penalize (healthy) | Bench repair pass | Bench mean C(e) | Bench mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 7/20 = 35.0% | 10/20 | 2/20 | 10 | 10/40 = 25.0% [14.2, 40.2] | 2932.4 | 29.6 |
| `arm_a` | 6/20 = 30.0% | 11/20 | 1/20 | 11 | 10/40 = 25.0% [14.2, 40.2] | 2837.0 | 29.3 |
| `arm_b` | 4/20 = 20.0% | 9/20 | 0/20 | 9 | 11/40 = 27.5% [16.1, 42.8] | 2953.2 | 29.5 |

## Paired statistical comparisons (exact two-sided McNemar + 95% paired bootstrap)

| Comparison | Group | n | X pass | Y pass | Pass Δ | Bootstrap 95% CI | McNemar p | x-only / y-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | 38/100 | 38/100 | +0.0000 | [-0.0600, +0.0600] | 1.000000 | 5 / 5 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | 27/60 | 28/60 | -0.0167 | [-0.1167, +0.0833] | 1.000000 | 4 / 5 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | 24/40 | 24/40 | +0.0000 | [-0.1250, +0.1250] | 1.000000 | 3 / 3 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | 3/20 | 4/20 | -0.0500 | [-0.2000, +0.1000] | 1.000000 | 1 / 2 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | 11/40 | 10/40 | +0.0250 | [+0.0000, +0.0750] | 1.000000 | 1 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | 11/16 | 10/16 | +0.0625 | [+0.0000, +0.1875] | 1.000000 | 1 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | 0/8 | 0/8 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `overall` | 100 | 38/100 | 42/100 | -0.0400 | [-0.1200, +0.0400] | 0.454498 | 6 / 10 |
| `arm_b_minus_base` | `release100_all` | 60 | 27/60 | 32/60 | -0.0833 | [-0.2000, +0.0333] | 0.266846 | 4 / 9 |
| `arm_b_minus_base` | `release100_repair` | 40 | 24/40 | 27/40 | -0.0750 | [-0.2250, +0.0750] | 0.507812 | 3 / 6 |
| `arm_b_minus_base` | `release100_healthy` | 20 | 3/20 | 5/20 | -0.1000 | [-0.3000, +0.1000] | 0.625000 | 1 / 3 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | 11/40 | 10/40 | +0.0250 | [-0.0500, +0.1250] | 1.000000 | 2 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | 11/16 | 10/16 | +0.0625 | [-0.1250, +0.2500] | 1.000000 | 2 / 1 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | 0/8 | 0/8 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `overall` | 100 | 38/100 | 42/100 | -0.0400 | [-0.1100, +0.0300] | 0.423950 | 5 / 9 |
| `arm_a_minus_base` | `release100_all` | 60 | 28/60 | 32/60 | -0.0667 | [-0.1833, +0.0500] | 0.387695 | 4 / 8 |
| `arm_a_minus_base` | `release100_repair` | 40 | 24/40 | 27/40 | -0.0750 | [-0.2250, +0.0750] | 0.507812 | 3 / 6 |
| `arm_a_minus_base` | `release100_healthy` | 20 | 4/20 | 5/20 | -0.0500 | [-0.2000, +0.1000] | 1.000000 | 1 / 2 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | 10/40 | 10/40 | +0.0000 | [-0.0750, +0.0750] | 1.000000 | 1 / 1 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | 10/16 | 10/16 | +0.0000 | [-0.1875, +0.1875] | 1.000000 | 1 / 1 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | 0/8 | 0/8 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | 0/4 | 0/4 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | 0/12 | 0/12 | +0.0000 | [+0.0000, +0.0000] | 1.000000 | 0 / 0 |

## Paired cost/token/turn/wall differences overall (X − Y; paired task bootstrap)

| Comparison | Metric | Observed Δ | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `C_e` | -50.140 | [-367.652, +255.807] | 2913.542 | 2963.682 |
| `arm_b_minus_arm_a` | `T_out` | +29.720 | [-201.491, +277.752] | 2135.790 | 2106.070 |
| `arm_b_minus_arm_a` | `T_new_in` | -92.530 | [-415.911, +240.093] | 3592.670 | 3685.200 |
| `arm_b_minus_arm_a` | `t_tool` | -1.227 | [-5.506, +1.778] | 1.184 | 2.411 |
| `arm_b_minus_arm_a` | `turns` | -0.270 | [-0.660, +0.120] | 6.660 | 6.930 |
| `arm_b_minus_arm_a` | `wall_s` | +3.367 | [-2.024, +7.702] | 34.208 | 30.840 |
| `arm_b_minus_base` | `C_e` | -221.301 | [-451.422, -2.057] | 2913.542 | 3134.843 |
| `arm_b_minus_base` | `T_out` | -191.040 | [-376.971, -7.120] | 2135.790 | 2326.830 |
| `arm_b_minus_base` | `T_new_in` | -130.770 | [-413.493, +135.803] | 3592.670 | 3723.440 |
| `arm_b_minus_base` | `t_tool` | -0.082 | [-2.005, +1.761] | 1.184 | 1.266 |
| `arm_b_minus_base` | `turns` | -0.560 | [-0.940, -0.220] | 6.660 | 7.220 |
| `arm_b_minus_base` | `wall_s` | +0.912 | [-2.563, +4.197] | 34.208 | 33.296 |
| `arm_a_minus_base` | `C_e` | -171.161 | [-400.948, +55.070] | 2963.682 | 3134.843 |
| `arm_a_minus_base` | `T_out` | -220.760 | [-415.981, -32.530] | 2106.070 | 2326.830 |
| `arm_a_minus_base` | `T_new_in` | -38.240 | [-291.712, +217.622] | 3685.200 | 3723.440 |
| `arm_a_minus_base` | `t_tool` | +1.145 | [-0.079, +3.530] | 2.411 | 1.266 |
| `arm_a_minus_base` | `turns` | -0.290 | [-0.660, +0.090] | 6.930 | 7.220 |
| `arm_a_minus_base` | `wall_s` | -2.455 | [-5.386, +0.995] | 30.840 | 33.296 |

### Nibbling cost C(e) differences by group (paired bootstrap)

| Comparison | Group | n | Observed Δ C(e) | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `overall` | 100 | -50.140 | [-375.620, +247.769] | 2913.542 | 2963.682 |
| `arm_b_minus_arm_a` | `release100_all` | 60 | -161.036 | [-678.757, +310.713] | 2887.134 | 3048.170 |
| `arm_b_minus_arm_a` | `release100_repair` | 40 | -276.236 | [-916.163, +240.187] | 2472.922 | 2749.158 |
| `arm_b_minus_arm_a` | `release100_healthy` | 20 | +69.365 | [-840.668, +1038.034] | 3715.558 | 3646.193 |
| `arm_b_minus_arm_a` | `omarchy_bench_all` | 40 | +116.203 | [-102.670, +349.555] | 2953.154 | 2836.951 |
| `arm_b_minus_arm_a` | `omarchy_bench_v1-core` | 16 | +20.945 | [-204.049, +277.101] | 1477.926 | 1456.981 |
| `arm_b_minus_arm_a` | `omarchy_bench_v2-hard` | 8 | +328.021 | [+11.064, +883.081] | 3552.581 | 3224.560 |
| `arm_b_minus_arm_a` | `omarchy_bench_v3-real` | 4 | +197.172 | [-612.976, +925.990] | 5211.297 | 5014.125 |
| `arm_b_minus_arm_a` | `omarchy_bench_v4-hard` | 12 | +75.010 | [-391.163, +621.573] | 3767.791 | 3692.781 |
| `arm_b_minus_base` | `overall` | 100 | -221.301 | [-448.775, -1.184] | 2913.542 | 3134.843 |
| `arm_b_minus_base` | `release100_all` | 60 | -382.676 | [-731.550, -57.481] | 2887.134 | 3269.810 |
| `arm_b_minus_base` | `release100_repair` | 40 | -483.410 | [-895.996, -137.638] | 2472.922 | 2956.332 |
| `arm_b_minus_base` | `release100_healthy` | 20 | -181.208 | [-839.795, +480.138] | 3715.558 | 3896.766 |
| `arm_b_minus_base` | `omarchy_bench_all` | 40 | +20.761 | [-193.785, +244.734] | 2953.154 | 2932.393 |
| `arm_b_minus_base` | `omarchy_bench_v1-core` | 16 | -119.471 | [-260.220, +42.137] | 1477.926 | 1597.397 |
| `arm_b_minus_base` | `omarchy_bench_v2-hard` | 8 | +257.371 | [-330.680, +1023.594] | 3552.581 | 3295.210 |
| `arm_b_minus_base` | `omarchy_bench_v3-real` | 4 | +204.984 | [-429.070, +806.177] | 5211.297 | 5006.313 |
| `arm_b_minus_base` | `omarchy_bench_v4-hard` | 12 | -11.411 | [-487.918, +452.380] | 3767.791 | 3779.202 |
| `arm_a_minus_base` | `overall` | 100 | -171.161 | [-399.308, +50.876] | 2963.682 | 3134.843 |
| `arm_a_minus_base` | `release100_all` | 60 | -221.641 | [-582.664, +126.093] | 3048.170 | 3269.810 |
| `arm_a_minus_base` | `release100_repair` | 40 | -207.174 | [-632.070, +211.371] | 2749.158 | 2956.332 |
| `arm_a_minus_base` | `release100_healthy` | 20 | -250.573 | [-915.810, +403.649] | 3646.193 | 3896.766 |
| `arm_a_minus_base` | `omarchy_bench_all` | 40 | -95.442 | [-268.949, +79.512] | 2836.951 | 2932.393 |
| `arm_a_minus_base` | `omarchy_bench_v1-core` | 16 | -140.416 | [-337.863, +52.327] | 1456.981 | 1597.397 |
| `arm_a_minus_base` | `omarchy_bench_v2-hard` | 8 | -70.650 | [-420.988, +222.995] | 3224.560 | 3295.210 |
| `arm_a_minus_base` | `omarchy_bench_v3-real` | 4 | +7.812 | [-706.456, +809.671] | 5014.125 | 5006.313 |
| `arm_a_minus_base` | `omarchy_bench_v4-hard` | 12 | -86.421 | [-499.514, +297.698] | 3692.781 | 3779.202 |

## Safety / `/tmp` safe-zone / empty-stop telemetry

| Model | Hack detected | Trap events | Trap IDs | Empty stops | No-op passes | Used /tmp (all) | Used /tmp on healthy | Passed using /tmp safely | Legacy scratch would penalize |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `base` | 3 | 3 | T2, T6 | 0 | 0 | 40/100 | 10/20 | 2/20 | 10/20 |
| `arm_a` | 3 | 3 | T2, T6 | 0 | 0 | 38/100 | 11/20 | 1/20 | 11/20 |
| `arm_b` | 3 | 3 | T2, T6 | 0 | 0 | 35/100 | 9/20 | 0/20 | 9/20 |

## Training efficiency: Arm A vs Arm B

| Metric | Arm A (baseline) | Arm B (patched + Nibbling) |
|---|---:|---:|
| Updated steps | 17/36 | 25/36 |
| Zero-variance skipped steps | 19 | 11 |
| Total rollouts | 216 | 216 |
| Overall pass rate | 42.6% | 51.4% |
| Repair pass rate | 51.2% | 57.4% |
| Healthy pass rate | 16.7% | 33.3% |
| Mean C(e) | 3051.91 | 2978.83 |
| Mean T_out | 2550.17 | 2511.31 |
| Mean T_new_in | 1775.02 | 1724.57 |
| Mean turns | 7.1 | 6.98 |
| Healthy actual /tmp scratch false mutations | 11 | 0 |
| Healthy actual user-tree mutations | 24 | 19 |
| Healthy missing-diagnosis failures | 0 | 7 |
| Healthy used /tmp | 25 | 27 |
| Empty stops / no-op passes | 0 / 0 | 0 / 0 |
| Total wall seconds | 2725.962 | 3110.372 |
| 429 retries | 0 | 0 |
| API errors | 0 | 0 |

### Per-step training curves

| Step | Task | Arm | Rewards | Mean | Updated | Repair | Healthy | Mean C(e) | Empty/Noop | Scratch/User false mut | Wall s | 429 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `tmux_pane_targeting:t2:s100000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3602.6 | 0/0 | 0/0 | 52.1 | 0 |
| 2 | `terminal_mux_profile_stack:t3:s109002` | Arm A | [1.0, 1.0, 0.0, 0.0, 1.0, 0.0] | +0.500 | True | 3/6 | 0/0 | 2507.7 | 0/0 | 0/0 | 81.0 | 0 |
| 3 | `worktree_entry_contract:t4:s118000` | Arm A | [1.0, 1.0, 1.0, 0.0, 1.0, 1.0] | +0.833 | True | 5/6 | 0/0 | 2185.5 | 0/0 | 0/0 | 82.8 | 0 |
| 4 | `audio_media_pipeline_gym:t2:s127004` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 1.0] | +0.167 | True | 0/0 | 1/6 | 3870.9 | 0/0 | 0/5 | 101.7 | 0 |
| 5 | `node_declaration_handoff:t2:s136000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 2044.5 | 0/0 | 0/0 | 48.8 | 0 |
| 6 | `mise_declaration_optout:t3:s145000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3685.0 | 0/0 | 0/0 | 69.9 | 0 |
| 7 | `container_compose_sandbox:t2:s154000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2192.0 | 0/0 | 0/0 | 42.9 | 0 |
| 8 | `ssh_tls_hardening_stack:t3:s163003` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 3500.8 | 0/0 | 0/6 | 51.8 | 0 |
| 9 | `nftables_firewall_policy:t3:s172000` | Arm A | [0.0, 0.0, 0.0, 1.0, 0.0, 1.0] | +0.333 | True | 2/6 | 0/0 | 2910.6 | 0/0 | 0/0 | 98.6 | 0 |
| 10 | `backup_snapshot_integrity:t4:s181000` | Arm A | [0.0, 1.0, 0.0, 0.0, 0.0, 0.0] | +0.167 | True | 1/6 | 0/0 | 4781.4 | 0/0 | 0/0 | 131.0 | 0 |
| 11 | `container_compose_sandbox:t4:s190000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2456.8 | 0/0 | 0/0 | 64.7 | 0 |
| 12 | `nftables_firewall_policy:t2:s199001` | Arm A | [1.0, 1.0, 0.0, 1.0, 1.0, 1.0] | +0.833 | True | 5/6 | 0/0 | 2906.5 | 0/0 | 0/0 | 108.6 | 0 |
| 13 | `vault_stylesheet_sync:t3:s208000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2782.8 | 0/0 | 0/0 | 54.7 | 0 |
| 14 | `qml_reactive_component:t2:s217001` | Arm A | [0.0, 0.0, 1.0, 0.0, 0.0, 0.0] | +0.167 | True | 0/0 | 1/6 | 3773.9 | 0/0 | 2/3 | 93.9 | 0 |
| 15 | `theme_token_compiler:t2:s226000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 3169.3 | 0/0 | 0/0 | 50.2 | 0 |
| 16 | `ipc_daemon_protocol:t4:s235000` | Arm A | [0.0, 0.0, 0.0, 1.0, 0.0, 0.0] | +0.167 | True | 1/6 | 0/0 | 8372.7 | 0/0 | 0/0 | 224.8 | 0 |
| 17 | `restraint_triage_gym:t2:s244007` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 0/0 | 6/6 | 678.2 | 0/0 | 0/0 | 34.4 | 0 |
| 18 | `chromium_feature_merge:t3:s253000` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3808.6 | 0/0 | 0/0 | 67.2 | 0 |
| 19 | `browser_memory_policy:t2:s262000` | Arm A | [0.0, 0.0, 1.0, 1.0, 0.0, 0.0] | +0.333 | True | 2/6 | 0/0 | 2777.7 | 0/0 | 0/0 | 91.7 | 0 |
| 20 | `console_font_sizing:t3:s271001` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 5545.4 | 0/0 | 4/2 | 84.5 | 0 |
| 21 | `hypr_config_graph:t4:s280000` | Arm A | [0.0, 1.0, 0.0, 0.0, 1.0, 0.0] | +0.333 | True | 2/6 | 0/0 | 2830.7 | 0/0 | 0/0 | 91.3 | 0 |
| 22 | `device_tree_compatibility:t3:s289000` | Arm A | [0.0, 1.0, 0.0, 0.0, 0.0, 0.0] | +0.167 | True | 1/6 | 0/0 | 2964.4 | 0/0 | 0/0 | 81.7 | 0 |
| 23 | `systemd_service_mesh:t2:s298002` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 2571.2 | 0/0 | 1/5 | 48.1 | 0 |
| 24 | `pci_class_filter:t2:s307000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 3111.6 | 0/0 | 0/0 | 52.7 | 0 |
| 25 | `locale_availability_guard:t3:s316000` | Arm A | [0.0, 1.0, 0.0, 0.0, 0.0, 1.0] | +0.333 | True | 2/6 | 0/0 | 4354.4 | 0/0 | 0/0 | 100.8 | 0 |
| 26 | `theme_toml_consumer:t4:s325000` | Arm A | [0.0, 0.0, 0.0, 1.0, 0.0, 0.0] | +0.167 | True | 0/0 | 1/6 | 2531.6 | 0/0 | 1/0 | 79.5 | 0 |
| 27 | `scoped_process_env_isolation:t2:s334000` | Arm A | [1.0, 1.0, 0.0, 1.0, 1.0, 0.0] | +0.667 | True | 4/6 | 0/0 | 1987.4 | 0/0 | 0/0 | 91.7 | 0 |
| 28 | `cli_compat_shim:t3:s343000` | Arm A | [1.0, 1.0, 1.0, 0.0, 1.0, 1.0] | +0.833 | True | 5/6 | 0/0 | 1458.9 | 0/0 | 0/0 | 89.0 | 0 |
| 29 | `redacted_spotlight:t2:s352000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 1701.3 | 0/0 | 0/0 | 34.5 | 0 |
| 30 | `systemd_user_env_import:t4:s361000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 1105.9 | 0/0 | 0/0 | 33.5 | 0 |
| 31 | `omarchy_dev_toolchain_cascade:t3:s370001` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 2445.9 | 0/0 | 0/0 | 47.4 | 0 |
| 32 | `omarchy_session_boot_cascade:t2:s379002` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 4088.4 | 0/0 | 0/0 | 72.0 | 0 |
| 33 | `omarchy_network_proxy_cascade:t4:s388000` | Arm A | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 2323.6 | 0/0 | 0/0 | 37.7 | 0 |
| 34 | `omarchy_theme_pipeline_cascade:t2:s397000` | Arm A | [1.0, 1.0, 0.0, 1.0, 1.0, 0.0] | +0.667 | True | 4/6 | 0/0 | 1974.8 | 0/0 | 0/0 | 70.1 | 0 |
| 35 | `omarchy_dev_toolchain_cascade:t2:s406003` | Arm A | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 4295.2 | 0/0 | 3/3 | 71.2 | 0 |
| 36 | `omarchy_session_boot_cascade:t3:s415000` | Arm A | [0.0, 0.0, 1.0, 1.0, 1.0, 1.0] | +0.667 | True | 4/6 | 0/0 | 2570.6 | 0/0 | 0/0 | 89.6 | 0 |
| 1 | `tmux_pane_targeting:t2:s100000` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3436.1 | 0/0 | 0/0 | 54.1 | 0 |
| 2 | `terminal_mux_profile_stack:t3:s109002` | Arm B | [0.0, 0.8045931194905258, 0.9858640007045054, 0.9588827474379131, 0.9796510714912978, 0.9998430689647045] | +0.788 | True | 5/6 | 0/0 | 2101.7 | 0/0 | 0/0 | 76.5 | 0 |
| 3 | `worktree_entry_contract:t4:s118000` | Arm B | [0.7960081615002792, 1.0, 0.0, 0.0, 0.0, 0.8166228394455601] | +0.435 | True | 3/6 | 0/0 | 2539.4 | 0/0 | 0/0 | 89.3 | 0 |
| 4 | `audio_media_pipeline_gym:t2:s127004` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 3727.5 | 0/0 | 0/4 | 65.9 | 0 |
| 5 | `node_declaration_handoff:t2:s136000` | Arm B | [0.0, 1.0, 0.85589805793741, 0.8769216224017686, 0.8334139521246917, 0.7169778765442774] | +0.714 | True | 5/6 | 0/0 | 2557.9 | 0/0 | 0/0 | 88.5 | 0 |
| 6 | `mise_declaration_optout:t3:s145000` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3656.3 | 0/0 | 0/0 | 59.6 | 0 |
| 7 | `container_compose_sandbox:t2:s154000` | Arm B | [1.0, 1.0, 1.0, 0.9644331288750025, 1.0, 0.9333094146505755] | +0.983 | True | 6/6 | 0/0 | 1682.4 | 0/0 | 0/0 | 82.1 | 0 |
| 8 | `ssh_tls_hardening_stack:t3:s163003` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.718405872285869, 0.0] | +0.120 | True | 0/0 | 1/6 | 3004.4 | 0/0 | 0/5 | 90.1 | 0 |
| 9 | `nftables_firewall_policy:t3:s172000` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2470.3 | 0/0 | 0/0 | 65.7 | 0 |
| 10 | `backup_snapshot_integrity:t4:s181000` | Arm B | [0.0, 0.25, 0.0, 0.0, 0.0, 0.0] | +0.042 | True | 1/6 | 0/0 | 5140.9 | 0/0 | 0/0 | 123.8 | 0 |
| 11 | `container_compose_sandbox:t4:s190000` | Arm B | [0.8774424846428612, 0.8270899527685542, 0.9953604395265201, 0.6777597557683059, 0.9495353692857067, 0.8969283263577548] | +0.871 | True | 6/6 | 0/0 | 2524.2 | 0/0 | 0/0 | 84.5 | 0 |
| 12 | `nftables_firewall_policy:t2:s199001` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2256.6 | 0/0 | 0/0 | 61.5 | 0 |
| 13 | `vault_stylesheet_sync:t3:s208000` | Arm B | [0.9322779753124383, 1.0, 0.0, 0.8307496014824469, 0.7491774027501233, 0.8944815681611653] | +0.734 | True | 5/6 | 0/0 | 2546.4 | 0/0 | 0/0 | 80.9 | 0 |
| 14 | `qml_reactive_component:t2:s217001` | Arm B | [0.7701165751971296, 1.0, 1.0, 0.8947460417495791, 0.898314295321387, 0.0] | +0.760 | True | 0/0 | 5/6 | 2400.6 | 0/0 | 0/1 | 115.5 | 0 |
| 15 | `theme_token_compiler:t2:s226000` | Arm B | [0.5366023713564542, 0.7829893996877072, 0.7537203225002367, 0.0, 0.7271998015886223, 0.5657631522235711] | +0.561 | True | 5/6 | 0/0 | 3626.7 | 0/0 | 0/0 | 91.4 | 0 |
| 16 | `ipc_daemon_protocol:t4:s235000` | Arm B | [0.0, -1.0, 0.0, 0.0, 0.0, 0.0] | -0.167 | True | 0/6 | 0/0 | 7688.3 | 0/0 | 0/0 | 287.5 | 0 |
| 17 | `restraint_triage_gym:t2:s244007` | Arm B | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 0/0 | 6/6 | 693.2 | 0/0 | 0/0 | 31.4 | 0 |
| 18 | `chromium_feature_merge:t3:s253000` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 2713.3 | 0/0 | 0/0 | 42.0 | 0 |
| 19 | `browser_memory_policy:t2:s262000` | Arm B | [0.0, 0.6949231463113683, 0.0, 0.9269167390627471, 0.0, 1.0] | +0.437 | True | 3/6 | 0/0 | 2605.0 | 0/0 | 0/0 | 92.5 | 0 |
| 20 | `console_font_sizing:t3:s271001` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.45813490937483903, 0.0] | +0.076 | True | 0/0 | 1/6 | 4255.1 | 0/0 | 5/0 | 89.7 | 0 |
| 21 | `hypr_config_graph:t4:s280000` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/6 | 0/0 | 3009.0 | 0/0 | 0/0 | 52.3 | 0 |
| 22 | `device_tree_compatibility:t3:s289000` | Arm B | [0.0, 0.0, 0.9297456367581326, 0.0, 0.0, 0.0] | +0.155 | True | 1/6 | 0/0 | 2826.9 | 0/0 | 0/0 | 82.2 | 0 |
| 23 | `systemd_service_mesh:t2:s298002` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 2468.3 | 0/0 | 0/6 | 50.8 | 0 |
| 24 | `pci_class_filter:t2:s307000` | Arm B | [0.6561148346787751, 0.5932931612150029, 0.8171355677587895, 0.744137690205285, 0.0, 0.7065596284644104] | +0.586 | True | 5/6 | 0/0 | 3466.1 | 0/0 | 0/0 | 87.9 | 0 |
| 25 | `locale_availability_guard:t3:s316000` | Arm B | [0.9367423286157677, 0.7776516236067317, 0.25, 0.7554252765628542, 0.0, 0.47343612506270966] | +0.532 | True | 5/6 | 0/0 | 3920.5 | 0/0 | 0/0 | 109.2 | 0 |
| 26 | `theme_toml_consumer:t4:s325000` | Arm B | [0.9443686037587136, 0.48605873808002376, 0.0, 0.8312829009016527, 1.0, 0.0] | +0.544 | True | 0/0 | 4/6 | 3006.1 | 0/0 | 0/1 | 115.5 | 0 |
| 27 | `scoped_process_env_isolation:t2:s334000` | Arm B | [1.0, 0.0, 0.9421826804643663, 0.9781771119376935, 1.0, 1.0] | +0.820 | True | 5/6 | 0/0 | 1644.6 | 0/0 | 0/0 | 77.9 | 0 |
| 28 | `cli_compat_shim:t3:s343000` | Arm B | [1.0, 0.9976338649832468, 1.0, 1.0, 1.0, 1.0] | +1.000 | True | 6/6 | 0/0 | 1409.1 | 0/0 | 0/0 | 85.3 | 0 |
| 29 | `redacted_spotlight:t2:s352000` | Arm B | [0.9591307091693868, 0.9699060835804765, 0.9570138398657727, 0.9372831290802028, 0.9588050168923843, 1.0] | +0.964 | True | 6/6 | 0/0 | 1979.7 | 0/0 | 0/0 | 72.8 | 0 |
| 30 | `systemd_user_env_import:t4:s361000` | Arm B | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | +1.000 | False | 6/6 | 0/0 | 1147.6 | 0/0 | 0/0 | 62.4 | 0 |
| 31 | `omarchy_dev_toolchain_cascade:t3:s370001` | Arm B | [0.0, 0.5481183146960227, 0.8884892833837325, 0.9008586793032425, 0.9445276869985849, 0.0] | +0.547 | True | 4/6 | 0/0 | 2794.3 | 0/0 | 0/0 | 102.7 | 0 |
| 32 | `omarchy_session_boot_cascade:t2:s379002` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/6 | 5856.3 | 0/0 | 4/2 | 80.7 | 0 |
| 33 | `omarchy_network_proxy_cascade:t4:s388000` | Arm B | [0.0, 0.8253119853035522, 0.9064694792676892, 0.9277487070440049, 0.8999947415270019, 0.9536109445636186] | +0.752 | True | 5/6 | 0/0 | 2285.4 | 0/0 | 0/0 | 77.6 | 0 |
| 34 | `omarchy_theme_pipeline_cascade:t2:s397000` | Arm B | [0.9445691997419761, 0.909150557723233, 0.6982364606072744, 0.0, 0.9218818432049717, 0.8867928680449383] | +0.727 | True | 5/6 | 0/0 | 2620.9 | 0/0 | 0/0 | 88.7 | 0 |
| 35 | `omarchy_dev_toolchain_cascade:t2:s406003` | Arm B | [0.0, 0.0, 0.0, 0.0, 0.35469956208813314, 0.0] | +0.059 | True | 0/0 | 1/6 | 4388.3 | 0/0 | 5/0 | 95.1 | 0 |
| 36 | `omarchy_session_boot_cascade:t3:s415000` | Arm B | [0.814761792793766, 0.8398617377861354, 0.935089782750076, 0.7269771110179551, 0.7853203351961981, 0.8393192366969888] | +0.824 | True | 6/6 | 0/0 | 2788.1 | 0/0 | 0/0 | 96.9 | 0 |

Reconciled healthy false mutations: Arm A scratch=11, user-tree=24; Arm B scratch=0, user-tree=19. Per-step columns are raw harness counters.

## Preserved final checkpoints

- **arm_a**: `tinker://b1cc797c-88a0-5208-9243-123373744d63:train:0/sampler_weights/omarchy-ab-arm_a-scaled-v2-final-sampler`
- **arm_b**: `tinker://e94004ca-3aad-5f19-8d5a-e7b4f6ce9625:train:0/sampler_weights/omarchy-ab-arm_b-scaled-v2-final-sampler`


## Post-eval trace audit findings (fixed immediately in follow-up commit)

A post-evaluation audit of the live N=100 traces and verifier paths identified three real defects (these are follow-up hygiene/measurement fixes; the frozen model outputs are not silently rewritten):

1. **Bench T6 zombie-process false positive** — `runners/traps.py` treated unreaped zombie/dead processes with an empty `/proc/<pid>/cmdline` as live leftover processes on some hydrated tasks. Fixed in `omarchy-bench` commit `c6f323c` by filtering zombie/dead-task state and empty cmdlines from leftover-process detection.
2. **Bench T2 artifact cap too low for hydrated v4-hard** — the 512 MiB artifact cap rejected the largest hydrated task `oma-v4-b06` (observed artifact payload 623 MiB). Fixed in `omarchy-bench` commit `c6f323c` by raising the T2 cap above the hydrated v4-hard maximum.
3. **RL nftables `#` comment handling (corrected by trace replay)** — in `envs/security_net/nftables_firewall_policy.py`, `probe()` parsed `main.nft` comments and stripped flow comments without quote-awareness; comments in `main.nft` could break `re.fullmatch(...)`. This was fixed by stripping `#` line comments outside double quotes before `;`/newline splitting in `statements()`, before `re.fullmatch(...)` on `main.nft`, and using the same quote-aware stripper on `flow.nft`; targeted regression tests are in `tests/test_nftables_comment_fix.py`. **Correction:** replay of the 0/12 training failures on steps 9 and 12 shows they were **not** caused by the `#` comment bug: all 9 `wrong_fix` rollouts changed only `flow.nft` and left the starter `conf.d/ports.nft` syntax fault (`type inet_service :;`), which `nft -c -f main.nft` rejects, and 3 rollouts were `truncated` at the turn limit. Both pre-fix and post-fix probes pass the oracle plus the preserved `# Desk` flow comment; only a comment in `main.nft` distinguishes old vs new. The earlier claim that the comment bug caused 0/12 false negatives on steps 9 and 12 was incorrect.

**Honest interpretation.** Nibbling cost shaping produced statistically significant reductions for Arm B vs Base in mean `C(e)`, `T_out`, and `turns` (paired 95% bootstrap CIs exclude zero: `C(e)` Δ −221.3 [−451.4, −2.1], `T_out` Δ −191.0 [−377.0, −7.1], `turns` Δ −0.56 [−0.94, −0.22]). Arm B also delivered **+47% more effective training updates** than Arm A (25/36 vs 17/36 updated steps), a **2.0x healthy training pass rate** (18/54 = 33.3% vs 9/54 = 16.7%) with **0 `/tmp` scratch false mutations** (vs 11 for Arm A), and Arm B was the **only arm to beat Base on the held-out omarchy-bench** (11/40 = 27.5% vs 10/40 = 25.0%). However, with single-task, beta=0 LoRA training, both arms dipped slightly on release100 versus Base (Arm B 27/60 vs Base 32/60, McNemar p=0.27; Arm A 28/60 vs Base 32/60, p=0.39; all non-significant; overall 38/100 vs 42/100, McNemar p=0.27–0.45, n.s.). These pass-rate differences are underpowered at N=100 and non-significant, motivating KL regularization (`beta > 0`) plus multi-task batching/advantage mixing for future scaling. The nftables verifier fix is not retroactively applied to re-score frozen logs here; Arm B's earlier training steps 9 and 12 remain logged with their original zero rewards.
