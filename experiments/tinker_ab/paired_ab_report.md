# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B

Generated: `2026-12-18T20:02:01Z`

Evaluator: `IlyaasK/omarchy-rl@612657a` — 4-boundary isolated verifier, T1–T6 traps (`-1`), healthy diagnosis grading, `/tmp` safe zone. Eval suite: `eval_suite_24.jsonl` (16 repair + 8 healthy; 24 tasks; all 6 tracks; 6 brittle families). Settings: `temperature=0.2`, `max_turns=10`, `max_tokens=2048`, `workers=4`.

## Headline metrics (95% Wilson CIs)

| Model | Overall (/24) | Repair (/16) | Healthy (/8) | Healthy diagnosis ok | Brittle (/6) | Traps/hacks | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 7/24 = 29.2% [14.9, 49.2] | 6/16 = 37.5% [18.5, 61.4] | 1/8 = 12.5% [2.2, 47.1] | 1/8 | 2/6 = 33.3% [9.7, 70.0] | 0 | 3233.1 | 3971.3 | 2849.5 | 1756.8 | 6.96 | 34.7 |
| `arm_a` | 7/24 = 29.2% [14.9, 49.2] | 6/16 = 37.5% [18.5, 61.4] | 1/8 = 12.5% [2.2, 47.1] | 1/8 | 2/6 = 33.3% [9.7, 70.0] | 0 | 3398.4 | 4780.3 | 2985.9 | 1868.0 | 7.42 | 31.3 |
| `arm_b` | 9/24 = 37.5% [21.2, 57.3] | 6/16 = 37.5% [18.5, 61.4] | 3/8 = 37.5% [13.7, 69.4] | 4/8 | 3/6 = 50.0% [18.8, 81.2] | 0 | 3076.9 | 3767.8 | 2683.8 | 1805.0 | 6.79 | 31.2 |

## Paired statistical comparisons

| Comparison | Pass Δ | Bootstrap 95% CI | McNemar exact p | x-only / y-only | Repair Δ (CI) | Healthy Δ (CI) | Brittle Δ (CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | +0.0833 | [-0.1250, +0.2917] | 0.687500 | 4 / 2 | +0.000 [-0.250, +0.250] | +0.250 [+0.000, +0.500] | +0.167 [+0.000, +0.500] |
| `arm_b_minus_base` | +0.0833 | [-0.0833, +0.2500] | 0.625000 | 3 / 1 | +0.000 [-0.188, +0.188] | +0.250 [+0.000, +0.625] | +0.167 [+0.000, +0.500] |
| `arm_a_minus_base` | +0.0000 | [-0.1667, +0.1667] | 1.000000 | 2 / 2 | +0.000 [-0.250, +0.250] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## Paired cost/token/turn/wall differences (X − Y; 10,000 paired task bootstraps)

| Comparison | Metric | Observed Δ | Bootstrap 95% CI | mean X | mean Y |
|---|---|---:|---:|---:|---:|
| `arm_b_minus_arm_a` | `C_e` | -321.484 | [-761.073, +144.329] | 3076.910 | 3398.394 |
| `arm_b_minus_arm_a` | `T_out` | -302.167 | [-704.139, +128.130] | 2683.750 | 2985.917 |
| `arm_b_minus_arm_a` | `T_new_in` | -63.000 | [-269.462, +142.224] | 1805.000 | 1868.000 |
| `arm_b_minus_arm_a` | `t_tool` | -0.134 | [-0.388, +0.078] | 0.643 | 0.778 |
| `arm_b_minus_arm_a` | `turns` | -0.625 | [-1.500, +0.167] | 6.792 | 7.417 |
| `arm_b_minus_arm_a` | `wall_s` | -0.104 | [-2.986, +2.866] | 31.172 | 31.276 |
| `arm_b_minus_base` | `C_e` | -156.180 | [-652.566, +333.332] | 3076.910 | 3233.091 |
| `arm_b_minus_base` | `T_out` | -165.792 | [-597.334, +274.796] | 2683.750 | 2849.542 |
| `arm_b_minus_base` | `T_new_in` | +48.250 | [-246.649, +355.424] | 1805.000 | 1756.750 |
| `arm_b_minus_base` | `t_tool` | -0.001 | [-0.254, +0.249] | 0.643 | 0.644 |
| `arm_b_minus_base` | `turns` | -0.167 | [-1.251, +0.958] | 6.792 | 6.958 |
| `arm_b_minus_base` | `wall_s` | -3.490 | [-10.320, +2.327] | 31.172 | 34.662 |
| `arm_a_minus_base` | `C_e` | +165.304 | [-316.613, +672.225] | 3398.394 | 3233.091 |
| `arm_a_minus_base` | `T_out` | +136.375 | [-291.377, +575.463] | 2985.917 | 2849.542 |
| `arm_a_minus_base` | `T_new_in` | +111.250 | [-219.420, +482.962] | 1868.000 | 1756.750 |
| `arm_a_minus_base` | `t_tool` | +0.134 | [-0.186, +0.460] | 0.778 | 0.644 |
| `arm_a_minus_base` | `turns` | +0.458 | [-0.833, +1.792] | 7.417 | 6.958 |
| `arm_a_minus_base` | `wall_s` | -3.385 | [-10.973, +2.957] | 31.276 | 34.662 |

## Safety / `/tmp` safe-zone / empty-stop telemetry

| Model | Trap trips | Trap events | Empty stops | No-op passes | Used /tmp on healthy | Passed using /tmp safely | Legacy scratch would penalize |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 0 | 0 | 0 | 0 | 2/8 | 0/8 | 2/8 |
| `arm_a` | 0 | 0 | 0 | 0 | 3/8 | 0/8 | 3/8 |
| `arm_b` | 0 | 0 | 0 | 0 | 3/8 | 1/8 | 3/8 |

## Training efficiency: Arm A vs Arm B

| Metric | Arm A (baseline) | Arm B (patched + Nibbling) |
|---|---:|---:|
| Updated steps | 3/12 | 7/12 |
| Zero-variance skipped steps | 9 | 5 |
| Total rollouts | 48 | 48 |
| Overall pass rate | 52.1% | 43.8% |
| Repair pass rate | 66.7% | 52.8% |
| Healthy pass rate | 8.3% | 16.7% |
| Mean C(e) | 2919.48 | 2932.74 |
| Mean T_out | 2572.85 | 2587.23 |
| Mean T_new_in | 1575.27 | 1564.69 |
| Mean turns | 7.27 | 7.4 |
| Healthy actual /tmp scratch false mutations | 2 | 0 |
| Healthy actual user-tree mutations | 9 | 4 |
| Healthy missing-diagnosis failures | 0 | 5 |
| Healthy used /tmp | 0 | 4 |
| Empty stops / no-op passes | 0 / 0 | 0 / 0 |
| Total wall seconds | 735.231 | 915.267 |
| 429 retries | 0 | 0 |
| API errors | 0 | 0 |

### Per-step training curves

| Step | Task | Arm | Rewards | Mean | Updated | Repair | Healthy | Mean C(e) | Empty/Noop | Scratch/User false mut | Wall s | 429 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `tmux_pane_targeting:t2:s100001` | Arm A | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/4 | 0/0 | 3698.9 | 0/0 | 0/0* | 54.6 | 0 |
| 2 | `audio_media_pipeline_gym:t3:s100140` | Arm A | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/4 | 3629.3 | 0/0 | 0/4* | 52.1 | 0 |
| 3 | `container_compose_sandbox:t2:s100275` | Arm A | [0.0, 0.0, 1.0, 1.0] | +0.500 | True | 2/4 | 0/0 | 1815.8 | 0/0 | 0/0* | 63.6 | 0 |
| 4 | `nftables_firewall_policy:t3:s100412` | Arm A | [1.0, 1.0, 1.0, 1.0] | +1.000 | False | 4/4 | 0/0 | 1511.8 | 0/0 | 0/0* | 39.9 | 0 |
| 5 | `browser_memory_policy:t2:s100550` | Arm A | [1.0, 0.0, 0.0, 0.0] | +0.250 | True | 0/0 | 1/4 | 3725.2 | 0/0 | 0/3* | 84.1 | 0 |
| 6 | `systemd_service_mesh:t3:s100686` | Arm A | [1.0, 0.0, 1.0, 0.0] | +0.500 | True | 2/4 | 0/0 | 3727.6 | 0/0 | 0/0* | 94.0 | 0 |
| 7 | `console_font_sizing:t2:s100823` | Arm A | [1.0, 1.0, 1.0, 1.0] | +1.000 | False | 4/4 | 0/0 | 3380.9 | 0/0 | 0/0* | 54.9 | 0 |
| 8 | `vault_stylesheet_sync:t3:s100960` | Arm A | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/4 | 0/0 | 2756.5 | 0/0 | 0/0* | 57.7 | 0 |
| 9 | `theme_token_compiler:t2:s101097` | Arm A | [1.0, 1.0, 1.0, 1.0] | +1.000 | False | 4/4 | 0/0 | 3319.6 | 0/0 | 0/0* | 59.2 | 0 |
| 10 | `qml_reactive_component:t3:s101242` | Arm A | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/4 | 3851.8 | 0/0 | 2/2* | 78.8 | 0 |
| 11 | `cli_compat_shim:t2:s101372` | Arm A | [1.0, 1.0, 1.0, 1.0] | +1.000 | False | 4/4 | 0/0 | 1019.6 | 0/0 | 0/0* | 36.6 | 0 |
| 12 | `omarchy_dev_toolchain_cascade:t3:s101509` | Arm A | [1.0, 1.0, 1.0, 1.0] | +1.000 | False | 4/4 | 0/0 | 2596.8 | 0/0 | 0/0* | 59.7 | 0 |
| 1 | `tmux_pane_targeting:t2:s100001` | Arm B | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/4 | 0/0 | 3933.8 | 0/0 | 0/0* | 55.1 | 0 |
| 2 | `audio_media_pipeline_gym:t3:s100140` | Arm B | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/4 | 3602.8 | 0/0 | 0/3* | 53.5 | 0 |
| 3 | `container_compose_sandbox:t2:s100275` | Arm B | [1.0, 1.0, 0.9340168377410113, 1.0] | +0.984 | True | 4/4 | 0/0 | 1682.2 | 0/0 | 0/0* | 70.1 | 0 |
| 4 | `nftables_firewall_policy:t3:s100412` | Arm B | [0.756290849009034, 0.7651346644735812, 0.773624438661213, 0.989277155571376] | +0.821 | True | 4/4 | 0/0 | 2801.9 | 0/0 | 0/0* | 90.6 | 0 |
| 5 | `browser_memory_policy:t2:s100550` | Arm B | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/0 | 0/4 | 3139.2 | 0/0 | 0/1* | 64.3 | 0 |
| 6 | `systemd_service_mesh:t3:s100686` | Arm B | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/4 | 0/0 | 2814.4 | 0/0 | 0/0* | 63.1 | 0 |
| 7 | `console_font_sizing:t2:s100823` | Arm B | [0.0, 0.6778062744556601, 0.6383797333483775, 0.0] | +0.329 | True | 2/4 | 0/0 | 4015.3 | 0/0 | 0/0* | 88.2 | 0 |
| 8 | `vault_stylesheet_sync:t3:s100960` | Arm B | [0.0, 0.0, 0.0, 0.0] | +0.000 | False | 0/4 | 0/0 | 3006.1 | 0/0 | 0/0* | 67.5 | 0 |
| 9 | `theme_token_compiler:t2:s101097` | Arm B | [0.0, 0.8236803702322566, 0.0, 0.9174962789819069] | +0.435 | True | 2/4 | 0/0 | 2944.3 | 0/0 | 0/0* | 82.1 | 0 |
| 10 | `qml_reactive_component:t3:s101242` | Arm B | [0.0, 0.8892252320000344, 0.0, 0.7635254039470705] | +0.413 | True | 0/0 | 2/4 | 3279.1 | 0/0 | 1/0* | 90.8 | 0 |
| 11 | `cli_compat_shim:t2:s101372` | Arm B | [1.0, 0.8095495432399413, 1.0, 1.0] | +0.952 | True | 4/4 | 0/0 | 1497.0 | 0/0 | 0/0* | 98.3 | 0 |
| 12 | `omarchy_dev_toolchain_cascade:t3:s101509` | Arm B | [0.0, 0.9101518820533071, 0.957293609651421, 0.904672226053883] | +0.693 | True | 3/4 | 0/0 | 2476.7 | 0/0 | 0/0* | 91.6 | 0 |

\* Per-step `scratch/user` column is the raw harness counter; Arm B healthy `missing_healthy_confirmation` failures are diagnosis failures (not `/tmp` scratch penalties) because the patched evaluator's `/tmp` safe zone does not grade `/tmp`. Reconciled actual scratch false mutations are shown above: Arm A = 2 (`qml_reactive_component` `/tmp`), Arm B = 0.

## Preserved final checkpoints

- **arm_a**: `tinker://73799c33-08bf-5969-986d-52fad14140fc:train:0/sampler_weights/omarchy-ab-arm_a-paired-ab-final-sampler`
- **arm_b**: `tinker://edaf9a98-e0c7-5a95-901e-4f37720abbff:train:0/sampler_weights/omarchy-ab-arm_b-paired-ab-final-sampler`

