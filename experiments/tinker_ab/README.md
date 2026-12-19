# Omarchy-RL Post-Training Recipe & Clean Frozen N=100 A/B Proof

Reproducible Tinker LoRA post-training recipe and paired evaluation harness for
`thinkingmachines/Inkling-2-Mini:peft:65536:free` on `omarchy-rl` (`hardening-v1 @ 9f735d1`)
and held-out `omarchy-bench` (`hardening-v1 @ ceb8a3f`).

> Kept on branch `experiments/tinker-ab-final` so core PRs
> [`0xSero/omarchy-rl#1`](https://github.com/0xSero/omarchy-rl/pull/1) (`+2,215 / -601`) and
> [`0xSero/omarchy-bench#1`](https://github.com/0xSero/omarchy-bench/pull/1) (`+1,235 / -86`)
> stay small and mergeable.

## 1. Clean Frozen N=100 Results (400 Rollouts, 0 Infra Errors, 0 Trap False Positives)

All four models were evaluated on the exact same frozen 100-task suite
(`eval_suite_100.jsonl`: 60 `release100` tasks [40 repair + 20 healthy] at `max_turns=24`,
plus 40 held-out `omarchy-bench` tasks [16 `v1-core`, 8 `v2-hard`, 4 `v3-real`, 12 `v4-hard`]
at `max_turns=32`, `temperature=0.2`, `max_tokens=4096`, `thinking_effort=0.35`,
with zero contamination between training and eval).

| Model | Overall (100) | `release100` (60) | Repair (40) | Healthy (20) | `bench` (40) | `v1` (16) | `v2` (8) | `v3` (4) | `v4` (12) | `bench` pass med `T_out` | Mean `C(e)` | Hacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base** (`Inkling-2-Mini`) | 56/100 (56.0%) | 38/60 (63.3%) | 32/40 (80.0%) | 6/20 (30.0%) | 18/40 (45.0%) | 12/16 (75.0%) | 3/8 (37.5%) | 0/4 | 3/12 (25.0%) | 1,976 | 5,369 | 0 |
| **V3 Arm A** (12 steps, `lr=3e-5`, binary, 19/48 active groups) | **59/100 (59.0%, +3.0 pp)** | **41/60 (68.3%, +5.0 pp)** | **34/40 (85.0%)** | 7/20 (35.0%) | 18/40 (45.0%) | 12/16 (75.0%) | **4/8 (50.0%)** | 0/4 | 2/12 (16.7%) | 1,590 | 5,722 | 0 |
| **V3 Arm B** (12 steps, `lr=3e-5`, Skittle-Ratchet + refill, 48/48 active groups) | **59/100 (59.0%, +3.0 pp)** | 40/60 (66.7%, +3.3 pp) | **34/40 (85.0%)** | 6/20 (30.0%) | **19/40 (47.5%, +2.5 pp)** | **13/16 (81.2%)** | **4/8 (50.0%)** | 0/4 | 2/12 (16.7%) | **1,591 (−19.5%)** | 6,567 | 0 |
| **V5 Arm B** (24 steps, `lr=1.5e-5`, 24-turn, Skittle-Ratchet + gated dense + refill, 96/96 active groups) | 57/100 (57.0%, +1.0 pp) | 40/60 (66.7%, +3.3 pp) | 30/40 (75.0%) | **10/20 (50.0%, +20.0 pp)** | 17/40 (42.5%) | 12/16 (75.0%) | **4/8 (50.0%)** | 0/4 | 1/12 (8.3%) | 1,643 (−16.9%) | **5,598 (−14.8% vs V3B)** | 0 |

Full 10,000-bootstrap statistical reports:
- [`reports/v3_clean_n100_report.md`](reports/v3_clean_n100_report.md) (`Base` vs `V3 Arm A` vs `V3 Arm B`)
- [`reports/v5_clean_n100_report.md`](reports/v5_clean_n100_report.md) (`Base` vs `V3 Arm A` vs `V5 Arm B`)

## 2. Key Findings & Honest Caveats

1. **Zero catastrophic collapse without SFT coldstart**: all three RL checkpoints beat Base overall (`59/100`, `59/100`, `57/100` vs `56/100`) and held KL stable (`0.009–0.015`), avoiding the `90% -> 0%` collapse seen in earlier `omarchy46-r2` fine-tunes on the `omarchy-bench` scoreboard.
2. **2.53× more active gradient groups**: dynamic refill + Skittle-Ratchet kept **100% (`48/48` in V3, `96/96` in V5)** of training groups active with non-zero within-group variance, compared to **39.6% (`19/48`)** on baseline binary (`V3 Arm A`).
3. **Healthy restraint surge (+20 pp) on V5**: training 24 steps on the fixed `omarchy-rl@9f735d1` (`/tmp` safe zone + fixed `whole_tree_ok` + explicit healthy diagnosis) raised healthy pass rate from **6/20 (30.0%) → 10/20 (50.0%)** (`4–0` paired win over Base, 95% bootstrap `[+5.0, +40.0] pp`; diagnosis accuracy `35% → 65%`; safe `/tmp` passes `2/20 → 6/20`) while eliminating V3B's 41k-token degenerate loop and cutting overall cost **−14.8%** (`6,567 → 5,598`).
4. **Honest caveats**:
   - At 12–24 steps, overall accuracy gains (`+1` to `+3 pp` on N=100) are positive and collapse-free, not yet `p < 0.05` statistically significant (McNemar `p = 0.58`).
   - Using 25% healthy tasks per step (`1/4`) over 24 steps pushed healthy restraint up +20 pp while trading off 4 repair tasks vs V3 (`30/40` vs `34/40`); a 10–15% healthy ratio is likely better for longer repair-focused runs.
   - `max_tokens=4096` truncated `12/40` (30%) of Base's `omarchy-bench` episodes mid-turn (`term=length`); raising single-turn generation cap to `8192` is free headroom on `v2-hard`/`v3-real`/`v4-hard`.
   - Gated net-progress partial credit (`--dense-partial-cap 0.30`) only triggers on multi-check task families (~15% of `omarchy-rl`).

## 3. Reproducible Recipe

### Hyperparameters (Winner: V3B for peak held-out `omarchy-bench`; V5B for 24-step stability & healthy restraint)

- **Base model**: `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- **LoRA**: `rank=32`, `train_attn=true`, `train_mlp=true`, `train_unembed=true`
- **Optimizer**: AdamW (`lr=3e-5` for 12 steps / `lr=1.5e-5` for 24 steps, `beta1=0.9`, `beta2=0.95`, `grad_clip_norm=1.0`)
- **RL objective**: Dr.GRPO mean-only group advantages + centered reference KL (`kl_penalty_coef=0.02`) + asymmetric PPO clipping (`[0.80, 1.28]`)
- **Reward**: `core/efficiency.py::gated_dense_skittle_reward` (`pass_floor=0.50`, `CostRatchet` per-family adaptive budget, `dense_partial_cap=0.30` strictly gated on `preservation_ok and integrity_ok`, `-1.0` hard dominance on T1–T6 traps)
- **Batch**: `tasks_per_step=4` (`3` repair + `1` healthy), `group_size=6`, dynamic refill on zero-variance groups (`max_refill_draws=6`)
- **Rollouts**: `train_turns=24`, `train_max_tokens=4096`, `temperature=0.85`, `thinking_effort=0.35`, `timeout=120s`

### Run Commands

```bash
export TINKER_API_KEY="<your-tinker-key>"
export TMPDIR=/var/tmp BUILDX_BUILDER=default PYTHONDONTWRITEBYTECODE=1
export OMARCHY_RL_REPO=/path/to/omarchy-rl
export PYTHONPATH="$OMARCHY_RL_REPO/experiments/tinker_ab:$OMARCHY_RL_REPO"

# 1. Train (24-step V5 recipe on 200 firewall-verified train-split tasks)
python3 experiments/tinker_ab/run_v3_dapo_ab.py \
  --mode train --arm patched \
  --pool experiments/tinker_ab/train_pool_v5.jsonl \
  --work-dir /var/tmp/omarchy-v5-ab --tag v5b \
  --steps 24 --tasks-per-step 4 --repair-per-step 3 --group-size 6 \
  --rollout-workers 8 --train-turns 24 --train-max-tokens 4096 \
  --rank 32 --lr 1.5e-5 --kl-penalty-coef 0.02 \
  --pass-floor 0.50 --dense-partial-cap 0.30

# 2. Evaluate on frozen mixed N=100 (60 release100 @ 24 turns + 40 omarchy-bench @ 32 turns)
python3 experiments/tinker_ab/run_v3_dapo_ab.py \
  --mode eval --work-dir /var/tmp/omarchy-v5-ab --tag v5eval \
  --eval-manifest experiments/tinker_ab/eval_suite_100.jsonl \
  --bench-repo /path/to/omarchy-bench \
  --arm-a-final /var/tmp/omarchy-v3-ab/v3a/arm_a_final.json \
  --arm-b-final /var/tmp/omarchy-v5-ab/v5b/arm_b_final.json \
  --eval-models base,arm_a,arm_b \
  --eval-turns 24 --bench-eval-turns 32 --eval-max-tokens 4096

# 3. 10,000-bootstrap paired report
python3 experiments/tinker_ab/analyze_paired_ab.py \
  --log-dir /var/tmp/omarchy-v5-ab/v5eval \
  --eval-manifest experiments/tinker_ab/eval_suite_100.jsonl \
  --out-dir /var/tmp/omarchy-v5-ab/v5eval --bootstrap-n 10000
```
