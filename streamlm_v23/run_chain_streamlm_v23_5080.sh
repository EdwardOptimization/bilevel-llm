#!/usr/bin/env bash
set -euo pipefail

# StreamLM v23 Pure Bitter-Lesson Multi-Scale Darwinian Vector-Soma (u_dim=4, 2,584 B @ H=16)
# Stage-A/B Joint N=256 + N=1,024 Multi-Scale Selection (0 core C++ changes vs v22)
# Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit + BL-Gate-3 Verdict
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v23"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16

echo "[StreamLM v23 Chain] Start: $(date -Is)"
echo "[StreamLM v23 Chain] Verifying Gate-0 (18/18 incl. Check 14 exact 0.000e+00 v16 parity @ u_dim=1 & Check 15 BL-Gate)..."
python3 -u streamlm_v23/tests/test_gate0_v23.py --u-dim 4

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v23_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v23_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v23 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v23 Chain] Stage-A Embryo Germinator (u_dim=4, 2,584 B): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v23/experiments/meta_warmup_v23.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
        --steps 210 --batch-size 8 --micro-len 110 \
        --n-max 256 --n-init-hid 160 --lr 2.0e-3 \
        --out-dir results/streamlm_v23
    fi
    echo "[StreamLM v23 Chain] Stage-B Multi-Scale Darwinian Sep-CMA-ES (u_dim=4, N=256+1024): Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v23/experiments/evolve_streamlm_v23.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
      --gens 75 --popsize 96 --n-max 256 --n-init-hid 160 \
      --init-dna "results/streamlm_v23/meta_v23_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v23
  done
done

echo "[StreamLM v23 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + Exam 5 100k + Exam 6 Comp + BL-Gate-3) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v23/experiments/audit_streamlm_v23.py \
  --res-dir results/streamlm_v23 \
  --seeds 101,202,303 \
  --arms C \
  --u-dim 4 \
  --n-streams 64 \
  --n-max 256 \
  --n-init-hid 160 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v23 Chain] ALL DONE: $(date -Is)"
