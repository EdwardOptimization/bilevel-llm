#!/usr/bin/env bash
set -euo pipefail

# StreamLM v21 Exploration-Phase Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit
# 10x Coalesced 128-Thread CUDA Kernel + 100% Naturally-Evolved Surface/Deep Morphogenesis (dev_p[0..3], 2,008 B)
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v21"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16

echo "[StreamLM v21 Chain] Start: $(date -Is)"
echo "[StreamLM v21 Chain] Verifying Gate-0 (16/16 incl. Check 0b/0c/8b/10c Teacher-Clamp Spillover & Check 12)..."
python3 -u streamlm_v21/tests/test_gate0_v21.py

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v21_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v21_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v21 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v21 Chain] Stage-A Embryo Germinator (2,008 B, Evolved Morphogenesis): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v21/experiments/meta_warmup_v21.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
        --steps 210 --batch-size 8 --micro-len 110 \
        --n-max 256 --n-init-hid 160 --lr 2.0e-3 \
        --out-dir results/streamlm_v21
    fi
    echo "[StreamLM v21 Chain] Stage-B Darwinian Sep-CMA-ES (N=256, n_init_hid=160): Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v21/experiments/evolve_streamlm_v21.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
      --gens 75 --popsize 96 --n-max 256 --n-init-hid 160 \
      --init-dna "results/streamlm_v21/meta_v21_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v21
  done
done

echo "[StreamLM v21 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + 100k-Byte Marathon) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v21/experiments/audit_streamlm_v21.py \
  --res-dir results/streamlm_v21 \
  --seeds 101,202,303 \
  --arms C \
  --n-streams 64 \
  --n-max 256 \
  --n-init-hid 160 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v21 Chain] ALL DONE: $(date -Is)"
