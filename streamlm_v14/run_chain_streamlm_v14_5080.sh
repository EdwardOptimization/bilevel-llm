#!/usr/bin/env bash
set -euo pipefail

# StreamLM v14 Exploration-Phase Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v14"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16

echo "[StreamLM v14 Chain] Start: $(date -Is)"
echo "[StreamLM v14 Chain] Verifying Gate-0 (12/12)..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v14/tests/test_gate0_v14.py

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v14_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v14_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v14 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v14 Chain] Stage-A Meta-BPTT (1,992 B, int8 All-or-None): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v14/experiments/meta_warmup_v14.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
        --steps 240 --batch-size 8 --micro-len 180 --lr 2.0e-3 \
        --out-dir results/streamlm_v14
    fi
    echo "[StreamLM v14 Chain] Stage-B Darwinian Sep-CMA-ES: Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v14/experiments/evolve_streamlm_v14.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
      --gens 75 --popsize 96 \
      --init-dna "results/streamlm_v14/meta_v14_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v14
  done
done

echo "[StreamLM v14 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + 100k-Byte Marathon) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v14/experiments/audit_streamlm_v14.py \
  --res-dir results/streamlm_v14 \
  --seeds 101,202,303 \
  --arms C \
  --n-streams 64 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v14 Chain] ALL DONE: $(date -Is)"
