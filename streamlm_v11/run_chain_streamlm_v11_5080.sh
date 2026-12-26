#!/usr/bin/env bash
set -euo pipefail

# StreamLM v11 Full 3-Arm (C, A, B) x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit
# Strictly local RTX 5080 (sm_120) + local CPU; zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v11"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16

echo "[StreamLM v11 Chain] Start: $(date -Is)"
echo "[StreamLM v11 Chain] Verifying Gate-0 (10/10)..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v11/tests/test_gate0_v11.py

for ARM in C A B; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v11_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v11_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v11 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v11 Chain] Stage-A Meta-BPTT: Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v11/experiments/meta_warmup_v11.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
        --steps 240 --batch-size 16 --micro-len 180 --lr 5.0e-3 \
        --out-dir results/streamlm_v11
    fi
    echo "[StreamLM v11 Chain] Stage-B Darwinian Sep-CMA-ES: Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v11/experiments/evolve_streamlm_v11.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
      --gens 75 --popsize 96 \
      --init-dna "results/streamlm_v11/meta_v11_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v11
  done
done

echo "[StreamLM v11 Chain] Running 16-Core FP64 Blind Audit ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v11/experiments/audit_streamlm_v11.py \
  --res-dir results/streamlm_v11 \
  --seeds 101,202,303 \
  --arms A,B,C \
  --n-streams 64 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v11 Chain] ALL DONE: $(date -Is)"
