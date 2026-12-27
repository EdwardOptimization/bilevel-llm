#!/usr/bin/env bash
set -euo pipefail

# StreamLM v12 Exploration-Phase Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit
# Strictly local RTX 5080 (sm_120) + local CPU; zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v12"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16

echo "[StreamLM v12 Chain] Start: $(date -Is)"
echo "[StreamLM v12 Chain] Verifying Gate-0 (11/11)..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v12/tests/test_gate0_v12.py

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v12_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v12_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v12 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v12 Chain] Stage-A Meta-BPTT (1,984 B): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v12/experiments/meta_warmup_v12.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
        --steps 240 --batch-size 8 --micro-len 180 --lr 2.0e-3 \
        --out-dir results/streamlm_v12
    fi
    echo "[StreamLM v12 Chain] Stage-B Darwinian Sep-CMA-ES: Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v12/experiments/evolve_streamlm_v12.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 \
      --gens 75 --popsize 96 \
      --init-dna "results/streamlm_v12/meta_v12_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v12
  done
done

echo "[StreamLM v12 Chain] Running 16-Core FP64 Blind Audit (incl. N=80->16,384 PV+ O(1) Scaling) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v12/experiments/audit_streamlm_v12.py \
  --res-dir results/streamlm_v12 \
  --seeds 101,202,303 \
  --arms C \
  --n-streams 64 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v12 Chain] ALL DONE: $(date -Is)"
