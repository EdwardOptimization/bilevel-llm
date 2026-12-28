#!/usr/bin/env bash
set -euo pipefail

# StreamLM v25 — Zero-Argmax Continuous Physical Chord Vocalization & Zero Listening Motor Clamp
# Pure subtraction: signed deadzone elig_post (branches=77<=77, floats=62<=66), cortico-motor birth axons,
# random per-stream motor permutation pi in S_8, early Babble-and-Echo Nursery, shared-air superposition.
# Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit + BL-Gate-3 Verdict
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v25"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16
export TMPDIR=/tmp
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache

echo "[StreamLM v25 Chain] Start: $(date -Is)"
echo "[StreamLM v25 Chain] Verifying Gate-0 (18/18 incl. Zero-Argmax, Zero-Clamp, Random pi in S_8, Check 9 Parity, Check 15 BL-Gate)..."
python3 -u streamlm_v25/tests/test_gate0_v25.py --u-dim 4

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v25_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v25_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v25 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v25 Chain] Stage-A Embryo Germinator (Continuous Chord, u_dim=4, 2,584 B): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v25/experiments/meta_warmup_v25.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
        --steps 210 --batch-size 8 --micro-len 110 \
        --n-max 256 --n-init-hid 160 --lr 2.0e-3 \
        --out-dir results/streamlm_v25
    fi
    echo "[StreamLM v25 Chain] Stage-B Multi-Scale Darwinian Sep-CMA-ES (u_dim=4, N=256+1024): Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v25/experiments/evolve_streamlm_v25.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
      --gens 75 --popsize 96 --n-max 256 --n-init-hid 160 \
      --init-dna "results/streamlm_v25/meta_v25_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v25
  done
done

echo "[StreamLM v25 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + Exam 5 100k + Exam 6 Comp + Exam 7 Continuous Chord + BL-Gate-3) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v25/experiments/audit_streamlm_v25.py \
  --res-dir results/streamlm_v25 \
  --seeds 101,202,303 \
  --arms C \
  --u-dim 4 \
  --n-streams 64 \
  --n-max 256 \
  --n-init-hid 160 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v25 Chain] ALL DONE: $(date -Is)"
