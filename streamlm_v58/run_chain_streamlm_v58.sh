#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/streamlm_v58/results/streamlm_v58"
LOG_FILE="${OUT_DIR}/v58_run.log"
mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

{
  echo "=== [StreamLM v58] Started $(date -Is) ==="

  echo "=== [Step A.1] Evolving seed=101 (matched-budget: clamp=0 + 0-nursery quiet newborn air + O(N) Dale dual cotransmission (cur_0,cur_1) [2,652 B @ H=16 u4, 1-byte W_T, floats=37, branches=72] + anti-cherry-picker closed Latin-Square S0/S1, supercritical N_evol=[512, 1024], pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v58/experiments/evolve_streamlm_v58.py \
    --run-evolve --seed 101 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v58

  echo "=== [Step A.2] Evolving seed=202 (matched-budget: clamp=0 + 0-nursery quiet newborn air + O(N) Dale dual cotransmission (cur_0,cur_1) [2,652 B @ H=16 u4, 1-byte W_T, floats=37, branches=72] + anti-cherry-picker closed Latin-Square S0/S1, supercritical N_evol=[512, 1024], pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v58/experiments/evolve_streamlm_v58.py \
    --run-evolve --seed 202 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v58

  echo "=== [Step A.3] Building 2-seed comparison summary ==="
  python3 -IB streamlm_v58/experiments/audit_streamlm_v58.py \
    --mode seeds-summary --seeds 101,202 --res-dir results/streamlm_v58

  echo "=== [Step B] Checking 2-Seed Supercritical N=1,024 Cortical Germination Gate ==="
  set +e
  python3 -IB streamlm_v58/experiments/audit_streamlm_v58.py \
    --mode check-germination --seeds 101,202 --res-dir results/streamlm_v58
  GERM_RC=$?
  set -e

  if [ "${GERM_RC}" -eq 0 ]; then
    echo "=== [Step B PASS] 2-Seed Supercritical Cortical Germination Gate PASSED -> Running seed=303 + Full 9-Rung Dual-Ruler & Iso-Task K=25 Audit + 100k Marathon ==="
    python3 -IB streamlm_v58/experiments/evolve_streamlm_v58.py \
      --run-evolve --seed 303 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v58
    python3 -IB streamlm_v58/experiments/audit_streamlm_v58.py \
      --mode full-scaling --seeds 101,202,303 --res-dir results/streamlm_v58 --threads 16
  else
    echo "=== [Step B STOP] 2-Seed Supercritical Cortical Germination Gate FAILED (rc=${GERM_RC}) -> HARD STOP (0 retries), writing clean 2-seed summary ==="
    python3 -IB streamlm_v58/experiments/audit_streamlm_v58.py \
      --mode 2seed-final --seeds 101,202 --res-dir results/streamlm_v58
  fi

  echo "=== [StreamLM v58] Finished $(date -Is) (germ_rc=${GERM_RC}) ==="
} 2>&1 | tee "${LOG_FILE}"
