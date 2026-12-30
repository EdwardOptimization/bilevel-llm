#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/streamlm_v61/results/streamlm_v61"
LOG_FILE="${OUT_DIR}/v61_run.log"
mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

{
  echo "=== [StreamLM v61] Started $(date -Is) ==="

  echo "=== [Step A.1] Evolving seed=101 (411 gens matched-budget: event-driven interoception [60..63] + balanced 6x6 Z_6 S0_spiral + supercritical K=25 Z_5 Stage 1 anti-cherry-picker ecology, 0 core diff vs v59/v60 [2,332 B, 1B/syn, floats=37, branches=72], fan-in soup_stds=(0.18..0.28), supercritical N_evol=[512, 1024], pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v61/experiments/evolve_streamlm_v61.py \
    --run-evolve --seed 101 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v61

  echo "=== [Step A.2] Evolving seed=202 (411 gens matched-budget: event-driven interoception [60..63] + balanced 6x6 Z_6 S0_spiral + supercritical K=25 Z_5 Stage 1 anti-cherry-picker ecology, 0 core diff vs v59/v60 [2,332 B, 1B/syn, floats=37, branches=72], fan-in soup_stds=(0.18..0.28), supercritical N_evol=[512, 1024], pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v61/experiments/evolve_streamlm_v61.py \
    --run-evolve --seed 202 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v61

  echo "=== [Step A.3] Building 2-seed comparison summary ==="
  python3 -IB streamlm_v61/experiments/audit_streamlm_v61.py \
    --mode seeds-summary --seeds 101,202 --res-dir results/streamlm_v61

  echo "=== [Step B] Checking 2-Seed Supercritical N=1,024 Cortical Germination Gate ==="
  set +e
  python3 -IB streamlm_v61/experiments/audit_streamlm_v61.py \
    --mode check-germination --seeds 101,202 --res-dir results/streamlm_v61
  GERM_RC=$?
  set -e

  if [ "${GERM_RC}" -eq 0 ]; then
    echo "=== [Step B PASS] 2-Seed Supercritical Cortical Germination Gate PASSED -> Running seed=303 + Full 9-Rung Dual-Ruler & Iso-Task K=25 Audit + 100k Marathon ==="
    python3 -IB streamlm_v61/experiments/evolve_streamlm_v61.py \
      --run-evolve --seed 303 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v61
    python3 -IB streamlm_v61/experiments/audit_streamlm_v61.py \
      --mode full-scaling --seeds 101,202,303 --res-dir results/streamlm_v61 --threads 16
  else
    echo "=== [Step B STOP] 2-Seed Supercritical Cortical Germination Gate FAILED (rc=${GERM_RC}) -> HARD STOP (0 retries), writing clean 2-seed summary ==="
    python3 -IB streamlm_v61/experiments/audit_streamlm_v61.py \
      --mode 2seed-final --seeds 101,202 --res-dir results/streamlm_v61
  fi

  echo "=== [StreamLM v61] Finished $(date -Is) (germ_rc=${GERM_RC}) ==="
} 2>&1 | tee "${LOG_FILE}"
