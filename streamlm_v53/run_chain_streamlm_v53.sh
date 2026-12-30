#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/streamlm_v53/results/streamlm_v53"
LOG_FILE="${OUT_DIR}/v53_run.log"
mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

{
  echo "=== [StreamLM v53] Started $(date -Is) ==="

  echo "=== [Step A.1] Evolving seed=101 (411 gens matched-budget: single-pass raw-input L_phi [-50% FLOPs] & depol-only spine Ca [1-byte W_T + sparse S1_T, L_phi 11->H_l->3, 2,460 B], floats=37, branches=72, 3-island S0 tournament + pure-metabolic mastery-gated graduation, supercritical N_evol=[512, 1024], K=25, pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v53/experiments/evolve_streamlm_v53.py \
    --run-evolve --seed 101 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v53

  echo "=== [Step A.2] Evolving seed=202 (411 gens matched-budget: single-pass raw-input L_phi [-50% FLOPs] & depol-only spine Ca [1-byte W_T + sparse S1_T, L_phi 11->H_l->3, 2,460 B], floats=37, branches=72, 3-island S0 tournament + pure-metabolic mastery-gated graduation, supercritical N_evol=[512, 1024], K=25, pop=84 + blind FP64 battery) ==="
  python3 -IB streamlm_v53/experiments/evolve_streamlm_v53.py \
    --run-evolve --seed 202 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v53

  echo "=== [Step A.3] Building 2-seed comparison summary ==="
  python3 -IB streamlm_v53/experiments/audit_streamlm_v53.py \
    --mode seeds-summary --seeds 101,202 --res-dir results/streamlm_v53

  echo "=== [Step B] Checking 2-Seed Supercritical N=1,024 Cortical Germination Gate ==="
  set +e
  python3 -IB streamlm_v53/experiments/audit_streamlm_v53.py \
    --mode check-germination --seeds 101,202 --res-dir results/streamlm_v53
  GERM_RC=$?
  set -e

  if [ "${GERM_RC}" -eq 0 ]; then
    echo "=== [Step B PASS] 2-Seed Supercritical Cortical Germination Gate PASSED -> Running seed=303 + Full 9-Rung Dual-Ruler & Iso-Task K=25 Audit + 100k Marathon ==="
    python3 -IB streamlm_v53/experiments/evolve_streamlm_v53.py \
      --run-evolve --seed 303 --arm C --popsize 84 --n-max 512 --n-init-hid 400 --out-dir results/streamlm_v53
    python3 -IB streamlm_v53/experiments/audit_streamlm_v53.py \
      --mode full-scaling --seeds 101,202,303 --res-dir results/streamlm_v53 --threads 16
  else
    echo "=== [Step B STOP] 2-Seed Supercritical Cortical Germination Gate FAILED (rc=${GERM_RC}) -> HARD STOP (0 retries), writing clean 2-seed summary ==="
    python3 -IB streamlm_v53/experiments/audit_streamlm_v53.py \
      --mode 2seed-final --seeds 101,202 --res-dir results/streamlm_v53
  fi

  echo "=== [StreamLM v53] Finished $(date -Is) (germ_rc=${GERM_RC}) ==="
} 2>&1 | tee "${LOG_FILE}"
