#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/streamlm_v37/results/streamlm_v37"
LOG_FILE="${OUT_DIR}/v37_run.log"
mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

{
  echo "=== [StreamLM v37] Started $(date -Is) ==="

  echo "=== [Step A.1] Evolving seed=101 (440 gens + blind FP64 B=64 battery) ==="
  python3 -IB streamlm_v37/experiments/evolve_streamlm_v37.py \
    --run-evolve --seed 101 --arm C --out-dir results/streamlm_v37

  echo "=== [Step A.2] Evolving seed=202 (440 gens + blind FP64 B=64 battery) ==="
  python3 -IB streamlm_v37/experiments/evolve_streamlm_v37.py \
    --run-evolve --seed 202 --arm C --out-dir results/streamlm_v37

  echo "=== [Step A.3] Building 2-seed comparison summary ==="
  python3 -IB streamlm_v37/experiments/audit_streamlm_v37.py \
    --mode seeds-summary --seeds 101,202 --res-dir results/streamlm_v37

  echo "=== [Step B] Checking 2-Seed Cortical Germination Gate ==="
  set +e
  python3 -IB streamlm_v37/experiments/audit_streamlm_v37.py \
    --mode check-germination --seeds 101,202 --res-dir results/streamlm_v37
  GERM_RC=$?
  set -e

  if [ "${GERM_RC}" -eq 0 ]; then
    echo "=== [Step B PASS] 2-Seed Cortical Germination Gate PASSED -> Running seed=303 + Full 9-Rung Dual-Ruler Audit + 100k Marathon ==="
    python3 -IB streamlm_v37/experiments/evolve_streamlm_v37.py \
      --run-evolve --seed 303 --arm C --out-dir results/streamlm_v37
    python3 -IB streamlm_v37/experiments/audit_streamlm_v37.py \
      --mode full-scaling --seeds 101,202,303 --res-dir results/streamlm_v37 --threads 16
  else
    echo "=== [Step B STOP] 2-Seed Cortical Germination Gate FAILED (rc=${GERM_RC}) -> HARD STOP (0 retries), writing clean 2-seed summary ==="
    python3 -IB streamlm_v37/experiments/audit_streamlm_v37.py \
      --mode 2seed-final --seeds 101,202 --res-dir results/streamlm_v37
  fi

  echo "=== [StreamLM v37] Finished $(date -Is) (germ_rc=${GERM_RC}) ==="
} 2>&1 | tee "${LOG_FILE}"
