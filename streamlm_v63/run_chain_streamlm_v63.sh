#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/streamlm_v63/results/streamlm_v63"
LOG_FILE="${OUT_DIR}/v63_run.log"
mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

pick_cpu_budget() {
  if systemctl --user is-active --quiet starship-ift15-run.service 2>/dev/null; then
    OMP_THREADS=4
    PREFETCH_WORKERS=2
    AUDIT_THREADS=4
  else
    OMP_THREADS=8
    PREFETCH_WORKERS=4
    AUDIT_THREADS=16
  fi
}

{
  echo "=== [StreamLM v63] Started $(date -Is) ==="

  pick_cpu_budget
  echo "=== [Founder Seed 101] Evolving (411 gens matched-budget: Experiment A Zero-Partition Exchangeable Stochastic Birth on Frozen v61 Substrate | OMP=${OMP_THREADS}, prefetch=${PREFETCH_WORKERS}, threads=${AUDIT_THREADS}) ==="
  OMP_NUM_THREADS="${OMP_THREADS}" python3 -IB streamlm_v63/experiments/evolve_streamlm_v63.py \
    --run-evolve --seed 101 --arm C --popsize 84 --n-max 512 --n-init-hid 400 \
    --prefetch-workers "${PREFETCH_WORKERS}" --threads "${AUDIT_THREADS}" --out-dir results/streamlm_v63

  pick_cpu_budget
  echo "=== [Founder Seed 202] Evolving (411 gens matched-budget: Experiment A Zero-Partition Exchangeable Stochastic Birth on Frozen v61 Substrate | OMP=${OMP_THREADS}, prefetch=${PREFETCH_WORKERS}, threads=${AUDIT_THREADS}) ==="
  OMP_NUM_THREADS="${OMP_THREADS}" python3 -IB streamlm_v63/experiments/evolve_streamlm_v63.py \
    --run-evolve --seed 202 --arm C --popsize 84 --n-max 512 --n-init-hid 400 \
    --prefetch-workers "${PREFETCH_WORKERS}" --threads "${AUDIT_THREADS}" --out-dir results/streamlm_v63

  pick_cpu_budget
  echo "=== [Founder Seed 303] Evolving (411 gens matched-budget: Experiment A Zero-Partition Exchangeable Stochastic Birth on Frozen v61 Substrate | OMP=${OMP_THREADS}, prefetch=${PREFETCH_WORKERS}, threads=${AUDIT_THREADS}) ==="
  OMP_NUM_THREADS="${OMP_THREADS}" python3 -IB streamlm_v63/experiments/evolve_streamlm_v63.py \
    --run-evolve --seed 303 --arm C --popsize 84 --n-max 512 --n-init-hid 400 \
    --prefetch-workers "${PREFETCH_WORKERS}" --threads "${AUDIT_THREADS}" --out-dir results/streamlm_v63

  pick_cpu_budget
  echo "=== [Gate-D Full Founder-Complete 9-Rung Matched-FP64 Scaling & Experience-to-Criterion Audit (101,202,303)] (OMP=${OMP_THREADS}, threads=${AUDIT_THREADS}) ==="
  OMP_NUM_THREADS="${OMP_THREADS}" python3 -IB streamlm_v63/experiments/audit_streamlm_v63.py \
    --mode full-scaling --seeds 101,202,303 --res-dir results/streamlm_v63 --threads "${AUDIT_THREADS}"

  echo "=== [StreamLM v63] Finished $(date -Is) ==="
} 2>&1 | tee "${LOG_FILE}"
