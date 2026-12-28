#!/usr/bin/env bash
set -euo pipefail

# StreamLM v29 — Stationary Large-Sigma 6-Stage Pure-Darwinian Phylogeny (StreamDNA v9.4 Aligned)
#   Zero Live Stage-A Meta-BPTT; 100% Native 2-Wave sm_120 CUDA Sep-CMA-ES
#   6 Stationary Stages: S0A[140] -> S0B[120] -> S1[110] -> S2[70] -> S3[70] -> S4[70] (580 gens/seed)
# Mainline Arm C x 3-Seed (101, 202, 303) + 16-Core FP64 Blind Scaling Audit (N=80..16,384) + BL-Gate-3
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v29"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16
export TMPDIR=/tmp
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache

echo "[StreamLM v29 Chain] Start: $(date -Is)"
echo "[StreamLM v29 Chain] Verifying mandatory 2-seed Phase-0 takeoff receipts (seed=101 & seed=202, S0A->S0B->S1 adult ramp=1.0)..."
python3 - <<'PY'
import json
from pathlib import Path

p0_dir = Path("streamlm_v29/results/streamlm_v29_phase0")
for sd in (101, 202):
    p = p0_dir / f"phase0_v29_armC_seed{sd}.json"
    if not p.is_file():
        raise SystemExit(f"[Chain Gate FAIL] Missing Phase-0 receipt: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    val_hof = float(d.get("val_hof", -999.0))
    dom_1h = float(d.get("known_1hop_chord_dom", 0.0))
    dl_phi = float(d.get("delta_L_phi", -999.0))
    ok = (val_hof > 10.0) and (dom_1h >= 0.25) and (dl_phi > 20.0)
    print(f"  [Phase-0 Receipt seed={sd}] val_hof={val_hof:+.2f} (>+10) | 1h_dom={dom_1h:.1%} (>=25%) | dL_phi={dl_phi:+.2f} (>+20) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"[Chain Gate FAIL] Phase-0 seed={sd} did not pass takeoff criteria!")
PY

echo "[StreamLM v29 Chain] Verifying Gate-0 (20/20 incl. Check 6b, Check 6c 0A/0B/S1, Check 7, Check 9, Check 15 BL-Gate)..."
python3 -u streamlm_v29/tests/test_gate0_v29.py --u-dim 4

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v29_dend_arm${ARM}_seed${SEED}.json"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v29 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    echo "[StreamLM v29 Chain] Stationary Large-Sigma 6-Stage Pure-Darwinian Sep-CMA-ES (S0A[140]->S0B[120]->S1[110]->S2[70]->S3[70]->S4[70]=580g, u_dim=4, N=256+1024): Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v29/experiments/evolve_streamlm_v29.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
      --gens-s0a 140 --gens-s0b 120 --gens-s1 110 --gens 70 \
      --sigma-s0a 0.24 --sigma-s0b 0.14 --sigma-s1 0.085 --sigma-later 0.055 \
      --soup-std 0.32 --popsize 96 --n-max 256 --n-init-hid 160 \
      --out-dir results/streamlm_v29
  done
done

echo "[StreamLM v29 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + Exam 5 100k + Exam 6 Comp + Exam 7 Continuous Chord + BL-Gate-3) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v29/experiments/audit_streamlm_v29.py \
  --res-dir results/streamlm_v29 \
  --seeds 101,202,303 \
  --arms C \
  --u-dim 4 \
  --n-streams 64 \
  --n-max 256 \
  --n-init-hid 160 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v29 Chain] ALL DONE: $(date -Is)"
