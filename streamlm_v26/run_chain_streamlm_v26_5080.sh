#!/usr/bin/env bash
set -euo pipefail

# StreamLM v26 — Single-Variable Brain Subtraction (Zero speak_th + Zero argmax)
#   on an Accurate, Leak-Free Ecology (P0-1 Terminal Window Settlement, P0-3 Smooth Prop,
#   P0-8 Un-Gagged Chatter Flood, P1-9 RNG-Synced L4) & Hard-Aligned Stage-A (q_alpha: 0->1)
# Mainline Arm C x 3-Seed (101, 202, 303) Phylogeny + 16-Core FP64 Audit + BL-Gate-3 Verdict
# Strictly local RTX 5080 (sm_120) + local CPU (<= 16 threads); zero hardcoded personal paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RES_DIR="${SCRIPT_DIR}/results/streamlm_v26"
P0_DIR="${SCRIPT_DIR}/results/streamlm_v26_phase0"
mkdir -p "${RES_DIR}"

cd "${REPO_DIR}"
export OMP_NUM_THREADS=16
export TMPDIR=/tmp
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache

echo "[StreamLM v26 Chain] Start: $(date -Is)"
echo "[StreamLM v26 Chain] Verifying mandatory 2-seed Phase-0 takeoff receipts (seed=101 & seed=202)..."
python3 - <<'PY'
import json
from pathlib import Path

p0_dir = Path("streamlm_v26/results/streamlm_v26_phase0")
for sd in (101, 202):
    p = p0_dir / f"phase0_v26_armC_seed{sd}.json"
    if not p.is_file():
        raise SystemExit(f"[Chain Gate FAIL] Missing Phase-0 receipt: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    val_hof = float(d.get("val_hof", -999.0))
    dom_1h = float(d.get("known_1hop_chord_dom", 0.0))
    ok = (val_hof > 10.0) and (dom_1h >= 0.25)
    print(f"  [Phase-0 Receipt seed={sd}] val_hof={val_hof:+.2f} (>+10) | 1h_dom={dom_1h:.1%} (>=25%) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"[Chain Gate FAIL] Phase-0 seed={sd} did not pass takeoff criteria!")
PY

echo "[StreamLM v26 Chain] Verifying Gate-0 (19/19 incl. Zero-Speak-Th, Zero-Argmax, Check 6b P0-1 Probing Oracle, Check 7 P0-8/P1-9, Check 9 STE Parity, Check 15 BL-Gate)..."
python3 -u streamlm_v26/tests/test_gate0_v26.py --u-dim 4

for ARM in C; do
  for SEED in 101 202 303; do
    LIN_JSON="${RES_DIR}/lineage_v26_dend_arm${ARM}_seed${SEED}.json"
    META_BIN="${RES_DIR}/meta_v26_arm${ARM}_seed${SEED}_H16.bin"
    if [[ -f "${LIN_JSON}" ]]; then
      echo "[StreamLM v26 Chain] Skipping completed lineage Arm-${ARM} seed=${SEED}"
      continue
    fi
    if [[ ! -f "${META_BIN}" ]]; then
      echo "[StreamLM v26 Chain] Stage-A Hard-Aligned Embryo Germinator (Zero-Speak-Th, Zero-Argmax, u_dim=4, 2,584 B): Arm-${ARM} seed=${SEED} ($(date -Is))"
      python3 -u streamlm_v26/experiments/meta_warmup_v26.py \
        --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
        --steps 220 --batch-size 8 --micro-len 196 \
        --n-max 256 --n-init-hid 160 --lr 2.5e-3 \
        --out-dir results/streamlm_v26
    fi
    echo "[StreamLM v26 Chain] Stage-B Multi-Scale Darwinian Sep-CMA-ES (u_dim=4, N=256+1024): Arm-${ARM} seed=${SEED} ($(date -Is))"
    python3 -u streamlm_v26/experiments/evolve_streamlm_v26.py \
      --arm "${ARM}" --seed "${SEED}" --hc 16 --hl 16 --u-dim 4 \
      --gens 75 --popsize 96 --n-max 256 --n-init-hid 160 \
      --init-dna "results/streamlm_v26/meta_v26_arm${ARM}_seed${SEED}_H16.bin" \
      --out-dir results/streamlm_v26
  done
done

echo "[StreamLM v26 Chain] Running 16-Core FP64 Blind Audit (N=80->16,384 + Exam 5 100k + Exam 6 Comp + Exam 7 Continuous Chord + BL-Gate-3) ($(date -Is))..."
CUDA_VISIBLE_DEVICES="" python3 -u streamlm_v26/experiments/audit_streamlm_v26.py \
  --res-dir results/streamlm_v26 \
  --seeds 101,202,303 \
  --arms C \
  --u-dim 4 \
  --n-streams 64 \
  --n-max 256 \
  --n-init-hid 160 \
  --threads 16

date -Is > "${RES_DIR}/DONE_FLAG"
echo "[StreamLM v26 Chain] ALL DONE: $(date -Is)"
