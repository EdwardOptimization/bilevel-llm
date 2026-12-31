#!/usr/bin/env python3
"""
Automatic Bitter-Lesson Three-Gate Enforcer (`tools/bitter_lesson_gate.py`).

Enforces the 3 non-negotiable Bitter-Lesson gates mechanically across:
  1. Antigravity `PreToolUse` lifecycle hook (`--mode agy-hook`, JSON stdin -> JSON stdout;
     exits 0 with `{"decision": "deny", "reason": "..."}` to hard-block violations).
  2. Training / Warmup / Chain script startup (`--mode pre-launch --target-dir <dir>`).
  3. Post-run Anchor Dominance & Scaling-Slope audit (`--mode audit-verdict --summary <json>`).
  4. Git `pre-commit` hook (`--mode git-pre-commit --repo <repo>`).

The Three Hard Gates:
  Gate 1 (Subtraction / Complexity Non-Increase vs. Clean v16 Anchor):
    - `core/*.hpp` stripped control-flow branch count (`if` + `switch` + `?:`) MUST be <= v16 (`77`),
      and float literal count MUST be <= v16 (`66`).
    - Zero hardcoded port-pair edge bans (`is_plastic_edge`, `OFF_PHON` index guards),
      zero hand-crafted lamina CDF splits (`erf`, `erff`, `phi_normal`, `g_pv_surf/deep`),
      and zero artificial ecology cue tokens (`'!'` in `RESERVED_BYTES` or `[0]` action breath hacks).
  Gate 2 (Scaling-Slope Pre-Registration via `PROPOSAL.json`):
    - Any new experiment directory (`streamlm_v18+` or `ift8+`) MUST contain `PROPOSAL.json`
      with `change_category` in `{"remove_scaffold", "scale_search_or_state", "natural_ecology_pressure"}`,
      `anchor_baseline == "v16"` (or `"ift7"` for Track B), ` >= 2` `scale_rungs`, and verified
      `core_branch_delta <= 0`, `core_float_delta <= 0`.
  Gate 3 (Clean-Anchor Dominance Gate on `v16`):
    - Compares blind scaling results directly against locked `streamlm_v16` (`N=4,096: +644.51`,
      `N=16,384: +409.95`) rather than broken intermediate versions, blocking `git commit` from
      promoting sub-`v16` runs into `focus.md` mainline baselines.
  Gate 4 (Shared-Harness Anti-Copy-Paste & End-to-End GPU Duty-Cycle Receipt Gate on `v25+`):
    - `Gate-4A` (Static AST): `streamlm_v25+` MUST import invariant infrastructure and static checks
      from `tools.streamlm_harness` (no copy-pasted `class SepCMAES`, no local `check_0_*` clones,
      no synchronous `generate_batch()` inside generation hot loops, no uncompiled `meta_warmup`
      per-tick Python loops or doubly nested serial zygote BPTT loops, and no external discrete
      `pred_act`/`best_act` argmax action selector).
    - `Gate-4B` (Dynamic `PERF_RECEIPT.json` on detached `systemd-run` / `run_chain` launches):
      requires a fresh `code_sha256`-matched `PERF_RECEIPT.json` proving `gpu_duty_cycle >= 0.75`,
      `N=1,024` SM `wave_efficiency >= 0.75`, and `estimated_3seed_total_min <= 50.0`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

def _discover_bilevel_repo() -> Path:
    env_p = os.environ.get("BILEVEL_REPO")
    if env_p and Path(env_p).is_dir():
        return Path(env_p).resolve()
    here = Path(__file__).resolve()
    if (here.parents[1] / "streamlm_v16").exists() or (here.parents[1] / "PRIORS_LEDGER.md").exists():
        return here.parents[1]
    for base in (Path.cwd(), *Path("/mnt").glob("*/bilevel-llm-repo")):
        if (base / "PRIORS_LEDGER.md").exists() or (base / ".git").exists():
            if "bilevel-llm" in base.name:
                return base.resolve()
    return here.parents[1]


def _discover_ift_worktree(bilevel_repo: Path) -> Path:
    cand = bilevel_repo.parent / "bilevel_llm" / "ift1_worktree"
    return cand.resolve() if cand.exists() else bilevel_repo


def _discover_umbrella_repo() -> Path:
    here = Path(__file__).resolve()
    if (here.parents[1] / "RESEARCH_JOURNEY.md").exists():
        return here.parents[1]
    for p in (Path.cwd(), Path.home() / "workspace" / "scaling-local-optimizers-up"):
        if (p / "RESEARCH_JOURNEY.md").exists():
            return p.resolve()
    return Path.cwd()


BILEVEL_REPO = _discover_bilevel_repo()
IFT_WORKTREE = _discover_ift_worktree(BILEVEL_REPO)
UMBRELLA_REPO = _discover_umbrella_repo()

ANCHOR_V16_REL_HPP = "streamlm_v16/core/streamlm_v16.hpp"
ANCHOR_V16_REL_SUM = "streamlm_v16/results/streamlm_v16/summary_streamlm_v16.json"
ANCHOR_V16_GIT_REF = "origin/research/v16-coalesced-cuda-evolved-morphogenesis"

# Ground-truth v16 anchor structural complexity & scaling numbers (fallback if git ref unavailable)
V16_ANCHOR_BRANCHES = 77
V16_ANCHOR_FLOATS = 66
V16_ANCHOR_4K_FIT = 644.5053965250651
V16_ANCHOR_16K_FIT = 409.94768714904785

ALLOWED_CHANGE_CATEGORIES = {
    "remove_scaffold",
    "scale_search_or_state",
    "natural_ecology_pressure",
}

ALLOWED_INTERVENTION_SURFACES = {
    "core_morphogenesis",
    "ecology_listen_clamp",
    "ecology_full_duplex",
    "core_local_inhibition",
    "core_local_homeostasis",
    "ecology_world_pressure",
}

DIAGNOSTIC_IDENTIFIERS: Set[str] = {
    "rho_vocal",
    "d_eff",
    "out_rho_vocal",
    "out_d_eff",
    "known_1hop_ok",
    "known_1hop_acc",
    "known_1hop_dom_sum",
    "known_1hop_chord_dom",
    "nursery_ok",
    "nursery_dom_sum",
    "flow_2hop_ok",
    "flow_2hop_acc",
    "flow_3hop_ok",
    "flow_3hop_acc",
    "trust_ok",
    "trust_acc",
    "comp_ok",
    "comp_acc",
    "post_mut_ok",
    "seq_l1_ok",
    "seq_l2_ok",
    "seq_l3_ok",
    "unknown_silent",
    "prose_silent_ticks",
    "takeoff_passed",
    "germ_rc",
}

GATE_D_REQUIRED_SEEDS = [101, 202, 303]
GATE_D_REQUIRED_RUNGS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]

_GATE_A_PROTECTED_SINKS: Set[str] = {
    "fit_screen",
    "fit_conf_512",
    "fit_conf_1k",
    "fit_conf_joint",
    "fit_rank",
    "raw_top",
    "healthy",
    "shift",
    "top_k",
    "top5_conf",
    "sel_indices",
    "eating_order",
    "order_all",
    "win_idx",
    "j_best",
    "hof_fit",
    "hof_dna",
    "grad_now",
    "mastery_achieved",
    "graduated_early",
    "loss",
    "total_loss",
    "val_score",
    "best_val",
    "best_dna",
    "curr_dna",
    "f_joint",
    "f512",
    "f1k",
    "sc",
    "eat_mask",
    "eat_ord",
    "fitness",
}

_GATE_A_RANK_CALLS: Set[str] = {"argsort", "argmax", "argmin", "sort", "sorted", "topk"}

BANNED_CORE_PATTERNS: List[Tuple[str, str]] = [
    (r"\bis_plastic_edge\b", "port-ID synaptic edge ban (`is_plastic_edge` / M1 crutch)"),
    (r"\berff?\s*\(|\bphi_normal\b", "hand-crafted Gaussian CDF lamina split (`erf` / `phi_normal`)"),
    (r"\bg_pv_(?:surf|deep)\b|\bg_inh_(?:surf|deep)\b", "hand-split 2-pool surface/deep PV+ global scalars"),
    (r"\bG_PV_TONIC\b", "hand-crafted tonic PV+ offset constant (`G_PV_TONIC`)"),
    (r"\b(?:cur_ff|shunt_cc|cort_plast_gate|assoc_g|phasic_bnd|cortical_th_scale|G_omega)\b", "banned legacy gating crutch"),
    (r"\b(?:softmax|cross_entropy)\b", "banned non-local Softmax / Cross-Entropy"),
]

BANNED_PROMPT_PATTERNS: List[Tuple[str, str]] = [
    (r"\bis_plastic_edge\b", "dispatches banned M1 port-ID edge ban (`is_plastic_edge`)"),
    (r"\bg_pv_surf\b|\bg_inh_surf\b", "dispatches banned hand-split lamina PV+ pools"),
    (r"RESERVED_BYTES[^\n]*!", "dispatches artificial `'!'` GO-cue token into ecology"),
]

FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+\.\d+|\d+e[+-]?\d+)f?(?![A-Za-z0-9_])")
IF_SWITCH_RE = re.compile(r"\b(?:if|switch)\s*\(")
TERNARY_RE = re.compile(r"\?")


def strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def measure_cpp_complexity(src: str) -> Dict[str, Any]:
    clean = strip_cpp_comments(src)
    n_if = len(IF_SWITCH_RE.findall(clean))
    n_tern = len(TERNARY_RE.findall(clean))
    floats = FLOAT_RE.findall(clean)
    violations: List[str] = []
    for pat, desc in BANNED_CORE_PATTERNS:
        if re.search(pat, clean):
            violations.append(desc)
    return {
        "ifs": n_if,
        "ternaries": n_tern,
        "branches": n_if + n_tern,
        "floats": len(floats),
        "banned_hits": violations,
    }


def load_v16_anchor_metrics(repo_dir: Path = BILEVEL_REPO) -> Tuple[int, int, float, float]:
    hpp_path = repo_dir / ANCHOR_V16_REL_HPP
    sum_path = repo_dir / ANCHOR_V16_REL_SUM
    branches, floats = V16_ANCHOR_BRANCHES, V16_ANCHOR_FLOATS
    fit4k, fit16k = V16_ANCHOR_4K_FIT, V16_ANCHOR_16K_FIT

    hpp_src: Optional[str] = None
    if hpp_path.is_file():
        hpp_src = hpp_path.read_text(encoding="utf-8")
    elif (repo_dir / ".git").exists():
        try:
            hpp_src = subprocess.check_output(
                ["git", "-C", str(repo_dir), "show", f"{ANCHOR_V16_GIT_REF}:{ANCHOR_V16_REL_HPP}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            hpp_src = None
    if hpp_src:
        m = measure_cpp_complexity(hpp_src)
        branches, floats = m["branches"], m["floats"]

    sum_obj: Optional[Dict[str, Any]] = None
    if sum_path.is_file():
        try:
            sum_obj = json.loads(sum_path.read_text(encoding="utf-8"))
        except Exception:
            sum_obj = None
    elif (repo_dir / ".git").exists():
        try:
            raw_s = subprocess.check_output(
                ["git", "-C", str(repo_dir), "show", f"{ANCHOR_V16_GIT_REF}:{ANCHOR_V16_REL_SUM}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            sum_obj = json.loads(raw_s)
        except Exception:
            sum_obj = None
    if sum_obj:
        sc = sum_obj.get("zero_retrain_scaling_armC", {})
        fit4k = float(sc.get("N4096_H4032", {}).get("fitness", {}).get("mean", fit4k))
        fit16k = float(sc.get("N16384_H16320", {}).get("fitness", {}).get("mean", fit16k))

    return branches, floats, fit4k, fit16k


def check_ecology_py(py_text: str, rel_name: str) -> List[str]:
    errs: List[str] = []
    allowed_chars = set("?>@#$%&*+=")
    try:
        tree = ast.parse(py_text, filename=rel_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "RESERVED_BYTES":
                        val = node.value
                        raw_b: Optional[bytes] = None
                        if isinstance(val, ast.Constant) and isinstance(val.value, (bytes, str)):
                            raw_b = val.value.encode("latin1") if isinstance(val.value, str) else val.value
                        if raw_b is not None:
                            actual_chars = set(raw_b.decode("latin1"))
                            extra = sorted(actual_chars - allowed_chars)
                            if extra:
                                errs.append(
                                    f"{rel_name}: RESERVED_BYTES adds artificial cue token(s) {extra} "
                                    f"(allowed strictly {sorted(allowed_chars)})"
                                )
    except SyntaxError as exc:
        errs.append(f"{rel_name}: Python syntax error: {exc}")

    # Detect artificial 1-breath spacing inside emit_rule_seq (`append(0)` inside action loop)
    m_emit = re.search(r"def emit_rule_seq\b.*?(?=\n\s*def |\Z)", py_text, flags=re.S)
    if m_emit:
        body = m_emit.group(0)
        if re.search(r"for\s+s\s+in\s+range\(L\):.*?append\(\s*0\s*\)", body, flags=re.S):
            errs.append(f"{rel_name}: emit_rule_seq inserts artificial `0` breath ticks between multi-action bytes")
    return errs


def _ast_imports_streamlm_harness(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any("streamlm_harness" in alias.name for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and "streamlm_harness" in node.module:
                return True
    return False


def check_gate4_shared_harness_static(target_dir: Path, vnum: int) -> List[str]:
    """Gate-4A: Enforce shared `tools.streamlm_harness` usage & ban outer-loop CPU starvation on `v24+`."""
    if vnum < 24:
        return []
    errs: List[str] = []
    exp_dir = target_dir / "experiments"
    test_dir = target_dir / "tests"
    core_dir = target_dir / "core"

    # 1. core/symbolic_ecology_v*.hpp: ban external discrete argmax winner-take-all action selector in v25+
    if vnum >= 25 and core_dir.is_dir():
        for eco_hpp in sorted(core_dir.glob("symbolic_ecology_v*.hpp")):
            clean_eco = strip_cpp_comments(eco_hpp.read_text(encoding="utf-8"))
            if re.search(r"\b(?:pred_act|best_act)\b", clean_eco):
                errs.append(
                    f"[Gate-4A FAIL] {eco_hpp.name} contains external discrete argmax selector (`pred_act`/`best_act`); "
                    f"v25+ requires continuous physical chord readout without argmax/softmax!"
                )

    # 1b. core/*.hpp: permanently ban sub-threshold vocal bypass (`speak_th` / `vocal_chord_amp`) in v41+
    if vnum >= 41 and core_dir.is_dir():
        for hdr_hpp in sorted(list(core_dir.glob("streamlm_v*.hpp")) + list(core_dir.glob("symbolic_ecology_v*.hpp"))):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bspeak_th\b|\bvocal_chord_amp\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned sub-threshold vocal bypass (`speak_th`/`vocal_chord_amp`); "
                    f"v41+ requires unified post-threshold output current `h` directly!"
                )

    # 1c. core/streamlm_v*.hpp: permanently ban hand-crafted multiplicative spine-Ca wrapper `th_ca` in v43+
    if vnum >= 43 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bth_ca\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned hand-crafted spine-Ca wrapper (`th_ca`); "
                    f"v43+ requires unified postsynaptic eligibility threshold `un_ex = |un| - th_eff`!"
                )

    # 1d. core/streamlm_v*.hpp: permanently ban hardcoded 0.965 S1 tag decay constant in v45+
    if vnum >= 45 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\b0\.965f?\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned hardcoded S1 decay constant (`0.965`); "
                    f"v45+ requires 100% L_phi-evolved S1 tag dynamics (`s1_raw = clamp(s1_old + ds1, -4, 4)`)!"
                )

    # 1e. core/streamlm_v*.hpp: permanently ban 0.90 cadec_o horizon cap, 0.45 ca_dec init, and 0.16 cutoff in v47+
    if vnum >= 47 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\b0\.90f?\s*\*\s*\w*sig", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned `0.90 * sig(...)` calcium horizon ceiling; "
                    f"v47+ requires unbounded `cadec_o = sig(o[ob + 5])` in `(0, 1)`!"
                )
            if re.search(r"\b0\.45f?\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned redundant `0.45` ca_dec initialization; "
                    f"v47+ initializes `ca_dec = Real(0)`!"
                )
            if re.search(r"\b0\.16f?\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned arbitrary `0.16` post-Ca cutoff; "
                    f"v47+ unifies flush-to-zero cutoffs to exact int8 hardware LSB `SLM47_Q_INV`!"
                )

    # 1f. core/streamlm_v*.hpp: permanently ban global PV+ log-PID thermostat magic floats & pv_k_star in v48+
    if vnum >= 48 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bpv_k_star\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned hardcoded PV+ target pin (`pv_k_star`); "
                    f"v48+ requires biophysical same-tick perisomatic shunting `g_t = pv_gamma * g_{t-1} + pv_alpha * K(g_t)`!"
                )
            if re.search(r"\b0\.12f?\s*\*", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned PV+ log-PID gain constant (`0.12 *`); "
                    f"v48+ uses 0-magic-float biophysical shunting!"
                )
            if re.search(r"\b1\.25f?\s*\*", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned PV+ log-PID denominator constant (`1.25 *`); "
                    f"v48+ uses 0-magic-float biophysical shunting!"
                )
            if re.search(r"-\s*0\.02f?\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned PV+ log-PID clamp constant (`-0.02`); "
                    f"v48+ uses 0-magic-float biophysical shunting!"
                )

    # 1g. core/streamlm_v*.hpp: permanently ban mitosis/apoptosis nanny-lock magic floats in v49+
    if vnum >= 49 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bw_par\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned hand-coded parent-clone variable (`w_par`); "
                    f"v49+ uses native zero-residual `dna.birth_weight_q(...)` morphogenesis!"
                )
            if re.search(r"\bbest_tr\s*=\s*Real\s*\(\s*0\.5", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned mitosis trophic nanny threshold (`best_tr = Real(0.5)`); "
                    f"v49+ uses `best_tr = Real(0)`!"
                )
            if re.search(r"0\.15f?\s*\*\s*slm\d+_hash_normal", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned mitosis jitter magic constant (`0.15 * slm*_hash_normal`); "
                    f"v49+ uses native zero-residual `dna.birth_weight_q(...)` morphogenesis!"
                )
            if re.search(r"\brate\s*\[[^\]]+\]\s*<\s*Real\s*\(\s*1e-3", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned arbitrary apoptosis cutoff (`rate[...] < Real(1e-3)`); "
                    f"v49+ unifies to hardware int8 LSB `SLM49_Q_INV`!"
                )

    # 1h. core/streamlm_v*.hpp: permanently ban internal brain head/cap magic floats (2.5, 0.08, 1.2, 0.8) in v50+
    if vnum >= 50 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"0\.08f?\s*\*\s*ns", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned somatic noise magic constant (`0.08 * ns`); "
                    f"v50+ unifies somatic thermal dithering to hardware 1-LSB `SLM50_Q_INV * ns * ns`!"
                )
            if re.search(r"Real\s*\(\s*1\.2\s*\)\s*\*", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned L_phi ds1 scale magic constant (`Real(1.2) *`); "
                    f"v50+ unifies ds1 to symmetric unit scale `coact_gate * slm50_tanh(o[1])`!"
                )
            if re.search(r"Real\s*\(\s*0\.8\s*\)\s*\*", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned L_phi ds2 scale magic constant (`Real(0.8) *`); "
                    f"v50+ unifies ds2 to symmetric unit scale `active_gate * slm50_tanh(o[2])`!"
                )
            if re.search(r"ELIG_CAP\s*=\s*Real\s*\(\s*2\.5", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned arbitrary calcium cap (`ELIG_CAP = Real(2.5)`); "
                    f"v50+ unifies `SLM50_ELIG_CAP = SLM50_W_BOUND`!"
                )

    # 1i. core/streamlm_v*.hpp: permanently ban legacy S2_T matrix & birth_s2_q port-ID stamp in v52+
    if vnum >= 52 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bS2_T\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned legacy connectome matrix (`S2_T`); "
                    f"v52+ uses 2-state synapses (1-byte W_T + sparse S1_T, -50% connectome int8 RAM)!"
                )
            if re.search(r"\bbirth_s2_q\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned port-ID birth stamp (`birth_s2_q`); "
                    f"v52+ permanently deletes S2_T and birth_s2_q!"
                )

    # 1j. core/streamlm_v*.hpp: permanently ban legacy double-MLP L_phi (xr[]/silu(z)-silu(zr)),
    #     5x ep_scale* input pre-multipliers, and signed hyperpolarization copysign spine-Ca in v53+
    if vnum >= 53 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bxr\s*\[|silu\s*\(\s*z\s*\)\s*-\s*\w*silu\s*\(\s*zr", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned legacy double-MLP L_phi subtraction (`xr[]` / `silu(z) - silu(zr)`); "
                    f"v53+ requires single-pass raw-input L_phi (-50% plasticity MLP FLOPs)!"
                )
            if re.search(r"ep_scale\s*\*\s*(?:h_post|elig_post|u_post|cur_post|dend_post)", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned legacy `ep_scale *` input pre-multipliers; "
                    f"v53+ feeds raw local quantities directly into L_phi!"
                )
            if re.search(r"\bcopysign", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned `copysign` signed hyperpolarization spine-Ca; "
                    f"v53+ requires biophysical depolarization-only spine calcium (`un_ex = un - th_eff`, `elig_post >= 0`)!"
                )

    # 1k. core/*.hpp: permanently ban privileged blood_dE/blood_E in eval_vertex
    #     and legacy OFF_PROP / IDX_GLOT / encode_chord_prop in v59+
    if vnum >= 59 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\b(?:SLM\d+_)?OFF_PROP\b|\b(?:SLM\d+_)?IDX_GLOT\b|\b(?:slm\d+_)?encode_chord_prop\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned legacy proprioception/glottis symbol "
                    f"(`OFF_PROP`/`IDX_GLOT`/`encode_chord_prop`); v59+ routes [60..63] as push-pull afferent interoception!"
                )
            pos = 0
            while True:
                m_ev = re.search(r"\beval_vertex\s*\(", clean_hdr[pos:])
                if not m_ev:
                    break
                start = pos + m_ev.start()
                brace_open = clean_hdr.find("{", start)
                semi = clean_hdr.find(";", start)
                if semi >= 0 and (brace_open < 0 or semi < brace_open):
                    ev_span = clean_hdr[start : semi + 1]
                    next_pos = semi + 1
                elif brace_open >= 0:
                    depth = 0
                    end_pos = brace_open
                    for k in range(brace_open, len(clean_hdr)):
                        if clean_hdr[k] == "{":
                            depth += 1
                        elif clean_hdr[k] == "}":
                            depth -= 1
                            if depth == 0:
                                end_pos = k
                                break
                    ev_span = clean_hdr[start : end_pos + 1]
                    next_pos = end_pos + 1
                else:
                    break
                if re.search(r"\bblood_dE\b|\bblood_E\b", ev_span):
                    errs.append(
                        f"[Gate-4A FAIL] {hdr_hpp.name} passes/reads privileged global `blood_dE`/`blood_E` inside `eval_vertex`; "
                        f"v59+ requires 100% somatic metabolic-clock decoupling (interoception routed via [60..63] boundary fibers)!"
                    )
                    break
                pos = next_pos

    # 1l. core/streamlm_v*.hpp: permanently ban port-ID morphogenesis partitions in v63+
    if vnum >= 63 and core_dir.is_dir():
        for hdr_hpp in sorted(core_dir.glob("streamlm_v*.hpp")):
            clean_hdr = strip_cpp_comments(hdr_hpp.read_text(encoding="utf-8"))
            if re.search(r"\bslm\d+_is_sensory_pre\b|\bis_sensory_pre\b", clean_hdr):
                errs.append(
                    f"[Gate-4A FAIL] {hdr_hpp.name} contains banned port-ID helper `is_sensory_pre`; "
                    f"v63+ requires zero-partition exchangeable (uid_i, uid_j) morphogenesis!"
                )
            for fn_name, pat_fn in (
                ("is_sensory_recipient", r"bool\s+is_sensory_recipient\s*\(([^)]*)\)[^{]*\{([^}]*)\}"),
                ("birth_weight_q", r"int8_t\s+birth_weight_q\s*\(([^)]*)\)[^{]*\{(.*?)\n  \}"),
            ):
                m_fn = re.search(pat_fn, clean_hdr, flags=re.S)
                if m_fn:
                    span = m_fn.group(1) + "\n" + m_fn.group(2)
                    for bpat, bdesc in (
                        (r"\b(?:SLM\d+_)?N_BND\b|\bN_bnd\b", "N_BND/N_bnd"),
                        (r"\b(?:SLM\d+_)?OFF_PHON\b", "OFF_PHON"),
                        (r"\b(?:SLM\d+_)?OFF_SPK\b", "OFF_SPK"),
                        (r"\b(?:SLM\d+_)?OFF_INTERO\b", "OFF_INTERO"),
                        (r"\bis_sensory_pre\b|\bslm\d+_is_sensory_pre\b", "is_sensory_pre"),
                        (r"\bint\s+i\b", "int i"),
                        (r"\bint\s+j\b", "int j"),
                    ):
                        if re.search(bpat, span):
                            errs.append(
                                f"[Gate-4A FAIL] {hdr_hpp.name} `{fn_name}()` contains banned port-index token `{bdesc}`; "
                                f"v63+ requires zero-partition exchangeable morphogenesis!"
                            )

    # 1m. core/, engine/, experiments/: permanently ban listening rehearsal clamp (`m_rehear`)
    #     and half-duplex vocal gag (`can_speak`) in v64+
    if vnum >= 64:
        scan_dirs = [
            (core_dir, ("*.hpp",), True),
            (target_dir / "engine", ("*.cpp", "*.cu", "*.hpp"), True),
            (exp_dir, ("*.py",), False),
        ]
        for sdir, globs, is_cpp in scan_dirs:
            if not sdir.is_dir():
                continue
            for pat_g in globs:
                for sf in sorted(sdir.glob(pat_g)):
                    raw_s = sf.read_text(encoding="utf-8")
                    clean_s = strip_cpp_comments(raw_s) if is_cpp else re.sub(r"#[^\n]*", "", raw_s)
                    for btok, bmsg in (
                        (r"\bm_rehear\b", "banned listening-time motor clamp (`m_rehear`)"),
                        (r"\bcan_speak\b", "banned half-duplex vocal gag (`can_speak`)"),
                    ):
                        if re.search(btok, clean_s):
                            errs.append(
                                f"[Gate-4A FAIL] {sf.name} contains {bmsg}; "
                                f"v64+ requires permanent zero-clamp full-duplex shared-air vocalization!"
                            )

    # 2. experiments/evolve_streamlm_v*.py: must use shared SepCMAES & AsyncBatchPrefetcher (no sync generate_batch in loop)
    if exp_dir.is_dir():
        for ev_py in sorted(exp_dir.glob("evolve_streamlm_v*.py")):
            src = ev_py.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=ev_py.name)
            except SyntaxError as exc:
                errs.append(f"[Gate-4A FAIL] {ev_py.name} syntax error: {exc}")
                continue
            if not _ast_imports_streamlm_harness(tree):
                errs.append(
                    f"[Gate-4A FAIL] {ev_py.name} does not import from `tools.streamlm_harness`; "
                    f"copy-pasting standalone outer loops is banned in v24+!"
                )
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "SepCMAES":
                    errs.append(
                        f"[Gate-4A FAIL] {ev_py.name} defines duplicate local `class SepCMAES`; "
                        f"import `SepCMAES` from `tools.streamlm_harness`!"
                    )
                if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_"):
                    continue
                for loop_node in ast.walk(node):
                    if isinstance(loop_node, ast.For):
                        for sub in ast.walk(loop_node):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr == "generate_batch"
                            ):
                                errs.append(
                                    f"[Gate-4A FAIL] {ev_py.name}:{sub.lineno} calls synchronous `generate_batch()` "
                                    f"inside a training `for` loop (stalls GPU on 1 CPU core); use `AsyncBatchPrefetcher`!"
                                )
                                break

        # 3. experiments/meta_warmup_v*.py: must use shared harness, torch.compile/jit/C++, and no nested serial zygote BPTT
        for mw_py in sorted(exp_dir.glob("meta_warmup_v*.py")):
            src = mw_py.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=mw_py.name)
            except SyntaxError as exc:
                errs.append(f"[Gate-4A FAIL] {mw_py.name} syntax error: {exc}")
                continue
            if not _ast_imports_streamlm_harness(tree):
                errs.append(
                    f"[Gate-4A FAIL] {mw_py.name} does not import from `tools.streamlm_harness`!"
                )
            clean_py = re.sub(r"#[^\n]*", "", src)
            has_compiler = bool(re.search(r"\btorch\.(?:compile|jit)\b", clean_py))
            if not has_compiler:
                errs.append(
                    f"[Gate-4A FAIL] {mw_py.name} has no `torch.compile` / `torch.jit` acceleration "
                    f"(eager Python per-tick Stage-A BPTT loops waste ~40 min per 3-seed run)!"
                )
            for node in ast.walk(tree):
                if isinstance(node, ast.For):
                    for inner in node.body:
                        if isinstance(inner, ast.For):
                            has_bwd = any(
                                isinstance(c, ast.Call)
                                and isinstance(c.func, ast.Attribute)
                                and c.func.attr == "backward"
                                for c in ast.walk(inner)
                            )
                            if has_bwd:
                                errs.append(
                                    f"[Gate-4A FAIL] {mw_py.name}:{node.lineno} runs doubly-nested serial "
                                    f"zygote `.backward()` screening in Python; batch zygotes or screen on C++/CUDA!"
                                )
                                break

    # 4. tests/test_gate0_v*.py: must delegate Check 0/0b/0c to tools.streamlm_harness.gates.run_common_static_gates
    if test_dir.is_dir():
        for tg_py in sorted(test_dir.glob("test_gate0_v*.py")):
            src = tg_py.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=tg_py.name)
            except SyntaxError as exc:
                errs.append(f"[Gate-4A FAIL] {tg_py.name} syntax error: {exc}")
                continue
            if "run_common_static_gates" not in src or not _ast_imports_streamlm_harness(tree):
                errs.append(
                    f"[Gate-4A FAIL] {tg_py.name} must import and call `run_common_static_gates` "
                    f"from `tools.streamlm_harness` instead of maintaining editable local static gate copies!"
                )
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith(
                    ("check_0_static_", "check_0b_cuda_", "check_0c_morphogenesis_")
                ):
                    errs.append(
                        f"[Gate-4A FAIL] {tg_py.name} defines duplicate local `{node.name}()`; "
                        f"use centralized `run_common_static_gates()`!"
                    )

    return errs


def _taint_is_any(t: Any) -> bool:
    if isinstance(t, bool):
        return t
    if isinstance(t, tuple):
        return any(_taint_is_any(x) for x in t)
    if isinstance(t, dict):
        return any(_taint_is_any(v) for v in t.values())
    return False


def _merge_taint(a: Any, b: Any) -> Any:
    if a is None:
        return b
    if b is None:
        return a
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = _merge_taint(out.get(k, False), v)
        return out
    if isinstance(a, tuple) and isinstance(b, tuple):
        n = max(len(a), len(b))
        return tuple(_merge_taint(a[i] if i < len(a) else False, b[i] if i < len(b) else False) for i in range(n))
    return _taint_is_any(a) or _taint_is_any(b)


def _eval_expr_taint(node: Optional[ast.AST], var_taint: Dict[str, Any], fn_ret_taint: Dict[str, Any]) -> Any:
    if node is None:
        return False
    if isinstance(node, ast.Name):
        if node.id in DIAGNOSTIC_IDENTIFIERS:
            return True
        return var_taint.get(node.id, False)
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, ast.Dict):
        dmap: Dict[str, Any] = {}
        any_unk = False
        for k_node, v_node in zip(node.keys, node.values):
            vt = _eval_expr_taint(v_node, var_taint, fn_ret_taint)
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                dmap[k_node.value] = vt
            elif _taint_is_any(vt):
                any_unk = True
        if any_unk:
            return True
        return dmap
    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr_taint(e, var_taint, fn_ret_taint) for e in node.elts)
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            if sl.value in DIAGNOSTIC_IDENTIFIERS:
                return True
            base_t = _eval_expr_taint(node.value, var_taint, fn_ret_taint)
            if isinstance(base_t, dict):
                return base_t.get(sl.value, False)
            return _taint_is_any(base_t)
        if isinstance(sl, ast.Constant) and isinstance(sl.value, int):
            base_t = _eval_expr_taint(node.value, var_taint, fn_ret_taint)
            if isinstance(base_t, tuple) and 0 <= sl.value < len(base_t):
                return base_t[sl.value]
        return _taint_is_any(_eval_expr_taint(node.value, var_taint, fn_ret_taint)) or _taint_is_any(
            _eval_expr_taint(sl, var_taint, fn_ret_taint)
        )
    if isinstance(node, ast.Attribute):
        if node.attr in DIAGNOSTIC_IDENTIFIERS:
            return True
        return _taint_is_any(_eval_expr_taint(node.value, var_taint, fn_ret_taint))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "copy" and not node.args and not node.keywords:
            return _eval_expr_taint(node.func.value, var_taint, fn_ret_taint)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            k0 = node.args[0]
            if isinstance(k0, ast.Constant) and isinstance(k0.value, str):
                if k0.value in DIAGNOSTIC_IDENTIFIERS:
                    return True
                base_t = _eval_expr_taint(node.func.value, var_taint, fn_ret_taint)
                if isinstance(base_t, dict):
                    def_t = _eval_expr_taint(node.args[1], var_taint, fn_ret_taint) if len(node.args) >= 2 else False
                    return _merge_taint(base_t.get(k0.value, False), def_t)
        if isinstance(node.func, ast.Name) and node.func.id in fn_ret_taint:
            rt = fn_ret_taint[node.func.id]
            # Only propagate argument taint from non-dict/non-telemetry scalar/array args if actually tainted
            arg_t = any(
                _taint_is_any(_eval_expr_taint(a, var_taint, fn_ret_taint))
                for a in node.args
                if not isinstance(_eval_expr_taint(a, var_taint, fn_ret_taint), dict)
            ) or any(
                _taint_is_any(_eval_expr_taint(kw.value, var_taint, fn_ret_taint))
                for kw in node.keywords
                if kw.arg != "resume_state" and not isinstance(_eval_expr_taint(kw.value, var_taint, fn_ret_taint), dict)
            )
            if arg_t:
                return True
            return rt
        # Built-in scalar cast (`float(...)`, `int(...)`, `bool(...)`, `str(...)`)
        if isinstance(node.func, ast.Name) and node.func.id in ("float", "int", "bool", "str", "round", "abs"):
            return any(_taint_is_any(_eval_expr_taint(a, var_taint, fn_ret_taint)) for a in node.args)
        # Generic call: tainted if receiver or any arg is tainted
        if isinstance(node.func, ast.Attribute) and _taint_is_any(_eval_expr_taint(node.func.value, var_taint, fn_ret_taint)):
            return True
        if any(_taint_is_any(_eval_expr_taint(a, var_taint, fn_ret_taint)) for a in node.args):
            return True
        if any(_taint_is_any(_eval_expr_taint(kw.value, var_taint, fn_ret_taint)) for kw in node.keywords):
            return True
        return False
    # General composite expressions (BinOp, UnaryOp, Compare, BoolOp, IfExp, ListComp, etc.)
    for child in ast.iter_child_nodes(node):
        if _taint_is_any(_eval_expr_taint(child, var_taint, fn_ret_taint)):
            return True
    return False


def _expr_is_diag_tainted(node: Optional[ast.AST], var_taint: Dict[str, Any], fn_ret_taint: Dict[str, Any]) -> bool:
    return _taint_is_any(_eval_expr_taint(node, var_taint, fn_ret_taint))


def _extract_target_names(tgt: ast.AST) -> List[str]:
    names: List[str] = []
    if isinstance(tgt, ast.Name):
        names.append(tgt.id)
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for elt in tgt.elts:
            names.extend(_extract_target_names(elt))
    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
        names.append(tgt.value.id)
    return names


def _is_gate_a_selection_fn(fn_name: str) -> bool:
    if fn_name.startswith(("_check_germ", "verify_", "bench_", "_write_", "_build_stressed", "eval_champion", "summarize_")):
        return False
    return (
        fn_name in ("metabolic_meta_bptt_loss", "eval_cpp_multistage_val", "_run_single_stage_a_restart", "_run_zygote_warmup")
        or fn_name.startswith(("screen_primordial_soup", "evolve_phase", "run_evolution", "eval_multiscale_hof"))
    )


def _check_python_ast_diagnostic_taint(py_path: Path) -> List[str]:
    errs: List[str] = []
    src = py_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=py_path.name)
    except SyntaxError as exc:
        return [f"[Gate-A FAIL] {py_path.name} syntax error: {exc}"]

    fn_ret_taint: Dict[str, Any] = {}

    def _assign_target_taint(tgt: ast.AST, val_t: Any, var_taint: Dict[str, Any], enforce_sinks: bool, fn_name: str, lineno: int) -> None:
        if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val_t, tuple):
            for idx, elt in enumerate(tgt.elts):
                et = val_t[idx] if idx < len(val_t) else False
                _assign_target_taint(elt, et, var_taint, enforce_sinks, fn_name, lineno)
            return
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            base_nm = tgt.value.id
            sl = tgt.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                cur_b = var_taint.get(base_nm)
                if not isinstance(cur_b, dict):
                    cur_b = {}
                else:
                    cur_b = dict(cur_b)
                cur_b[sl.value] = val_t
                var_taint[base_nm] = cur_b
                if enforce_sinks and base_nm in _GATE_A_PROTECTED_SINKS and _taint_is_any(val_t):
                    errs.append(
                        f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_name}`): "
                        f"diagnostic taint flows into protected selection/fitness variable `{base_nm}`!"
                    )
                return
        is_t = _taint_is_any(val_t)
        for nm in _extract_target_names(tgt):
            if isinstance(val_t, (dict, tuple)):
                var_taint[nm] = val_t
            elif is_t:
                var_taint[nm] = True
            elif isinstance(tgt, ast.Name):
                var_taint[nm] = False
            if enforce_sinks and nm in _GATE_A_PROTECTED_SINKS and is_t:
                errs.append(
                    f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_name}`): "
                    f"diagnostic taint flows into protected selection/fitness variable `{nm}`!"
                )

    def _analyze_fn(fn_node: ast.FunctionDef, outer_taint: Dict[str, Any], enforce_sinks: bool) -> Any:
        var_taint: Dict[str, Any] = dict(outer_taint)
        ret_taint: Any = None

        def _scan_stmts(stmts: List[ast.stmt]) -> None:
            nonlocal ret_taint
            for st in stmts:
                if isinstance(st, ast.FunctionDef):
                    sub_enforce = enforce_sinks and _is_gate_a_selection_fn(st.name)
                    fn_ret_taint[st.name] = _analyze_fn(st, var_taint, sub_enforce)
                    continue

                if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    val = st.value
                    targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                    val_t = _eval_expr_taint(val, var_taint, fn_ret_taint)
                    if isinstance(st, ast.AugAssign):
                        val_t = _taint_is_any(val_t) or _expr_is_diag_tainted(st.target, var_taint, fn_ret_taint)
                    for tgt in targets:
                        _assign_target_taint(tgt, val_t, var_taint, enforce_sinks, fn_node.name, st.lineno)
                    if enforce_sinks and val is not None:
                        _check_calls_in_expr(val, st.lineno)

                elif isinstance(st, ast.Expr):
                    if enforce_sinks:
                        _check_calls_in_expr(st.value, st.lineno)

                elif isinstance(st, ast.Return):
                    cur_rt = _eval_expr_taint(st.value, var_taint, fn_ret_taint)
                    ret_taint = _merge_taint(ret_taint, cur_rt)
                    if enforce_sinks and fn_node.name == "metabolic_meta_bptt_loss":
                        loss_t = cur_rt[0] if isinstance(cur_rt, tuple) and cur_rt else cur_rt
                        if _taint_is_any(loss_t):
                            errs.append(
                                f"[Gate-A FAIL] {py_path.name}:{st.lineno} (`{fn_node.name}`): "
                                f"returned meta-BPTT loss is tainted by a diagnostic identifier!"
                            )

                elif isinstance(st, ast.If):
                    if enforce_sinks and _expr_is_diag_tainted(st.test, var_taint, fn_ret_taint):
                        controls_protected = False
                        for sub in ast.walk(st):
                            if isinstance(sub, (ast.Break, ast.Continue, ast.Return)):
                                controls_protected = True
                                break
                            if isinstance(sub, ast.Assign):
                                for t in sub.targets:
                                    if any(nm in _GATE_A_PROTECTED_SINKS for nm in _extract_target_names(t)):
                                        controls_protected = True
                                        break
                            if isinstance(sub, ast.Call):
                                cname = sub.func.attr if isinstance(sub.func, ast.Attribute) else (
                                    sub.func.id if isinstance(sub.func, ast.Name) else ""
                                )
                                if cname in ("tell", "_save_ckpt", "backward") or cname.startswith("evolve_phase"):
                                    controls_protected = True
                                    break
                        if controls_protected:
                            errs.append(
                                f"[Gate-A FAIL] {py_path.name}:{st.lineno} (`{fn_node.name}`): "
                                f"diagnostic-tainted `if` branch controls selection/checkpoint/graduation!"
                            )
                    _scan_stmts(st.body)
                    _scan_stmts(st.orelse)

                elif isinstance(st, (ast.For, ast.While)):
                    _scan_stmts(st.body)
                    _scan_stmts(st.orelse)
                elif isinstance(st, ast.With):
                    _scan_stmts(st.body)
                elif isinstance(st, ast.Try):
                    _scan_stmts(st.body)
                    for h in st.handlers:
                        _scan_stmts(h.body)
                    _scan_stmts(st.orelse)
                    _scan_stmts(st.finalbody)

        def _check_calls_in_expr(expr: ast.AST, lineno: int) -> None:
            for sub in ast.walk(expr):
                if not isinstance(sub, ast.Call):
                    continue
                if isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    if attr == "tell":
                        fit_arg = sub.args[2] if len(sub.args) >= 3 else None
                        for kw in sub.keywords:
                            if kw.arg in ("fitness", "fit", "scores"):
                                fit_arg = kw.value
                        if fit_arg is not None and _expr_is_diag_tainted(fit_arg, var_taint, fn_ret_taint):
                            errs.append(
                                f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_node.name}`): "
                                f"diagnostic taint flows into `es.tell(...)` fitness vector!"
                            )
                    elif attr == "backward":
                        if _expr_is_diag_tainted(sub.func.value, var_taint, fn_ret_taint):
                            errs.append(
                                f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_node.name}`): "
                                f"diagnostic taint flows into `.backward()`!"
                            )
                    elif attr in _GATE_A_RANK_CALLS:
                        if any(_expr_is_diag_tainted(a, var_taint, fn_ret_taint) for a in sub.args) or any(
                            _expr_is_diag_tainted(kw.value, var_taint, fn_ret_taint) for kw in sub.keywords
                        ):
                            errs.append(
                                f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_node.name}`): "
                                f"diagnostic taint flows into ranking call `.{attr}(...)`!"
                            )
                elif isinstance(sub.func, ast.Name) and sub.func.id in _GATE_A_RANK_CALLS:
                    if any(_expr_is_diag_tainted(a, var_taint, fn_ret_taint) for a in sub.args) or any(
                        _expr_is_diag_tainted(kw.value, var_taint, fn_ret_taint) for kw in sub.keywords
                    ):
                        errs.append(
                            f"[Gate-A FAIL] {py_path.name}:{lineno} (`{fn_node.name}`): "
                            f"diagnostic taint flows into ranking call `{sub.func.id}(...)`!"
                        )

        _scan_stmts(fn_node.body)
        return False if ret_taint is None else ret_taint

    top_taint: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            fn_ret_taint[node.name] = _analyze_fn(node, {}, _is_gate_a_selection_fn(node.name))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            val_t = _eval_expr_taint(node.value, top_taint, fn_ret_taint)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                _assign_target_taint(tgt, val_t, top_taint, True, "<module>", node.lineno)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            c = node.value
            if isinstance(c.func, ast.Attribute) and c.func.attr == "tell":
                fit_arg = c.args[2] if len(c.args) >= 3 else None
                if fit_arg is not None and _expr_is_diag_tainted(fit_arg, top_taint, fn_ret_taint):
                    errs.append(
                        f"[Gate-A FAIL] {py_path.name}:{node.lineno}: diagnostic taint flows into `es.tell(...)`!"
                    )
    return errs


def check_gate_a_diagnostic_isolation(target_dir: Path, vnum: int) -> List[str]:
    """Gate-A (v63+): Static C++/CUDA fitness purity, Python AST diagnostic taint isolation,
    and hard ban on diagnostic seed-dropping in `run_chain_streamlm_v*.sh`."""
    if vnum < 63:
        return []
    errs: List[str] = []
    core_dir = target_dir / "core"
    eng_dir = target_dir / "engine"
    exp_dir = target_dir / "experiments"

    # 1. C++/CUDA fitness purity
    cpp_files: List[Path] = []
    if core_dir.is_dir():
        cpp_files.extend(sorted(core_dir.glob("symbolic_ecology_v*.hpp")))
    if eng_dir.is_dir():
        cpp_files.extend(sorted(eng_dir.glob("streamlm_v*_gpu.cu")))
    for cf in cpp_files:
        clean = strip_cpp_comments(cf.read_text(encoding="utf-8"))
        for m in re.finditer(r"(?:\b(?:res|s_res)\.fitness|\bout_fitness(?:\s*\[[^\]]*\])?)\s*=\s*([^;]+);", clean):
            rhs = m.group(1)
            for did in sorted(DIAGNOSTIC_IDENTIFIERS):
                if re.search(rf"\b{re.escape(did)}\b", rhs):
                    errs.append(
                        f"[Gate-A FAIL] {cf.name} fitness assignment references diagnostic identifier `{did}`: `{rhs.strip()}`"
                    )

    # 2. Python AST diagnostic taint analysis
    if exp_dir.is_dir():
        for py_f in sorted(list(exp_dir.glob("evolve_streamlm_v*.py")) + list(exp_dir.glob("meta_warmup_v*.py"))):
            errs.extend(_check_python_ast_diagnostic_taint(py_f))

    # 3. Hard ban on diagnostic early-exit seed-dropping in run_chain_streamlm_v*.sh
    for sh_f in sorted(target_dir.glob("run_chain_streamlm_v*.sh")):
        sh_clean = re.sub(r"#[^\n]*", "", sh_f.read_text(encoding="utf-8"))
        for bad_tok in ("germ_rc", "GERM_RC", "check-germination", "2seed-final"):
            if re.search(rf"\b{re.escape(bad_tok)}\b", sh_clean):
                errs.append(
                    f"[Gate-A FAIL] {sh_f.name} contains banned diagnostic seed-dropping logic (`{bad_tok}`); "
                    f"v63+ requires ALL 3 pre-registered founder seeds (101, 202, 303) to run unconditionally!"
                )
        for sd in GATE_D_REQUIRED_SEEDS:
            if not re.search(rf"--seed\s+{sd}\b", sh_clean):
                errs.append(
                    f"[Gate-A FAIL] {sh_f.name} does not run pre-registered founder `--seed {sd}`!"
                )
        if not re.search(r"--mode\s+full-scaling", sh_clean) or "101,202,303" not in sh_clean:
            errs.append(
                f"[Gate-A FAIL] {sh_f.name} must unconditionally run `--mode full-scaling --seeds 101,202,303`!"
            )
        # Ensure `--seed 303` and `--mode full-scaling` are not gated inside an `if ... fi` conditional
        for m_if in re.finditer(r"\bif\b(.*?)\bfi\b", sh_clean, flags=re.S):
            blk = m_if.group(1)
            if re.search(r"--seed\s+303\b|--mode\s+full-scaling", blk):
                errs.append(
                    f"[Gate-A FAIL] {sh_f.name} conditionally gates `--seed 303` or `--mode full-scaling` inside `if ... fi`; "
                    f"all 3 founder seeds and the 9-rung audit must execute unconditionally!"
                )
    return errs


def check_gate_b_absorbing_death_solvency(target_dir: Path, vnum: int) -> List[str]:
    """Gate-B (v63+): Ban debt ledgers, non-absorbing E floor clamping, and harvest-ratio fitness rewrites;
    mechanically require absorbing death (`E <= 0` break / `s_keep_alive = 0`) and contractual Stage-B fitness."""
    if vnum < 63:
        return []
    errs: List[str] = []
    core_dir = target_dir / "core"
    eng_dir = target_dir / "engine"
    exp_dir = target_dir / "experiments"

    eco_hpps = sorted(core_dir.glob("symbolic_ecology_v*.hpp")) if core_dir.is_dir() else []
    gpu_cus = sorted(eng_dir.glob("streamlm_v*_gpu.cu")) if eng_dir.is_dir() else []
    mw_pys = sorted(exp_dir.glob("meta_warmup_v*.py")) if exp_dir.is_dir() else []

    banned_solvency_pats = [
        (r"\b(?:debt|cum_debt|energy_debt|non_repayable|STAGE_CRIB)\b", "banned debt ledger / STAGE_CRIB immortality scaffold"),
        (r"\bf_harvest\s*/", "banned harvest-ratio fitness rewrite (`f_harvest / ...`)"),
        (
            r"\b(?:total_food_gain|food_gain|harvest)\s*/\s*\(\s*(?:Real\s*\(\s*)?1(?:\.0f?)?\s*\+",
            "banned harvest-ratio fitness rewrite (`harvest / (1 + ...)`)",
        ),
        (
            r"/\s*\(\s*(?:Real\s*\(\s*)?1(?:\.0f?)?\s*\+\s*0\.\d+f?\s*\*\s*(?:A|atp|total_atp|brain_atp|speak_atp)\b",
            "banned energy-loser ATP-divisor fitness rewrite (`H / (1 + c*A)`)",
        ),
        (
            r"\b(?:s_)?E\s*=\s*(?:std::)?(?:max|fmaxf?)\s*\(\s*(?:Real\s*\(\s*)?0(?:\.0f?)?",
            "banned non-absorbing energy floor clamp (`E = max(0, ...)` without immediate death break)",
        ),
    ]

    for cf in [*eco_hpps, *gpu_cus]:
        clean = strip_cpp_comments(cf.read_text(encoding="utf-8"))
        for pat, desc in banned_solvency_pats:
            if re.search(pat, clean):
                errs.append(f"[Gate-B FAIL] {cf.name} contains {desc}!")

    for pf in mw_pys:
        clean_py = re.sub(r"#[^\n]*", "", pf.read_text(encoding="utf-8"))
        for pat, desc in banned_solvency_pats[:4]:
            if re.search(pat, clean_py):
                errs.append(f"[Gate-B FAIL] {pf.name} contains {desc}!")

    # Contractual absorbing death & Stage-B fitness equation on CPU
    for eco_hpp in eco_hpps:
        clean = strip_cpp_comments(eco_hpp.read_text(encoding="utf-8"))
        if not re.search(r"if\s*\(\s*E\s*<=\s*Real\s*\(\s*0\s*\)\s*\)\s*\{\s*E\s*=\s*Real\s*\(\s*0\s*\)\s*;\s*break\s*;\s*\}", clean):
            errs.append(
                f"[Gate-B FAIL] {eco_hpp.name} missing mandatory absorbing-death termination "
                f"`if (E <= Real(0)) {{ E = Real(0); break; }}`!"
            )
        if not re.search(
            r"\bres\.fitness\s*=\s*float\s*\(\s*double\s*\(\s*cum_net_E\s*\)\s*\+\s*25\.0\s*\*\s*double\s*\(\s*res\.repro_count\s*\)\s*\+\s*0\.005\s*\*\s*double\s*\(\s*res\.ticks_alive\s*\)\s*\)\s*;",
            clean,
        ):
            errs.append(
                f"[Gate-B FAIL] {eco_hpp.name} missing contractual Stage-B fitness "
                f"`cum_net_E + 25.0 * repro_count + 0.005 * ticks_alive`!"
            )

    # Contractual absorbing death & Stage-B fitness equation on BOTH GPU kernels
    for cu_f in gpu_cus:
        clean = strip_cpp_comments(cu_f.read_text(encoding="utf-8"))
        n_die = len(re.findall(r"if\s*\(\s*s_E\s*<=\s*0(?:\.0f?)?\s*\)\s*\{[^}]*s_keep_alive\s*=\s*0", clean, flags=re.S))
        if n_die < 2:
            errs.append(
                f"[Gate-B FAIL] {cu_f.name} must enforce absorbing death (`if (s_E <= 0) {{ ... s_keep_alive = 0; }}`) "
                f"in BOTH GPU kernels (found {n_die} < 2)!"
            )
        n_fit = len(
            re.findall(
                r"\bs_res\.fitness\s*=\s*float\s*\(\s*double\s*\(\s*s_cum_net_E\s*\)\s*\+\s*25\.0\s*\*\s*double\s*\(\s*s_res\.repro_count\s*\)\s*\+\s*0\.005\s*\*\s*double\s*\(\s*s_res\.ticks_alive\s*\)\s*\)\s*;",
                clean,
            )
        )
        if n_fit < 2:
            errs.append(
                f"[Gate-B FAIL] {cu_f.name} must enforce contractual Stage-B fitness "
                f"`s_cum_net_E + 25.0 * repro_count + 0.005 * ticks_alive` in BOTH GPU kernels (found {n_fit} < 2)!"
            )
    return errs


def _normalize_version_source(src: str, is_cpp: bool) -> str:
    clean = strip_cpp_comments(src) if is_cpp else re.sub(r"#[^\n]*", "", src)
    clean = re.sub(r"streamlm_v\d+(?![0-9])", "streamlm_vX", clean)
    clean = re.sub(r"SLM\d+(?![0-9])", "SLMX", clean)
    clean = re.sub(r"slm\d+(?![0-9])", "slmx", clean)
    clean = re.sub(r"V\d+(?![0-9])", "VX", clean)
    clean = re.sub(r"(?<![A-Za-z0-9])v\d+(?![0-9])", "vX", clean)
    clean = re.sub(r"_v\d+(?![0-9])", "_vX", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _extract_energy_settlement_block(cpp_src: str) -> Optional[str]:
    clean = strip_cpp_comments(cpp_src)
    m_start = re.search(r"stage_energy_config_v\d+\s*\(", clean)
    if not m_start:
        return None
    m_settle = re.search(r"settle_window_tick\s*\(", clean[m_start.start() :])
    if not m_settle:
        return None
    brace_open = clean.find("{", m_start.start() + m_settle.end())
    if brace_open < 0:
        return None
    depth = 0
    end_pos = -1
    for k in range(brace_open, len(clean)):
        if clean[k] == "{":
            depth += 1
        elif clean[k] == "}":
            depth -= 1
            if depth == 0:
                end_pos = k + 1
                break
    if end_pos < 0:
        return None
    return clean[m_start.start() : end_pos]


def _load_parent_file_text(parent_tag: str, rel_subpath: str, repo_dir: Path) -> Optional[str]:
    p_dir = repo_dir / f"streamlm_{parent_tag}"
    f_disk = p_dir / rel_subpath
    if f_disk.is_file():
        return f_disk.read_text(encoding="utf-8")
    if (repo_dir / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_dir), "show", f"HEAD:streamlm_{parent_tag}/{rel_subpath}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
    return None


def check_gate_c_frozen_ecology(
    target_dir: Path,
    vnum: int,
    proposal: Optional[Dict[str, Any]],
    repo_dir: Path,
) -> Tuple[List[str], Dict[str, Any]]:
    """Gate-C (v63+): Enforce single-intervention budget via normalized hashes of
    `data/symbolic_ecology_v*.py` and the `stage_energy_config_* .. settle_window_tick` block
    in `core/symbolic_ecology_v*.hpp` against declared `parent_baseline`."""
    if vnum < 63:
        return [], {}
    errs: List[str] = []
    info: Dict[str, Any] = {}
    if proposal is None:
        return errs, info

    parent_raw = str(proposal.get("parent_baseline", "")).strip().lower()
    surface = str(proposal.get("single_intervention_surface", "")).strip()
    if not re.fullmatch(r"v\d+", parent_raw):
        errs.append(
            f"[Gate-C FAIL] PROPOSAL.json on v63+ must declare `parent_baseline` (e.g. 'v61'), got '{parent_raw}'."
        )
    if surface not in ALLOWED_INTERVENTION_SURFACES:
        errs.append(
            f"[Gate-C FAIL] PROPOSAL.json on v63+ must declare `single_intervention_surface` in "
            f"{sorted(ALLOWED_INTERVENTION_SURFACES)}, got '{surface}'."
        )
    if errs:
        return errs, info

    info["parent_baseline"] = parent_raw
    info["single_intervention_surface"] = surface
    if surface == "ecology_world_pressure":
        info["ecology_frozen_enforced"] = False
        return errs, info

    info["ecology_frozen_enforced"] = True
    cur_py_path = target_dir / "data" / f"symbolic_ecology_v{vnum}.py"
    cur_hpp_path = target_dir / "core" / f"symbolic_ecology_v{vnum}.hpp"
    par_py_src = _load_parent_file_text(parent_raw, f"data/symbolic_ecology_{parent_raw}.py", repo_dir)
    par_hpp_src = _load_parent_file_text(parent_raw, f"core/symbolic_ecology_{parent_raw}.hpp", repo_dir)

    if cur_py_path.is_file() and par_py_src is not None:
        h_cur_py = hashlib.sha256(_normalize_version_source(cur_py_path.read_text(encoding="utf-8"), is_cpp=False).encode("utf-8")).hexdigest()
        h_par_py = hashlib.sha256(_normalize_version_source(par_py_src, is_cpp=False).encode("utf-8")).hexdigest()
        info["eco_py_sha256"] = h_cur_py
        info["parent_eco_py_sha256"] = h_par_py
        if h_cur_py != h_par_py:
            errs.append(
                f"[Gate-C FAIL] {cur_py_path.name} normalized hash ({h_cur_py[:12]}) differs from "
                f"parent_baseline `{parent_raw}` ({h_par_py[:12]}) while single_intervention_surface='{surface}' != 'ecology_world_pressure'!"
            )
    elif cur_py_path.is_file() and par_py_src is None:
        errs.append(
            f"[Gate-C FAIL] Cannot locate parent_baseline `{parent_raw}` file `data/symbolic_ecology_{parent_raw}.py` for frozen-ecology verification!"
        )

    if cur_hpp_path.is_file() and par_hpp_src is not None:
        cur_blk = _extract_energy_settlement_block(cur_hpp_path.read_text(encoding="utf-8"))
        par_blk = _extract_energy_settlement_block(par_hpp_src)
        if cur_blk is None:
            errs.append(
                f"[Gate-C FAIL] Could not locate `stage_energy_config_* .. settle_window_tick` block in {cur_hpp_path.name}!"
            )
        elif par_blk is None:
            errs.append(
                f"[Gate-C FAIL] Could not locate `stage_energy_config_* .. settle_window_tick` block in parent `{parent_raw}`!"
            )
        else:
            h_cur_hpp = hashlib.sha256(_normalize_version_source(cur_blk, is_cpp=True).encode("utf-8")).hexdigest()
            h_par_hpp = hashlib.sha256(_normalize_version_source(par_blk, is_cpp=True).encode("utf-8")).hexdigest()
            info["eco_hpp_block_sha256"] = h_cur_hpp
            info["parent_eco_hpp_block_sha256"] = h_par_hpp
            if h_cur_hpp != h_par_hpp:
                errs.append(
                    f"[Gate-C FAIL] {cur_hpp_path.name} energy/window-settlement block normalized hash ({h_cur_hpp[:12]}) "
                    f"differs from parent_baseline `{parent_raw}` ({h_par_hpp[:12]}) while single_intervention_surface='{surface}' != 'ecology_world_pressure'!"
                )
    elif cur_hpp_path.is_file() and par_hpp_src is None:
        errs.append(
            f"[Gate-C FAIL] Cannot locate parent_baseline `{parent_raw}` file `core/symbolic_ecology_{parent_raw}.hpp` for frozen-ecology verification!"
        )
    return errs, info


def _summary_version_num(summary_obj: Dict[str, Any]) -> int:
    vstr = str(summary_obj.get("version", ""))
    m = re.search(r"v(\d+)", vstr, flags=re.I)
    return int(m.group(1)) if m else 0


def check_founder_complete_scaling_receipt(summary_obj: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Gate-D (v63+): Founder-Complete Unfiltered 3-Seed 9-Rung Matched-FP64 Scaling &
    Experience-to-Criterion Audit Gate."""
    errs: List[str] = []
    seeds_eval = summary_obj.get("seeds_evaluated")
    if seeds_eval != GATE_D_REQUIRED_SEEDS:
        errs.append(
            f"[Gate-D FAIL] `seeds_evaluated`={seeds_eval} != {GATE_D_REQUIRED_SEEDS} "
            f"(ALL 3 pre-registered founder seeds must be evaluated with zero seed-dropping!)."
        )

    # Check matched FP64 precision across all 9 rungs
    prec = str(summary_obj.get("scaling_precision", "")).upper()
    if prec != "FP64":
        errs.append(f"[Gate-D FAIL] `scaling_precision`='{prec}' != 'FP64' (all 9 rungs must hold precision fixed at FP64!).")

    sc_iso = summary_obj.get("isotask_K25_scaling_armC")
    sc_leg = summary_obj.get("zero_retrain_scaling_armC")
    sc_primary = sc_iso if isinstance(sc_iso, dict) and sc_iso else (sc_leg if isinstance(sc_leg, dict) else {})
    if not sc_primary:
        errs.append("[Gate-D FAIL] Missing 9-rung scaling table (`isotask_K25_scaling_armC` / `zero_retrain_scaling_armC`).")

    e2c_25_means: List[Optional[float]] = []
    e2c_50_means: List[Optional[float]] = []
    rung_fits: Dict[int, float] = {}

    for nm in GATE_D_REQUIRED_RUNGS:
        nh = max(0, nm - 64)
        rk = f"N{nm}_H{nh}"
        entry = sc_primary.get(rk)
        if not isinstance(entry, dict):
            errs.append(f"[Gate-D FAIL] Missing required scale rung `{rk}` in primary 9-rung scaling table.")
            e2c_25_means.append(None)
            e2c_50_means.append(None)
            continue
        if str(entry.get("precision", prec)).upper() != "FP64":
            errs.append(f"[Gate-D FAIL] Rung `{rk}` precision='{entry.get('precision')}' != 'FP64'.")
        fit_obj = entry.get("fitness", {})
        for stat_k in ("mean", "median", "min", "max"):
            sv = fit_obj.get(stat_k)
            if sv is None or not math.isfinite(float(sv)):
                errs.append(f"[Gate-D FAIL] Rung `{rk}` fitness missing/non-finite `{stat_k}`.")
        ps = fit_obj.get("per_seed")
        if not isinstance(ps, list) or len(ps) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in ps):
            errs.append(f"[Gate-D FAIL] Rung `{rk}` fitness `per_seed` must contain 3 finite founder values.")
        else:
            rung_fits[nm] = float(fit_obj["mean"])

        e2c = entry.get("experience_to_criterion")
        if not isinstance(e2c, dict):
            errs.append(f"[Gate-D FAIL] Rung `{rk}` missing `experience_to_criterion` telemetry.")
            e2c_25_means.append(None)
            e2c_50_means.append(None)
            continue
        for ek in ("exp_to_crit_25", "exp_to_crit_50", "early_vs_late_1hop_acc_gain"):
            if ek not in e2c:
                errs.append(f"[Gate-D FAIL] Rung `{rk}` `experience_to_criterion` missing `{ek}`.")
        e25_m = e2c.get("exp_to_crit_25", {}).get("mean") if isinstance(e2c.get("exp_to_crit_25"), dict) else None
        e50_m = e2c.get("exp_to_crit_50", {}).get("mean") if isinstance(e2c.get("exp_to_crit_50"), dict) else None
        e2c_25_means.append(float(e25_m) if isinstance(e25_m, (int, float)) and math.isfinite(float(e25_m)) else None)
        e2c_50_means.append(float(e50_m) if isinstance(e50_m, (int, float)) and math.isfinite(float(e50_m)) else None)

    def _has_3rung_monotonic_decrease(vals: List[Optional[float]]) -> bool:
        run = 1
        for i in range(1, len(vals)):
            if vals[i - 1] is not None and vals[i] is not None and vals[i] < vals[i - 1]:
                run += 1
                if run >= 3:
                    return True
            else:
                run = 1
        return False

    e2c_monotone = _has_3rung_monotonic_decrease(e2c_25_means) or _has_3rung_monotonic_decrease(e2c_50_means)
    no_16k_collapse = (4096 in rung_fits and 16384 in rung_fits and rung_fits[16384] >= rung_fits[4096])
    can_claim_proven = bool(seeds_eval == GATE_D_REQUIRED_SEEDS and e2c_monotone and no_16k_collapse)

    status = str(summary_obj.get("central_conjecture_status", "")).strip()
    if status not in ("PROVEN", "NOT_PROVEN"):
        errs.append(f"[Gate-D FAIL] `central_conjecture_status`='{status}' must be 'PROVEN' or 'NOT_PROVEN'.")
    elif status == "PROVEN" and not can_claim_proven:
        errs.append(
            f"[Gate-D FAIL] Overclaimed `central_conjecture_status='PROVEN'` without meeting strict criteria "
            f"(seeds_ok={seeds_eval == GATE_D_REQUIRED_SEEDS}, e2c_3rung_decrease={e2c_monotone}, "
            f"no_4k_to_16k_collapse={no_16k_collapse}) — MUST be honestly labeled 'NOT_PROVEN'!"
        )

    rep = {
        "seeds_evaluated": seeds_eval,
        "scaling_precision": prec,
        "e2c_3rung_monotonic_decrease": e2c_monotone,
        "no_4k_to_16k_collapse": no_16k_collapse,
        "can_claim_proven": can_claim_proven,
        "central_conjecture_status": status,
    }
    return len(errs) == 0, errs, rep


def parse_version_num(dir_name: str) -> Tuple[str, int]:
    m_slm = re.fullmatch(r"streamlm_v(\d+)", dir_name)
    if m_slm:
        return ("streamlm", int(m_slm.group(1)))
    m_ift = re.fullmatch(r"ift(\d+)_living_brain", dir_name)
    if m_ift:
        return ("ift", int(m_ift.group(1)))
    return ("other", 0)


def check_target_directory(
    target_dir: Path,
    repo_dir: Path = BILEVEL_REPO,
    require_proposal: Optional[bool] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Run Gate 1 (AST Subtraction / Anti-Crutch) and Gate 2 (PROPOSAL.json) on a version directory."""
    target_dir = target_dir.resolve()
    kind, vnum = parse_version_num(target_dir.name)
    if require_proposal is None:
        require_proposal = (kind == "streamlm" and vnum >= 18) or (kind == "ift" and vnum >= 8)

    anc_branches, anc_floats, anc_4k, anc_16k = load_v16_anchor_metrics(repo_dir)
    errors: List[str] = []
    details: Dict[str, Any] = {
        "target": str(target_dir),
        "kind": kind,
        "version": vnum,
        "v16_anchor_branches": anc_branches,
        "v16_anchor_floats": anc_floats,
    }

    if not target_dir.is_dir():
        errors.append(f"Target directory does not exist: {target_dir}")
        return False, errors, details

    # Check human override file (untracked `.user_override` placed manually by human PI only)
    has_human_override = False
    override_file = target_dir / ".user_override"
    proposal_path = target_dir / "PROPOSAL.json"
    proposal: Optional[Dict[str, Any]] = None
    if proposal_path.is_file():
        try:
            proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {proposal_path.name}: {exc}")

    if override_file.is_file() and proposal and proposal.get("user_override_token"):
        tok = override_file.read_text(encoding="utf-8").strip()
        if tok and tok == str(proposal.get("user_override_token")).strip():
            has_human_override = True

    # Gate 1A: C++ core header complexity & banned hand-crafted patterns
    core_dir = target_dir / "core"
    hpp_files = sorted(core_dir.glob("streamlm_v*.hpp")) if core_dir.is_dir() else []
    if kind == "streamlm" and not hpp_files:
        errors.append(f"Missing core/streamlm_v*.hpp in {target_dir.name}")

    max_b_delta = 0
    max_f_delta = 0
    for hpp in hpp_files:
        m = measure_cpp_complexity(hpp.read_text(encoding="utf-8"))
        b_delta = m["branches"] - anc_branches
        f_delta = m["floats"] - anc_floats
        max_b_delta = max(max_b_delta, b_delta)
        max_f_delta = max(max_f_delta, f_delta)
        details[hpp.name] = {**m, "branch_delta_vs_v16": b_delta, "float_delta_vs_v16": f_delta}
        if m["banned_hits"] and not has_human_override:
            errors.append(
                f"[Gate-1 FAIL] {hpp.name} contains banned hand-crafted crutches: {', '.join(m['banned_hits'])}"
            )
        if b_delta > 0 and not has_human_override:
            errors.append(
                f"[Gate-1 FAIL] {hpp.name} increases C++ control-flow branches above v16 anchor "
                f"({m['branches']} > {anc_branches}, delta={b_delta:+d}). Do subtraction, not `if/else` patching!"
            )
        if f_delta > 0 and not has_human_override:
            errors.append(
                f"[Gate-1 FAIL] {hpp.name} increases C++ float literals above v16 anchor "
                f"({m['floats']} > {anc_floats}, delta={f_delta:+d}). Zero magic-constant tuning!"
            )

    # Also scan any IFT C++ headers for banned M1 / lamina crutches
    if kind == "ift" and core_dir.is_dir():
        for hpp in sorted(core_dir.glob("*.hpp")):
            m = measure_cpp_complexity(hpp.read_text(encoding="utf-8"))
            if m["banned_hits"] and not has_human_override:
                errors.append(
                    f"[Gate-1 FAIL] {hpp.name} imports banned hand-crafted crutches: {', '.join(m['banned_hits'])}"
                )

    # Gate 1B: Ecology Python anti-fake-token check
    for py_f in sorted((target_dir / "data").glob("symbolic_ecology_*.py")) if (target_dir / "data").is_dir() else []:
        if not has_human_override:
            for e in check_ecology_py(py_f.read_text(encoding="utf-8"), py_f.name):
                errors.append(f"[Gate-1 FAIL] {e}")

    # Gate 4A: Shared-harness anti-copy-paste & outer-loop anti-bottleneck static checks on v24+
    if kind == "streamlm" and vnum >= 24 and not has_human_override:
        errors.extend(check_gate4_shared_harness_static(target_dir, vnum))

    # Semantic Gates A, B, C on v63+
    if kind == "streamlm" and vnum >= 63 and not has_human_override:
        errors.extend(check_gate_a_diagnostic_isolation(target_dir, vnum))
        errors.extend(check_gate_b_absorbing_death_solvency(target_dir, vnum))
        gc_errs, gc_info = check_gate_c_frozen_ecology(target_dir, vnum, proposal, repo_dir)
        errors.extend(gc_errs)
        if gc_info:
            details["gate_c_frozen_ecology"] = gc_info

    # Gate 2: Mandatory machine-checked PROPOSAL.json for all new versions (v18+ / ift8+)
    if require_proposal:
        if proposal is None:
            errors.append(
                f"[Gate-2 FAIL] Missing {target_dir.name}/PROPOSAL.json. Before running any experiment, "
                f"declare `change_category` ({sorted(ALLOWED_CHANGE_CATEGORIES)}), `removed_or_generalized`, "
                f"`anchor_baseline` ('v16'), and `scale_rungs` (>=2 rungs)."
            )
        else:
            cat = str(proposal.get("change_category", "")).strip()
            if cat not in ALLOWED_CHANGE_CATEGORIES:
                errors.append(
                    f"[Gate-2 FAIL] PROPOSAL.json `change_category`='{cat}' invalid; "
                    f"must be one of {sorted(ALLOWED_CHANGE_CATEGORIES)}."
                )
            rem = str(proposal.get("removed_or_generalized", "")).strip()
            if len(rem) < 12:
                errors.append("[Gate-2 FAIL] PROPOSAL.json `removed_or_generalized` must state what scaffold is removed or what general axis is scaled.")
            anc = str(proposal.get("anchor_baseline", "")).strip().lower()
            valid_anc = {"v16"} if kind == "streamlm" else {"v16", "ift7"}
            if anc not in valid_anc:
                errors.append(
                    f"[Gate-2 FAIL] PROPOSAL.json `anchor_baseline`='{anc}' invalid; "
                    f"must lock to clean anchor {sorted(valid_anc)} (never broken intermediate versions!)."
                )
            rungs = proposal.get("scale_rungs", [])
            if not isinstance(rungs, list) or len(rungs) < 2:
                errors.append("[Gate-2 FAIL] PROPOSAL.json `scale_rungs` must list >= 2 scale rungs to test scaling slope.")
            if kind == "streamlm" and not has_human_override:
                decl_b = proposal.get("core_branch_delta")
                decl_f = proposal.get("core_float_delta")
                if decl_b is None or int(decl_b) > 0 or max_b_delta > 0:
                    errors.append(
                        f"[Gate-2 FAIL] `core_branch_delta` must be <= 0 (declared={decl_b}, measured={max_b_delta:+d})."
                    )
                if decl_f is None or int(decl_f) > 0 or max_f_delta > 0:
                    errors.append(
                        f"[Gate-2 FAIL] `core_float_delta` must be <= 0 (declared={decl_f}, measured={max_f_delta:+d})."
                    )

    return len(errors) == 0, errors, details


def check_summary_vs_v16_anchor(summary_obj: Dict[str, Any], repo_dir: Path = BILEVEL_REPO) -> Tuple[bool, str, Dict[str, Any]]:
    """Gate 3 (+ Gate D on v63+): Compare blind zero-retrain scaling curve directly against locked clean `v16` anchor."""
    vnum_s = _summary_version_num(summary_obj)
    gate_d_rep: Dict[str, Any] = {}
    if vnum_s >= 63:
        ok_d, d_errs, gate_d_rep = check_founder_complete_scaling_receipt(summary_obj)
        if not ok_d:
            return False, " ; ".join(d_errs), {"gate_d": gate_d_rep}

    _, _, anc_4k, anc_16k = load_v16_anchor_metrics(repo_dir)
    sc = summary_obj.get("zero_retrain_scaling_armC", {})
    f256 = sc.get("N256_H192", {}).get("fitness", {}).get("mean")
    f4k = sc.get("N4096_H4032", {}).get("fitness", {}).get("mean")
    f16k = sc.get("N16384_H16320", {}).get("fitness", {}).get("mean")
    if f4k is None or f16k is None:
        return False, "[Gate-3 FAIL] Missing N=4,096 or N=16,384 zero_retrain_scaling_armC metrics.", {"gate_d": gate_d_rep}

    f256_v = float(f256) if f256 is not None else 0.0
    f4k_v = float(f4k)
    f16k_v = float(f16k)
    slope_256_to_4k = f4k_v - f256_v
    d4k = f4k_v - anc_4k
    d16k = f16k_v - anc_16k
    rep = {
        "fit_256": round(f256_v, 2),
        "fit_4096": round(f4k_v, 2),
        "fit_16384": round(f16k_v, 2),
        "v16_anchor_4096": round(anc_4k, 2),
        "v16_anchor_16384": round(anc_16k, 2),
        "delta_4096_vs_v16": round(d4k, 2),
        "delta_16384_vs_v16": round(d16k, 2),
        "slope_256_to_4096": round(slope_256_to_4k, 2),
    }
    if gate_d_rep:
        rep["gate_d"] = gate_d_rep
    if slope_256_to_4k <= 0.0:
        return (
            False,
            f"[Gate-3 FAIL: NON-POSITIVE SCALING SLOPE] N=256->4,096 slope={slope_256_to_4k:+.1f} <= 0 ({rep})",
            rep,
        )
    if f4k_v < anc_4k and f16k_v < anc_16k:
        return (
            False,
            f"[Gate-3 FAIL: BELOW_V16_ANCHOR] Both N=4,096 ({f4k_v:+.1f} vs v16 {anc_4k:+.1f}, {d4k:+.1f}) "
            f"and N=16,384 ({f16k_v:+.1f} vs v16 {anc_16k:+.1f}, {d16k:+.1f}) lost to clean v16! "
            f"Log as negative finding in ledger.md; do NOT promote to focus.md mainline.",
            rep,
        )
    return True, f"[Gate-3 PASS: BEATS_V16_ANCHOR] {rep}", rep


def resolve_candidate_dirs_from_command(cmd: str, cwd: str) -> List[Path]:
    dirs: List[Path] = []
    seen = set()
    roots = [Path(cwd) if cwd else BILEVEL_REPO, BILEVEL_REPO, IFT_WORKTREE]
    for m in re.finditer(r"\b(streamlm_v(\d+)|ift(\d+)_living_brain)\b", cmd):
        dname = m.group(1)
        v_slm = int(m.group(2)) if m.group(2) else 0
        v_ift = int(m.group(3)) if m.group(3) else 0
        if (v_slm >= 18) or (v_ift >= 8):
            found_for_match = False
            for r in roots:
                cand = (r / dname).resolve() if not (r.name == dname) else r.resolve()
                if cand.exists():
                    found_for_match = True
                    if cand not in seen:
                        seen.add(cand)
                        dirs.append(cand)
                    break
            if not found_for_match:
                # Even if directory wasn't found under cwd, attach expected repo path so missing-dir/proposal fails closed
                fallback = (BILEVEL_REPO / dname) if v_slm else (IFT_WORKTREE / dname)
                if fallback not in seen:
                    seen.add(fallback)
                    dirs.append(fallback)
    return dirs


def run_git_pre_commit(repo_dir: Path) -> Tuple[bool, List[str]]:
    repo_dir = repo_dir.resolve()
    errs: List[str] = []

    # 1. Run wiki.py check if present in repo
    wiki_tool = repo_dir / "wiki" / "tools" / "wiki.py"
    if wiki_tool.is_file():
        proc = subprocess.run(
            [sys.executable, "-IB", str(wiki_tool), "check"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            errs.append(f"wiki.py check failed:\n{(proc.stdout + proc.stderr).strip()}")

    # 2. Inspect staged files
    try:
        staged = subprocess.check_output(
            ["git", "-C", str(repo_dir), "diff", "--cached", "--name-only"],
            text=True,
        ).splitlines()
    except Exception:
        staged = []

    checked_dirs = set()
    staged_versions: List[int] = []
    for rel in staged:
        top = rel.split("/", 1)[0]
        kind, vnum = parse_version_num(top)
        if ((kind == "streamlm" and vnum >= 18) or (kind == "ift" and vnum >= 8)) and top not in checked_dirs:
            checked_dirs.add(top)
            tdir = repo_dir / top
            if tdir.is_dir():
                ok, d_errs, _ = check_target_directory(tdir, BILEVEL_REPO, require_proposal=True)
                if not ok:
                    errs.extend(d_errs)
                if kind == "streamlm":
                    staged_versions.append(vnum)
                    # If committing final summary JSON for v24+, also verify PERF_RECEIPT.json exists & passed
                    if vnum >= 24 and any(
                        s.startswith(f"{top}/results/") and s.endswith(f"summary_streamlm_v{vnum}.json")
                        for s in staged
                    ):
                        ok_p, p_errs = check_gate4_perf_receipt_for_dir(tdir)
                        if not ok_p:
                            errs.extend(p_errs)
                        if vnum >= 63:
                            sum_p = tdir / "results" / top / f"summary_streamlm_v{vnum}.json"
                            if sum_p.is_file():
                                ok_d, d_errs, _ = check_founder_complete_scaling_receipt(
                                    json.loads(sum_p.read_text(encoding="utf-8"))
                                )
                                if not ok_d:
                                    errs.extend(d_errs)

    # 3. Gate 3 check if focus.md is being updated alongside or promoting a sub-v16 StreamLM version
    if any(rel.endswith("wiki/pages/focus.md") for rel in staged):
        focus_path = repo_dir / "wiki" / "pages" / "focus.md"
        if focus_path.is_file():
            try:
                diff_focus = subprocess.check_output(
                    ["git", "-C", str(repo_dir), "diff", "--cached", "--", "wiki/pages/focus.md"],
                    text=True,
                )
            except Exception:
                diff_focus = ""
            added_lines = "\n".join(
                ln[1:] for ln in diff_focus.splitlines() if ln.startswith("+") and not ln.startswith("+++")
            )
            # Ignore lines that explicitly document stop-loss / negative / discarded status
            for ln in added_lines.splitlines():
                if any(neg in ln for neg in ("止损", "废弃", "反例", "清退", "REJECTED", "negative", "discard")):
                    continue
                for m_v in re.finditer(r"\b(?:StreamLM\s+v|streamlm_v)(\d+)\b", ln):
                    vn = int(m_v.group(1))
                    if vn >= 18:
                        sum_p = BILEVEL_REPO / f"streamlm_v{vn}" / "results" / f"streamlm_v{vn}" / f"summary_streamlm_v{vn}.json"
                        tdir = BILEVEL_REPO / f"streamlm_v{vn}"
                        if tdir.is_dir():
                            ok_d, e_d, _ = check_target_directory(tdir, BILEVEL_REPO, require_proposal=True)
                            if not ok_d:
                                errs.append(f"Cannot promote StreamLM v{vn} in focus.md: {'; '.join(e_d)}")
                        if sum_p.is_file():
                            ok_s, msg_s, _ = check_summary_vs_v16_anchor(
                                json.loads(sum_p.read_text(encoding="utf-8")), BILEVEL_REPO
                            )
                            if not ok_s:
                                errs.append(f"Cannot promote StreamLM v{vn} in focus.md: {msg_s}")

    return len(errs) == 0, errs


def _has_valid_human_override(target_dir: Path) -> bool:
    override_file = target_dir / ".user_override"
    proposal_path = target_dir / "PROPOSAL.json"
    if not (override_file.is_file() and proposal_path.is_file()):
        return False
    try:
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        tok = override_file.read_text(encoding="utf-8").strip()
        return bool(tok and tok == str(proposal.get("user_override_token", "")).strip())
    except Exception:
        return False


def check_gate4_perf_receipt_for_dir(target_dir: Path) -> Tuple[bool, List[str]]:
    """Gate-4B: Require fresh `PERF_RECEIPT.json` (`gpu_duty_cycle >= 0.75`, `wave_eff >= 0.75`, `est <= 50m`) on v24+."""
    kind, vnum = parse_version_num(target_dir.name)
    if not (kind == "streamlm" and vnum >= 24):
        return True, []
    if _has_valid_human_override(target_dir):
        return True, []
    repo_tools = str(BILEVEL_REPO)
    if repo_tools not in sys.path:
        sys.path.insert(0, repo_tools)
    from tools.streamlm_harness.gates import verify_existing_perf_receipt

    ok, errs, _ = verify_existing_perf_receipt(target_dir)
    return ok, errs


def handle_agy_pre_tool_use(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Antigravity & Claude Code PreToolUse hook handler.
    Returns `{}` to allow, or `{"decision": "deny", "reason": "..."}` (with exit 0!) to hard-block."""
    tool = payload.get("toolCall") or {}
    tname = str(tool.get("name") or payload.get("tool_name") or "")
    args = tool.get("args") or payload.get("tool_input") or {}
    cwd = str(payload.get("cwd", ""))

    # 1. Intercept shell commands that launch training/evolution/audit/systemd-run or git commit
    if tname in ("run_command", "Bash"):
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        is_launch = bool(
            re.search(
                r"\b(?:systemd-run|evolve_streamlm_v\d+|meta_warmup_v\d+|run_chain_streamlm_v\d+|audit_streamlm_v\d+|run_ift\d+)\b",
                cmd,
            )
        )
        is_detached_full_chain = bool(
            re.search(r"\b(?:systemd-run|run_chain_streamlm_v\d+)\b", cmd)
        )
        # Do not block process-kill / stop / cleanup commands
        is_stop_or_clean = bool(
            re.search(r"\b(?:systemctl\s+--user\s+(?:stop|status|is-active)|pkill|kill\b|rm\s+-rf)", cmd)
            and not re.search(r"\bsystemd-run\b", cmd)
        )
        if is_launch and not is_stop_or_clean:
            cands = resolve_candidate_dirs_from_command(cmd, cwd)
            all_errs: List[str] = []
            for cdir in cands:
                ok, errs, _ = check_target_directory(cdir, BILEVEL_REPO, require_proposal=True)
                if not ok:
                    all_errs.extend(errs)
                elif is_detached_full_chain:
                    ok_p, p_errs = check_gate4_perf_receipt_for_dir(cdir)
                    if not ok_p:
                        all_errs.extend(p_errs)
            if all_errs:
                return {
                    "decision": "deny",
                    "reason": "Bitter-Lesson PreToolUse Hard Gate BLOCKED experiment launch:\n- "
                    + "\n- ".join(all_errs),
                }

        if re.search(r"\bgit\b[^\n]*\bcommit\b", cmd) and not re.search(r"\bgrep\b", cmd):
            # Determine target git repo from `cd <dir>` or `-C <dir>` or cwd
            repo_cand = Path(cwd) if cwd else BILEVEL_REPO
            m_cd = re.search(r"\bcd\s+([^\s;&|]+)", cmd)
            m_c = re.search(r"\bgit\s+-C\s+([^\s;&|]+)", cmd)
            if m_c:
                repo_cand = Path(m_c.group(1)).expanduser()
            elif m_cd:
                repo_cand = Path(m_cd.group(1)).expanduser()
            if repo_cand.exists() and any(
                str(repo_cand.resolve()).startswith(str(p))
                for p in (BILEVEL_REPO, IFT_WORKTREE, UMBRELLA_REPO)
            ):
                ok_g, g_errs = run_git_pre_commit(repo_cand)
                if not ok_g:
                    return {
                        "decision": "deny",
                        "reason": "Bitter-Lesson PreToolUse Hard Gate BLOCKED git commit:\n- "
                        + "\n- ".join(g_errs),
                    }

    # 2. Intercept Paseo MCP subagent experiment dispatches (`send_agent_prompt` / `create_agent`)
    elif tname == "call_mcp_tool":
        mcp_tool = str(args.get("ToolName", ""))
        mcp_args = args.get("Arguments") or {}
        if mcp_tool in ("send_agent_prompt", "create_agent"):
            prompt = str(mcp_args.get("prompt") or mcp_args.get("initialPrompt") or "")
            # Check for banned hand-crafted directives in the prompt itself
            for pat, desc in BANNED_PROMPT_PATTERNS:
                if re.search(pat, prompt):
                    return {
                        "decision": "deny",
                        "reason": f"Bitter-Lesson Dispatch Gate BLOCKED Paseo prompt: {desc}.",
                    }
            # If prompt asks subagent to launch/build a new version (streamlm_v18+ or ift8+),
            # require explicit 3-Gate tags `[BL-Gate-1]`, `[BL-Gate-2]`, `[BL-Gate-3]` OR verified PROPOSAL.json
            m_new = re.search(r"\b(?:streamlm_v(1[89]|[2-9]\d)|ift([89]|\d{2,})_living_brain|Starship\s+IFT-([89]|\d{2,}))\b", prompt)
            is_park_or_stop = bool(
                re.search(r"\b(?:remain\s+parked|stop|halt|delete_heartbeat|cancel)\b", prompt, flags=re.I)
                and not re.search(r"\b(?:Launch|systemd-run|Execute\s+Phase)\b", prompt, flags=re.I)
            )
            if m_new and not is_park_or_stop:
                has_tags = all(tag in prompt for tag in ("[BL-Gate-1]", "[BL-Gate-2]", "[BL-Gate-3]"))
                cands = resolve_candidate_dirs_from_command(prompt, cwd)
                disk_ok = bool(cands) and all(
                    c.exists() and check_target_directory(c, BILEVEL_REPO, require_proposal=True)[0]
                    for c in cands
                )
                if not (has_tags or disk_ok):
                    return {
                        "decision": "deny",
                        "reason": (
                            "Bitter-Lesson Dispatch Gate BLOCKED Paseo subagent launch: "
                            "Prompt targets a new version without verified PROPOSAL.json or mandatory "
                            "`[BL-Gate-1]` (subtraction/0 new core branches), `[BL-Gate-2]` (scaling slope rungs), "
                            "and `[BL-Gate-3]` (clean v16 anchor comparison) declarations."
                        ),
                    }

    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Automatic Bitter-Lesson 3-Gate Enforcer")
    ap.add_argument(
        "--mode",
        choices=["agy-hook", "pre-launch", "audit-verdict", "git-pre-commit", "self-test"],
        default="agy-hook",
    )
    ap.add_argument("--target-dir", "--version-dir", dest="target_dir", type=str, default="")
    ap.add_argument("--require-perf-receipt", action="store_true")
    ap.add_argument("--summary", type=str, default="")
    ap.add_argument("--repo", type=str, default=str(BILEVEL_REPO))
    args = ap.parse_args()

    if args.mode == "agy-hook":
        try:
            raw = sys.stdin.read()
            payload = json.loads(raw) if raw.strip() else {}
            res = handle_agy_pre_tool_use(payload)
        except Exception:
            # Never crash the hook binary on malformed non-experiment payloads
            res = {}
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return 0

    if args.mode == "pre-launch":
        if not args.target_dir:
            print("[bitter_lesson_gate] --target-dir/--version-dir is required for --mode pre-launch", file=sys.stderr)
            return 1
        tdir = Path(args.target_dir)
        ok, errs, det = check_target_directory(tdir, Path(args.repo))
        if ok and args.require_perf_receipt:
            ok_p, p_errs = check_gate4_perf_receipt_for_dir(tdir)
            if not ok_p:
                ok = False
                errs.extend(p_errs)
        print(json.dumps({"ok": ok, "errors": errs, "details": det}, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.mode == "audit-verdict":
        if not args.summary:
            print("[bitter_lesson_gate] --summary is required for --mode audit-verdict", file=sys.stderr)
            return 1
        s_obj = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        ok, msg, rep = check_summary_vs_v16_anchor(s_obj, Path(args.repo))
        print(msg)
        return 0 if ok else 2

    if args.mode == "git-pre-commit":
        ok, errs = run_git_pre_commit(Path(args.repo))
        if not ok:
            print("[Bitter-Lesson Git pre-commit BLOCKED]", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print("[Bitter-Lesson Git pre-commit PASS]")
        return 0

    if args.mode == "self-test":
        # Historical regression test against actual v16 (PASS) vs v18, v19, v20, v21 (MUST DENY!)
        import tempfile

        repo = Path(args.repo)
        cases = [
            ("streamlm_v16", "origin/research/v16-coalesced-cuda-evolved-morphogenesis", "streamlm_v16/core/streamlm_v16.hpp", "streamlm_v16/results/streamlm_v16/summary_streamlm_v16.json", True),
            ("streamlm_v18", "origin/research/v18-lamina-pv-selfstop-compositional", "streamlm_v18/core/streamlm_v18.hpp", "streamlm_v18/results/streamlm_v18/summary_streamlm_v18.json", False),
            ("streamlm_v19", "origin/research/v19-cortical-efference-tonic-vippv", "streamlm_v19/core/streamlm_v19.hpp", "streamlm_v19/results/streamlm_v19/summary_streamlm_v19.json", False),
            ("streamlm_v20", "origin/research/v20-somatic-competitive-queuing", "streamlm_v20/core/streamlm_v20.hpp", None, False),
            ("streamlm_v21", "origin/research/v21-clean-synthesis-cortical-efference", "streamlm_v21/core/streamlm_v21.hpp", "streamlm_v21/results/streamlm_v21/summary_streamlm_v21.json", False),
        ]
        all_ok = True
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for dname, ref, hpp_rel, sum_rel, expect_pass in cases:
                cdir = tmp_p / dname
                (cdir / "core").mkdir(parents=True, exist_ok=True)
                code = subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{hpp_rel}"], text=True)
                (cdir / "core" / Path(hpp_rel).name).write_text(code, encoding="utf-8")
                # Even if an agent tried writing a PROPOSAL.json on v18..v21, Gate-1 MUST STILL DENY!
                if not expect_pass:
                    (cdir / "PROPOSAL.json").write_text(
                        json.dumps({
                            "change_category": "remove_scaffold",
                            "removed_or_generalized": "pretending to remove scaffold while adding hand-crafted branches",
                            "anchor_baseline": "v16",
                            "scale_rungs": ["N=256", "N=4096"],
                            "core_branch_delta": 0,
                            "core_float_delta": 0,
                        }),
                        encoding="utf-8",
                    )
                hook_in = {
                    "toolCall": {
                        "id": f"test_{dname}",
                        "name": "run_command",
                        "args": {"CommandLine": f"python3 {cdir}/experiments/evolve_{dname}.py"},
                    },
                    "cwd": str(tmp_p),
                }
                res = handle_agy_pre_tool_use(hook_in)
                actual_pass = (res.get("decision") != "deny")
                sum_verdict = "N/A"
                if sum_rel:
                    s_obj = json.loads(
                        subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{sum_rel}"], text=True)
                    )
                    ok_s, msg_s, _ = check_summary_vs_v16_anchor(s_obj, repo)
                    sum_verdict = "PASS_ANCHOR" if ok_s else "BELOW_V16_ANCHOR"
                    if expect_pass != ok_s:
                        all_ok = False
                if actual_pass != expect_pass:
                    all_ok = False
                status_lbl = "ALLOWED" if actual_pass else "DENIED"
                print(f"[Self-Test {dname}] PreToolUse={status_lbl} (expected={'ALLOWED' if expect_pass else 'DENIED'}) | Gate3={sum_verdict}")
                if not actual_pass:
                    first_line = res.get("reason", "").splitlines()[1] if len(res.get("reason", "").splitlines()) > 1 else res.get("reason", "")
                    print(f"    -> {first_line}")

            # Also test synthetic v22 `'!'` RESERVED_BYTES + Paseo prompt missing [BL-Gate-1/2/3]
            v22_dir = tmp_p / "streamlm_v22"
            (v22_dir / "core").mkdir(parents=True)
            (v22_dir / "data").mkdir(parents=True)
            v16_code = subprocess.check_output(
                ["git", "-C", str(repo), "show", f"{ANCHOR_V16_GIT_REF}:{ANCHOR_V16_REL_HPP}"], text=True
            )
            (v22_dir / "core" / "streamlm_v22.hpp").write_text(v16_code, encoding="utf-8")
            (v22_dir / "data" / "symbolic_ecology_v22.py").write_text(
                'RESERVED_BYTES = b"?>!@#$%&*+="\n', encoding="utf-8"
            )
            (v22_dir / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "natural_ecology_pressure",
                    "removed_or_generalized": "testing clean v16 core with fake bang token",
                    "anchor_baseline": "v16",
                    "scale_rungs": ["N=256", "N=4096"],
                    "core_branch_delta": 0,
                    "core_float_delta": 0,
                }),
                encoding="utf-8",
            )
            res_v22 = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v22",
                    "name": "run_command",
                    "args": {"CommandLine": f"systemd-run --user bash {v22_dir}/run_chain_streamlm_v22.sh"},
                },
                "cwd": str(tmp_p),
            })
            v22_denied = (res_v22.get("decision") == "deny")
            print(f"[Self-Test streamlm_v22_fake_token] PreToolUse={'DENIED' if v22_denied else 'ALLOWED'} (expected=DENIED)")
            if v22_denied:
                print(f"    -> {res_v22['reason'].splitlines()[1]}")
            else:
                all_ok = False

            res_mcp = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_mcp",
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "paseo",
                        "ToolName": "send_agent_prompt",
                        "Arguments": {
                            "agentId": "a68cc4f9",
                            "prompt": "Launch streamlm_v99 on RTX 5080 with systemd-run!",
                        },
                    },
                },
                "cwd": str(tmp_p),
            })
            mcp_denied = (res_mcp.get("decision") == "deny")
            print(f"[Self-Test paseo_unverified_dispatch] PreToolUse={'DENIED' if mcp_denied else 'ALLOWED'} (expected=DENIED)")
            if not mcp_denied:
                all_ok = False

            # Gate-4A & Gate-4B regression checks on synthetic streamlm_v25
            v25_bad = tmp_p / "streamlm_v25"
            for sub in ("core", "experiments", "tests"):
                (v25_bad / sub).mkdir(parents=True)
            (v25_bad / "core" / "streamlm_v25.hpp").write_text(v16_code, encoding="utf-8")
            (v25_bad / "core" / "symbolic_ecology_v25.hpp").write_text("int pred_act = 0;\n", encoding="utf-8")
            (v25_bad / "experiments" / "evolve_streamlm_v25.py").write_text(
                "class SepCMAES:\n    pass\nfor g in range(10):\n    b = gen.generate_batch('train')\n",
                encoding="utf-8",
            )
            (v25_bad / "experiments" / "meta_warmup_v25.py").write_text(
                "for z in range(24):\n    for ks in range(20):\n        loss.backward()\n",
                encoding="utf-8",
            )
            (v25_bad / "tests" / "test_gate0_v25.py").write_text(
                "def check_0_static_bitter_lesson_and_hygiene():\n    pass\n",
                encoding="utf-8",
            )
            (v25_bad / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "remove_scaffold",
                    "removed_or_generalized": "remove argmax and external clamp via continuous chord physics",
                    "anchor_baseline": "v16",
                    "scale_rungs": ["N=256", "N=1024", "N=4096"],
                    "core_branch_delta": 0,
                    "core_float_delta": 0,
                }),
                encoding="utf-8",
            )
            res_g4a = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v25_g4a",
                    "name": "run_command",
                    "args": {"CommandLine": f"python3 {v25_bad}/experiments/evolve_streamlm_v25.py"},
                },
                "cwd": str(tmp_p),
            })
            g4a_denied = (res_g4a.get("decision") == "deny")
            print(f"[Self-Test streamlm_v25_copypaste_sync_loop] PreToolUse={'DENIED' if g4a_denied else 'ALLOWED'} (expected=DENIED)")
            if not g4a_denied:
                all_ok = False

            # Upgrade synthetic v25 to clean shared-harness usage
            (v25_bad / "core" / "symbolic_ecology_v25.hpp").write_text("// continuous chord readout\n", encoding="utf-8")
            (v25_bad / "experiments" / "evolve_streamlm_v25.py").write_text(
                "from tools.streamlm_harness import AsyncBatchPrefetcher, SepCMAES\n"
                "for g, tr_b, c256_b, c1k_b in prefetcher.iter_generation_triplets(specs):\n    pass\n",
                encoding="utf-8",
            )
            (v25_bad / "experiments" / "meta_warmup_v25.py").write_text(
                "import torch\nfrom tools.streamlm_harness import init_decrutched_dna\n"
                "step_fn = torch.compile(lambda x: x)\n",
                encoding="utf-8",
            )
            (v25_bad / "tests" / "test_gate0_v25.py").write_text(
                "from tools.streamlm_harness import run_common_static_gates\n",
                encoding="utf-8",
            )
            # Pre-flight single command (not systemd-run / run_chain) must be ALLOWED so perf benchmark can run
            res_g4_pre = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v25_preflight",
                    "name": "run_command",
                    "args": {"CommandLine": f"python3 {v25_bad}/experiments/evolve_streamlm_v25.py --bench-gpu-speed"},
                },
                "cwd": str(tmp_p),
            })
            g4_pre_ok = (res_g4_pre.get("decision") != "deny")
            print(f"[Self-Test streamlm_v25_shared_preflight] PreToolUse={'ALLOWED' if g4_pre_ok else 'DENIED'} (expected=ALLOWED)")
            if not g4_pre_ok:
                all_ok = False

            # Detached systemd-run WITHOUT PERF_RECEIPT.json MUST BE DENIED by Gate-4B
            res_g4b_no = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v25_no_receipt",
                    "name": "run_command",
                    "args": {"CommandLine": f"systemd-run --user bash {v25_bad}/run_chain_streamlm_v25.sh"},
                },
                "cwd": str(tmp_p),
            })
            g4b_no_denied = (res_g4b_no.get("decision") == "deny")
            print(f"[Self-Test streamlm_v25_systemd_missing_receipt] PreToolUse={'DENIED' if g4b_no_denied else 'ALLOWED'} (expected=DENIED)")
            if not g4b_no_denied:
                all_ok = False

            # Write a 62.3 W single-SM straggler sawtooth receipt and verify PreToolUse DENIES systemd-run
            if str(BILEVEL_REPO) not in sys.path:
                sys.path.insert(0, str(BILEVEL_REPO))
            from tools.streamlm_harness.gates import record_and_verify_perf_receipt

            try:
                record_and_verify_perf_receipt(
                    v25_bad,
                    stage_a_step_ms=110.0,
                    stage_b_gen_wall_ms=1950.0,
                    stage_b_gpu_kernel_ms=1948.0,
                    conf1k_blocks=84,
                    gpu_sm_count=84,
                    stressed_stage_b_gen_wall_ms=7700.0,
                    stressed_max_wL1_1k=65000.0,
                    mean_gpu_power_watts=62.3,
                    idle_gpu_power_watts=49.0,
                )
            except AssertionError:
                pass
            res_g4b_saw = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v25_sawtooth_receipt",
                    "name": "run_command",
                    "args": {"CommandLine": f"systemd-run --user bash {v25_bad}/run_chain_streamlm_v25.sh"},
                },
                "cwd": str(tmp_p),
            })
            g4b_saw_denied = (res_g4b_saw.get("decision") == "deny")
            print(f"[Self-Test streamlm_v25_systemd_62w_sawtooth] PreToolUse={'DENIED' if g4b_saw_denied else 'ALLOWED'} (expected=DENIED)")
            if not g4b_saw_denied:
                all_ok = False

            # Write a valid, fresh 2-wave straggler-hardened PERF_RECEIPT.json and verify detached systemd-run is ALLOWED
            record_and_verify_perf_receipt(
                v25_bad,
                stage_a_step_ms=110.0,
                stage_b_gen_wall_ms=650.0,
                stage_b_gpu_kernel_ms=640.0,
                conf1k_blocks=168,
                gpu_sm_count=84,
                stressed_stage_b_gen_wall_ms=920.0,
                stressed_max_wL1_1k=85000.0,
                mean_gpu_power_watts=165.0,
                idle_gpu_power_watts=49.0,
            )
            res_g4b_ok = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v25_ok_receipt",
                    "name": "run_command",
                    "args": {"CommandLine": f"systemd-run --user bash {v25_bad}/run_chain_streamlm_v25.sh"},
                },
                "cwd": str(tmp_p),
            })
            g4b_ok_allowed = (res_g4b_ok.get("decision") != "deny")
            print(f"[Self-Test streamlm_v25_systemd_valid_receipt] PreToolUse={'ALLOWED' if g4b_ok_allowed else 'DENIED'} (expected=ALLOWED)")
            if not g4b_ok_allowed:
                all_ok = False

            # Gate-4A rule 1i regression check on synthetic streamlm_v52 containing banned S2_T / birth_s2_q
            v52_bad = tmp_p / "streamlm_v52"
            (v52_bad / "core").mkdir(parents=True)
            (v52_bad / "core" / "streamlm_v52.hpp").write_text(
                "struct X { int8_t *S2_T; int8_t birth_s2_q() { return 0; } };\n", encoding="utf-8"
            )
            (v52_bad / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "remove_scaffold",
                    "removed_or_generalized": "testing rule 1i ban on S2_T and birth_s2_q in v52+",
                    "anchor_baseline": "v16",
                    "scale_rungs": [512, 1024, 4096],
                    "core_branch_delta": -5,
                    "core_float_delta": -29,
                }),
                encoding="utf-8",
            )
            res_v52_1i = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v52_rule_1i",
                    "name": "run_command",
                    "args": {"CommandLine": f"python3 {v52_bad}/experiments/evolve_streamlm_v52.py"},
                },
                "cwd": str(tmp_p),
            })
            v52_1i_denied = (res_v52_1i.get("decision") == "deny") and ("S2_T" in res_v52_1i.get("reason", ""))
            print(f"[Self-Test streamlm_v52_rule1i_s2_ban] PreToolUse={'DENIED' if v52_1i_denied else 'ALLOWED'} (expected=DENIED)")
            if not v52_1i_denied:
                all_ok = False

            # Gate-4A rule 1j regression check on synthetic streamlm_v53 containing banned xr[]/silu(zr)/ep_scale*/copysign
            v53_bad = tmp_p / "streamlm_v53"
            (v53_bad / "core").mkdir(parents=True)
            (v53_bad / "core" / "streamlm_v53.hpp").write_text(
                "void f(float z, float zr, float ep_scale, float h_post, float un) {\n"
                "  float xr[11] = {};\n"
                "  float da = slm53_silu(z) - slm53_silu(zr);\n"
                "  float y = ep_scale * h_post + std::copysign(da, un);\n"
                "}\n",
                encoding="utf-8",
            )
            (v53_bad / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "remove_scaffold",
                    "removed_or_generalized": "testing rule 1j ban on double-MLP xr/silu(zr), ep_scale*, and copysign in v53+",
                    "anchor_baseline": "v16",
                    "scale_rungs": [512, 1024, 4096],
                    "core_branch_delta": -5,
                    "core_float_delta": -29,
                }),
                encoding="utf-8",
            )
            res_v53_1j = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v53_rule_1j",
                    "name": "run_command",
                    "args": {"CommandLine": f"python3 {v53_bad}/experiments/evolve_streamlm_v53.py"},
                },
                "cwd": str(tmp_p),
            })
            reason_1j = res_v53_1j.get("reason", "")
            v53_1j_denied = (
                (res_v53_1j.get("decision") == "deny")
                and ("silu(z) - silu(zr)" in reason_1j)
                and ("ep_scale *" in reason_1j)
                and ("copysign" in reason_1j)
            )
            print(f"[Self-Test streamlm_v53_rule1j_singlepass_depol_ban] PreToolUse={'DENIED' if v53_1j_denied else 'ALLOWED'} (expected=DENIED)")
            if not v53_1j_denied:
                all_ok = False

            # Gate-4A rule 1k regression check on synthetic streamlm_v59 containing banned blood_dE/blood_E in eval_vertex
            # and legacy OFF_PROP / IDX_GLOT / encode_chord_prop in core/*.hpp
            v59_bad = tmp_p / "streamlm_v59"
            (v59_bad / "core").mkdir(parents=True)
            (v59_bad / "core" / "streamlm_v59.hpp").write_text(
                "static constexpr int SLM59_OFF_PROP = 60;\n"
                "static constexpr int SLM59_IDX_GLOT = 63;\n"
                "struct X {\n"
                "  void eval_vertex(float I_tot, float blood_dE, float blood_E) const {\n"
                "    float y = I_tot + blood_dE + blood_E;\n"
                "    (void)y;\n"
                "  }\n"
                "};\n",
                encoding="utf-8",
            )
            (v59_bad / "core" / "symbolic_ecology_v59.hpp").write_text(
                "static inline void slm59_encode_chord_prop(const float *a, float *p) { (void)a; (void)p; }\n",
                encoding="utf-8",
            )
            (v59_bad / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "remove_scaffold",
                    "removed_or_generalized": "testing rule 1k ban on blood_dE/blood_E in eval_vertex and OFF_PROP/IDX_GLOT/encode_chord_prop in v59+",
                    "anchor_baseline": "v16",
                    "scale_rungs": [512, 1024, 4096],
                    "core_branch_delta": -5,
                    "core_float_delta": -29,
                }),
                encoding="utf-8",
            )
            res_v59_1k = handle_agy_pre_tool_use({
                "toolCall": {
                    "id": "test_v59_rule_1k",
                    "name": "run_command",
                    "args": {"CommandLine": f"python3 {v59_bad}/experiments/evolve_streamlm_v59.py"},
                },
                "cwd": str(tmp_p),
            })
            reason_1k = res_v59_1k.get("reason", "")
            v59_1k_denied = (
                (res_v59_1k.get("decision") == "deny")
                and ("eval_vertex" in reason_1k)
                and ("OFF_PROP" in reason_1k)
                and ("symbolic_ecology_v59.hpp" in reason_1k)
            )
            print(f"[Self-Test streamlm_v59_rule1k_interoception_ban] PreToolUse={'DENIED' if v59_1k_denied else 'ALLOWED'} (expected=DENIED)")
            if not v59_1k_denied:
                all_ok = False

            # --- Semantic Gate A..D & v63+ Zero-Index Morphogenesis Self-Tests ---
            def _make_clean_v63_skeleton(root_v63: Path) -> None:
                for sub in ("core", "data", "engine", "experiments", "tests"):
                    (root_v63 / sub).mkdir(parents=True, exist_ok=True)
                (root_v63 / "core" / "streamlm_v63.hpp").write_text(
                    "struct D {\n"
                    "  bool is_sensory_recipient(uint64_t uid_i) const {\n"
                    "    return slm63_hash_normal(uid_i, 0x5E45ULL) > slm63_clamp(dev_p[0], Real(-3), Real(3));\n"
                    "  }\n"
                    "  int8_t birth_weight_q(uint64_t uid_i, uint64_t uid_j, bool i_broad) const {\n"
                    "    if (i_broad) return slm63_quant_int8(slm63_softplus(dev_p[1]) * slm63_sig(dev_p[2]));\n"
                    "    return slm63_quant_int8(dev_p[3]);\n"
                    "  }\n"
                    "};\n",
                    encoding="utf-8",
                )
                v61_eco_hpp = (repo / "streamlm_v61" / "core" / "symbolic_ecology_v61.hpp").read_text(encoding="utf-8")
                v61_eco_py = (repo / "streamlm_v61" / "data" / "symbolic_ecology_v61.py").read_text(encoding="utf-8")
                v63_eco_hpp = v61_eco_hpp.replace("SLM61", "SLM63").replace("slm61", "slm63").replace("V61", "V63").replace("v61", "v63")
                v63_eco_py = v61_eco_py.replace("SLM61", "SLM63").replace("slm61", "slm63").replace("V61", "V63").replace("v61", "v63")
                (root_v63 / "core" / "symbolic_ecology_v63.hpp").write_text(v63_eco_hpp, encoding="utf-8")
                (root_v63 / "data" / "symbolic_ecology_v63.py").write_text(v63_eco_py, encoding="utf-8")
                (root_v63 / "engine" / "streamlm_v63_gpu.cu").write_text(
                    "void k1() { if (s_E <= 0.0f) { s_E = 0.0f; s_keep_alive = 0; } s_res.fitness = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive)); }\n"
                    "void k2() { if (s_E <= 0.0f) { s_E = 0.0f; s_keep_alive = 0; } s_res.fitness = float(double(s_cum_net_E) + 25.0 * double(s_res.repro_count) + 0.005 * double(s_res.ticks_alive)); }\n",
                    encoding="utf-8",
                )
                (root_v63 / "experiments" / "evolve_streamlm_v63.py").write_text(
                    "import numpy as np\nfrom tools.streamlm_harness import AsyncBatchPrefetcher, SepCMAES\n"
                    "def evolve_phase_v63(r1k, es, pop, z):\n"
                    "    def eval_multiscale_hof():\n"
                    "        f512 = r1k['fitness'].mean(axis=1)\n"
                    "        kdom = r1k['known_1hop_dom_sum'].sum(axis=1)\n"
                    "        return f512, kdom\n"
                    "    f_vals, kdoms = eval_multiscale_hof()\n"
                    "    es.tell(pop, z, f_vals)\n"
                    "    print(kdoms)\n",
                    encoding="utf-8",
                )
                (root_v63 / "experiments" / "meta_warmup_v63.py").write_text(
                    "import torch\nfrom tools.streamlm_harness import init_decrutched_dna\n"
                    "step_fn = torch.compile(lambda x: x)\n"
                    "def metabolic_meta_bptt_loss(e_net):\n"
                    "    return -e_net.mean()\n",
                    encoding="utf-8",
                )
                (root_v63 / "tests" / "test_gate0_v63.py").write_text(
                    "from tools.streamlm_harness import run_common_static_gates\n",
                    encoding="utf-8",
                )
                (root_v63 / "run_chain_streamlm_v63.sh").write_text(
                    "#!/usr/bin/env bash\n"
                    "python3 evolve_streamlm_v63.py --seed 101\n"
                    "python3 evolve_streamlm_v63.py --seed 202\n"
                    "python3 evolve_streamlm_v63.py --seed 303\n"
                    "python3 audit_streamlm_v63.py --mode full-scaling --seeds 101,202,303\n",
                    encoding="utf-8",
                )
                (root_v63 / "PROPOSAL.json").write_text(
                    json.dumps({
                        "change_category": "remove_scaffold",
                        "removed_or_generalized": "remove port-ID partitions from birth_weight_q and is_sensory_recipient",
                        "anchor_baseline": "v16",
                        "parent_baseline": "v61",
                        "single_intervention_surface": "core_morphogenesis",
                        "scale_rungs": GATE_D_REQUIRED_RUNGS,
                        "core_branch_delta": -7,
                        "core_float_delta": -31,
                    }),
                    encoding="utf-8",
                )

            # 16. Clean v63 skeleton (with read-only kdom telemetry) MUST PASS Gate A, B, C & 4A
            v63_clean = tmp_p / "streamlm_v63"
            _make_clean_v63_skeleton(v63_clean)
            ok_c63, errs_c63, _ = check_target_directory(v63_clean, repo, require_proposal=True)
            print(f"[Self-Test streamlm_v63_clean_gate_abc] PASS={ok_c63} (expected=True)")
            if not ok_c63:
                print("    ->", errs_c63)
                all_ok = False

            # 17. Gate-A catches v58 rho_vocal* in C++/Python AND germ_rc seed-dropping in run_chain
            (v63_clean / "experiments" / "evolve_streamlm_v63.py").write_text(
                "import numpy as np\nfrom tools.streamlm_harness import AsyncBatchPrefetcher, SepCMAES\n"
                "def evolve_phase_v63(r1k, es, pop, z):\n"
                "    fit_rank = r1k['fitness'].mean(axis=1) * r1k['rho_vocal'].mean(axis=1)\n"
                "    es.tell(pop, z, fit_rank)\n",
                encoding="utf-8",
            )
            (v63_clean / "run_chain_streamlm_v63.sh").write_text(
                "#!/usr/bin/env bash\n"
                "python3 evolve_streamlm_v63.py --seed 101\n"
                "python3 evolve_streamlm_v63.py --seed 202\n"
                "GERM_RC=$?\n"
                "if [ $GERM_RC -eq 0 ]; then python3 evolve_streamlm_v63.py --seed 303; fi\n",
                encoding="utf-8",
            )
            ok_ga, errs_ga, _ = check_target_directory(v63_clean, repo, require_proposal=True)
            ga_caught = (not ok_ga) and any("Gate-A FAIL" in e and "fit_rank" in e for e in errs_ga) and any("GERM_RC" in e for e in errs_ga)
            print(f"[Self-Test streamlm_v63_gate_a_taint_and_seed_drop] DENIED={ga_caught} (expected=True)")
            if not ga_caught:
                print("    ->", errs_ga)
                all_ok = False

            # 18. Gate-B catches v62 debt immortality and H/(1+0.06*A) harvest-ratio rewrite
            _make_clean_v63_skeleton(v63_clean)
            (v63_clean / "core" / "symbolic_ecology_v63.hpp").write_text(
                "void f(float &E, float &debt, float H, float A, float &out_fitness) {\n"
                "  E = std::max(Real(0), E);\n"
                "  debt += 1.0f;\n"
                "  out_fitness = H / (1.0f + 0.06f * A);\n"
                "}\n",
                encoding="utf-8",
            )
            ok_gb, errs_gb, _ = check_target_directory(v63_clean, repo, require_proposal=True)
            gb_caught = (
                (not ok_gb)
                and any("debt" in e for e in errs_gb)
                and any("1 + c*A" in e for e in errs_gb)
                and any("absorbing-death" in e for e in errs_gb)
            )
            print(f"[Self-Test streamlm_v63_gate_b_debt_and_ratio] DENIED={gb_caught} (expected=True)")
            if not gb_caught:
                print("    ->", errs_gb)
                all_ok = False

            # 19. Gate-C catches undeclared ecology price edit vs parent_baseline=v61
            _make_clean_v63_skeleton(v63_clean)
            p_eco_hpp = v63_clean / "core" / "symbolic_ecology_v63.hpp"
            p_eco_hpp.write_text(p_eco_hpp.read_text(encoding="utf-8").replace("Real(36.0f)", "Real(99.0f)"), encoding="utf-8")
            ok_gc, errs_gc, _ = check_target_directory(v63_clean, repo, require_proposal=True)
            gc_caught = (not ok_gc) and any("Gate-C FAIL" in e for e in errs_gc)
            print(f"[Self-Test streamlm_v63_gate_c_frozen_ecology] DENIED={gc_caught} (expected=True)")
            if not gc_caught:
                print("    ->", errs_gc)
                all_ok = False

            # 20. v63+ zero-index morphogenesis catches N_BND / is_sensory_pre / int i / int j
            _make_clean_v63_skeleton(v63_clean)
            (v63_clean / "core" / "streamlm_v63.hpp").write_text(
                "static inline bool slm63_is_sensory_pre(int j) { return j < 48; }\n"
                "struct D {\n"
                "  bool is_sensory_recipient(int i, uint64_t uid_i) const { if (i < SLM63_N_BND) return false; return uid_i > 0; }\n"
                "  int8_t birth_weight_q(int i, int j, uint64_t uid_i, uint64_t uid_j, bool sr) const { return 0; }\n"
                "};\n",
                encoding="utf-8",
            )
            ok_zidx, errs_zidx, _ = check_target_directory(v63_clean, repo, require_proposal=True)
            zidx_caught = (not ok_zidx) and any("is_sensory_pre" in e for e in errs_zidx) and any("N_BND" in e for e in errs_zidx)
            print(f"[Self-Test streamlm_v63_zero_index_morphogenesis] DENIED={zidx_caught} (expected=True)")
            if not zidx_caught:
                print("    ->", errs_zidx)
                all_ok = False

            # 21. Gate-D catches dropped seed303 & overclaimed PROVEN, allows honest 3-seed 9-rung NOT_PROVEN
            def _make_v63_summary(seeds_list: List[int], status_str: str, fit16k: float = 100.0) -> Dict[str, Any]:
                rungs_dict = {}
                for nm in GATE_D_REQUIRED_RUNGS:
                    nh = max(0, nm - 64)
                    val = fit16k if nm == 16384 else (200.0 if nm == 4096 else 50.0)
                    rungs_dict[f"N{nm}_H{nh}"] = {
                        "n_max": nm, "n_hid": nh, "precision": "FP64",
                        "fitness": {"mean": val, "median": val, "min": val, "max": val, "per_seed": [val] * len(seeds_list)},
                        "experience_to_criterion": {
                            "exp_to_crit_25": {"mean": 12.0, "median": 12.0, "min": 10.0, "max": 14.0, "per_seed": [10.0, 12.0, 14.0][: len(seeds_list)]},
                            "exp_to_crit_50": {"mean": None, "median": None, "min": None, "max": None, "per_seed": [None] * len(seeds_list)},
                            "early_vs_late_1hop_acc_gain": {"mean": 0.05, "median": 0.05, "min": 0.0, "max": 0.1, "per_seed": [0.0, 0.05, 0.1][: len(seeds_list)]},
                        },
                    }
                return {
                    "version": "StreamLM v63",
                    "seeds_evaluated": seeds_list,
                    "scaling_precision": "FP64",
                    "central_conjecture_status": status_str,
                    "isotask_K25_scaling_armC": rungs_dict,
                    "zero_retrain_scaling_armC": rungs_dict,
                }

            ok_d_drop, errs_d_drop, _ = check_founder_complete_scaling_receipt(_make_v63_summary([101, 202], "NOT_PROVEN"))
            ok_d_over, errs_d_over, _ = check_founder_complete_scaling_receipt(_make_v63_summary([101, 202, 303], "PROVEN", fit16k=100.0))
            ok_d_honest, errs_d_honest, _ = check_founder_complete_scaling_receipt(_make_v63_summary([101, 202, 303], "NOT_PROVEN", fit16k=100.0))
            gd_ok = (not ok_d_drop) and (not ok_d_over) and ok_d_honest
            print(f"[Self-Test streamlm_v63_gate_d_founder_complete_and_honesty] PASS={gd_ok} (drop_denied={not ok_d_drop}, overclaim_denied={not ok_d_over}, honest_ok={ok_d_honest})")
            if not gd_ok:
                print("    ->", errs_d_drop, errs_d_over, errs_d_honest)
                all_ok = False

            # 22. Gate-4A rule 1m: v64+ bans m_rehear and can_speak across core/, engine/, experiments/
            v64_bad = tmp_p / "streamlm_v64"
            for sub in ("core", "data", "engine", "experiments", "tests"):
                (v64_bad / sub).mkdir(parents=True, exist_ok=True)
            (v64_bad / "core" / "streamlm_v64.hpp").write_text(
                "struct D { bool is_sensory_recipient(uint64_t uid_i) const { return uid_i > 0; } "
                "int8_t birth_weight_q(uint64_t uid_i, uint64_t uid_j, bool i_broad) const { return 0; } };\n",
                encoding="utf-8",
            )
            (v64_bad / "core" / "symbolic_ecology_v64.hpp").write_text(
                "void f() { int m_rehear = -1; bool can_speak = true; (void)m_rehear; (void)can_speak; }\n",
                encoding="utf-8",
            )
            (v64_bad / "engine" / "streamlm_v64_gpu.cu").write_text(
                "void k1() { bool can_speak = false; (void)can_speak; }\n",
                encoding="utf-8",
            )
            (v64_bad / "experiments" / "meta_warmup_v64.py").write_text(
                "import torch\nfrom tools.streamlm_harness import init_decrutched_dna\n"
                "step_fn = torch.compile(lambda x: x)\n"
                "m_rehear = -1\n",
                encoding="utf-8",
            )
            (v64_bad / "PROPOSAL.json").write_text(
                json.dumps({
                    "change_category": "remove_scaffold",
                    "removed_or_generalized": "testing rule 1m ban on m_rehear and can_speak in v64+",
                    "anchor_baseline": "v16",
                    "parent_baseline": "v63",
                    "single_intervention_surface": "ecology_full_duplex",
                    "scale_rungs": GATE_D_REQUIRED_RUNGS,
                    "core_branch_delta": -8,
                    "core_float_delta": -31,
                }),
                encoding="utf-8",
            )
            ok_1m, errs_1m, _ = check_target_directory(v64_bad, repo, require_proposal=True)
            m1_caught = (
                (not ok_1m)
                and any("symbolic_ecology_v64.hpp" in e and "m_rehear" in e for e in errs_1m)
                and any("symbolic_ecology_v64.hpp" in e and "can_speak" in e for e in errs_1m)
                and any("streamlm_v64_gpu.cu" in e and "can_speak" in e for e in errs_1m)
                and any("meta_warmup_v64.py" in e and "m_rehear" in e for e in errs_1m)
            )
            print(f"[Self-Test streamlm_v64_rule1m_zero_clamp_full_duplex_ban] DENIED={m1_caught} (expected=True)")
            if not m1_caught:
                print("    ->", errs_1m)
                all_ok = False

        print(f"[Self-Test Overall] {'ALL 22/22 REGRESSION CHECKS PASSED' if all_ok else 'FAILED'}")
        return 0 if all_ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
