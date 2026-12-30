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
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    """Gate 3: Compare blind zero-retrain scaling curve directly against locked clean `v16` anchor."""
    _, _, anc_4k, anc_16k = load_v16_anchor_metrics(repo_dir)
    sc = summary_obj.get("zero_retrain_scaling_armC", {})
    f256 = sc.get("N256_H192", {}).get("fitness", {}).get("mean")
    f4k = sc.get("N4096_H4032", {}).get("fitness", {}).get("mean")
    f16k = sc.get("N16384_H16320", {}).get("fitness", {}).get("mean")
    if f4k is None or f16k is None:
        return False, "[Gate-3 FAIL] Missing N=4,096 or N=16,384 zero_retrain_scaling_armC metrics.", {}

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

        print(f"[Self-Test Overall] {'ALL 15/15 REGRESSION CHECKS PASSED' if all_ok else 'FAILED'}")
        return 0 if all_ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
