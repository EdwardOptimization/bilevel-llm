"""
Shared Non-Editable Static Gate-0 Checks & End-to-End Performance Receipt Enforcer
(`tools/streamlm_harness/gates.py`).

Centralizes Check 0 / 0b / 0c and `PERF_RECEIPT.json` validation so individual
`streamlm_v25+` folders cannot silently omit or weaken engineering & Bitter-Lesson checks.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .gpu_wave import compute_sm_wave_metrics

PERF_THRESHOLDS: Dict[str, float] = {
    "min_gpu_duty_cycle": 0.75,
    "min_sm_wave_efficiency_1k": 0.75,
    "min_conf1k_waves": 2.0,
    "max_stage_a_step_ms": 1200.0,
    "max_stage_b_gen_wall_ms": 2600.0,
    "min_stressed_max_wL1_1k": 15000.0,
    "max_stressed_stage_b_gen_wall_ms": 2200.0,
    "min_mean_gpu_power_watts": 110.0,
    "min_power_above_idle_watts": 50.0,
    "max_estimated_3seed_total_min": 50.0,
}


def query_gpu_power_watts() -> Optional[float]:
    """Read instantaneous GPU board power draw (W) via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        val = float(first)
        return val if np.isfinite(val) and val > 0.0 else None
    except Exception:
        return None


class GpuPowerSampler:
    """Context manager sampling real `nvidia-smi` board power (Watts) across a timed GPU benchmark."""

    def __init__(self, interval_sec: float = 0.12, idle_watts_before: Optional[float] = None) -> None:
        self.interval_sec = float(interval_sec)
        self.idle_watts: float = float(idle_watts_before) if idle_watts_before is not None else (query_gpu_power_watts() or 50.0)
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            w = query_gpu_power_watts()
            if w is not None:
                self.samples.append(w)
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "GpuPowerSampler":
        self._stop.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=1.5)
        if not self.samples:
            w = query_gpu_power_watts()
            if w is not None:
                self.samples.append(w)

    @property
    def mean_watts(self) -> float:
        return float(np.mean(self.samples)) if self.samples else self.idle_watts

    @property
    def max_watts(self) -> float:
        return float(np.max(self.samples)) if self.samples else self.idle_watts

BANNED_CRUTCH_TOKENS = (
    "cur_ff",
    "shunt_cc",
    "cort_plast_gate",
    "assoc_g",
    "pre_gain",
    "phasic_bnd",
    "G_omega",
    "softmax",
    "attention",
    "cross_entropy",
    "24.0",
)

BANNED_PURIFIED_TOKENS = (
    "cortical_th_scale",
    "elig_slow",
    "elig_post_slow",
    "ca_slow",
    "g_nmda",
    "mg_unblock",
    "c_b2",
    "cb2",
)

BANNED_META_PEEK_TOKENS = (
    "WIN_FLOW_2HOP",
    "WIN_FLOW_3HOP",
    "WIN_FLOW_2HOP_LATE",
    "WIN_FLOW_3HOP_LATE",
    "WIN_MULTI_TRUST",
    "flow_2hop_acc",
    "flow_3hop_acc",
    "trust_acc",
    "wage_loc",
)


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _strip_py_comments(src: str) -> str:
    return re.sub(r"#[^\n]*", "", src)


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"[Shared Gate FAIL] {msg}")


def compute_version_code_sha256(version_root: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint across all code files in `version_root`
    AND shared `tools/streamlm_harness/*.py` modules."""
    root = Path(version_root).resolve()
    h = hashlib.sha256()
    skip_dirs = {"results", "build", "__pycache__", ".pytest_cache"}
    files: List[Path] = []
    for ext in ("*.hpp", "*.cpp", "*.cu", "*.py", "*.sh"):
        for p in root.rglob(ext):
            if any(part in skip_dirs for part in p.relative_to(root).parts):
                continue
            files.append(p)
    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    harness_dir = Path(__file__).resolve().parent
    for hp in sorted(harness_dir.glob("*.py")):
        rel = f"tools/streamlm_harness/{hp.name}"
        h.update(rel.encode("utf-8") + b"\0")
        h.update(hp.read_bytes() + b"\0")
    return h.hexdigest()


def run_common_static_gates(
    version_root: Path,
    version_num: int,
    min_gpu_kernels: int = 2,
    forbid_external_argmax: bool = True,
) -> Dict[str, Any]:
    """Run centralized Check 0, Check 0b (CUDA SIMT), and Check 0c (Morphogenesis) on `streamlm_v{N}`."""
    root = Path(version_root).resolve()
    vtag = f"v{int(version_num)}"
    VTAG = f"SLM{int(version_num)}"

    hpp_path = root / "core" / f"streamlm_{vtag}.hpp"
    eco_hpp_path = root / "core" / f"symbolic_ecology_{vtag}.hpp"
    cu_path = root / "engine" / f"streamlm_{vtag}_gpu.cu"
    ev_path = root / "experiments" / f"evolve_streamlm_{vtag}.py"
    mw_path = root / "experiments" / f"meta_warmup_{vtag}.py"

    for req in (hpp_path, cu_path, ev_path, mw_path):
        _assert(req.is_file(), f"Missing required file: {req.relative_to(root)}")

    # Check 0: Banned crutches, purified tokens, Stage-A anti-peeking, hygiene, and optional v25+ anti-argmax
    crutch_targets = [
        (hpp_path, _strip_cpp_comments),
        (cu_path, _strip_cpp_comments),
        (ev_path, _strip_py_comments),
    ]
    for path, stripper in crutch_targets:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in BANNED_CRUTCH_TOKENS:
            _assert(tok not in code, f"Banned crutch token '{tok}' found in {path.relative_to(root)}")

    for path, stripper in [*crutch_targets, (mw_path, _strip_py_comments)]:
        code = stripper(path.read_text(encoding="utf-8"))
        for tok in BANNED_PURIFIED_TOKENS:
            _assert(tok not in code, f"Banned purified token '{tok}' found in {path.relative_to(root)}")

    if forbid_external_argmax and version_num >= 25 and eco_hpp_path.is_file():
        eco_clean = _strip_cpp_comments(eco_hpp_path.read_text(encoding="utf-8"))
        _assert(
            "pred_act" not in eco_clean and "best_act" not in eco_clean,
            f"{eco_hpp_path.name} still contains external discrete `pred_act`/`best_act` argmax winner-take-all selector (banned in v25+)",
        )

    mw_src = mw_path.read_text(encoding="utf-8")
    if version_num >= 26:
        mw_clean_full = _strip_py_comments(mw_src)
        for bad_v26_tok in ("v_hit", "dE_contrast", "th_w_std"):
            _assert(
                not re.search(rf"\b{re.escape(bad_v26_tok)}\b", mw_clean_full),
                f"Banned Stage-A peeking/privilege token '{bad_v26_tok}' found in {mw_path.name} (banned in v26+)",
            )
    mw_lines = mw_src.splitlines()
    tree = ast.parse(mw_src, filename=mw_path.name)
    checked_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("metabolic_meta_bptt_loss", "eval_cpp_multistage_val"):
            checked_fns.add(node.name)
            fn_code = _strip_py_comments("\n".join(mw_lines[node.lineno - 1 : node.end_lineno]))
            for tok in BANNED_META_PEEK_TOKENS:
                _assert(tok not in fn_code, f"Banned Stage-A peeking token '{tok}' in {node.name}()")
    _assert(
        checked_fns == {"metabolic_meta_bptt_loss", "eval_cpp_multistage_val"},
        f"Missing Stage-A functions for AST anti-peeking check: {checked_fns}",
    )

    forbidden_hygiene = ("/" + "home/", "/" + "root/", "/" + "mnt/" + "deepflow", "SSH_" + "PASSWORD")
    for ext in ("*.hpp", "*.cpp", "*.cu", "*.py", "*.sh"):
        for path in sorted(root.rglob(ext)):
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_hygiene:
                _assert(pat not in txt, f"Leaked hygiene token '{pat}' found in {path.relative_to(root)}")
    print("  [Check 0]   Shared Static Bitter-Lesson Anti-Crutch, Anti-Peeking & Hygiene: PASS")

    # Check 0b: CUDA SIMT & Occupancy Hygiene
    cu_code = _strip_cpp_comments(cu_path.read_text(encoding="utf-8"))
    m_thr = re.search(rf"{VTAG}_GPU_THREADS\s*=\s*(\d+)", cu_code)
    _assert(m_thr is not None and int(m_thr.group(1)) >= 128, f"{VTAG}_GPU_THREADS must be >= 128 in {cu_path.name}")
    m_dna_struct = re.search(r"struct\s+Gpu\w*Dna\w*\s*\{(.*?)\};", cu_code, flags=re.S)
    _assert(m_dna_struct is not None, f"DNA smem view struct missing in {cu_path.name}")
    _assert(f"{VTAG}_MAX_H" not in m_dna_struct.group(1), f"Static {VTAG}_MAX_H array inside GPU DNA smem struct")
    _assert("extern __shared__" in cu_code, f"Dynamic extern __shared__ missing in {cu_path.name}")
    _assert("for (int j = tid;" not in cu_code, f"Uncoalesced 'for (int j = tid;' found in {cu_path.name}")

    search_pos = 0
    n_kernels = 0
    while True:
        tick_start = cu_code.find("for (int t = 0; t < T; ++t)", search_pos)
        if tick_start < 0:
            break
        post_pos = cu_code.find("if (!s_keep_alive) break;", tick_start)
        _assert(post_pos > tick_start, f"Per-tick loop end marker not found in {cu_path.name}")
        tick_body = cu_code[tick_start:post_pos]
        n_kernels += 1
        idx = 0
        while True:
            pos = tick_body.find("if (tid == 0)", idx)
            if pos < 0:
                break
            brace_open = tick_body.find("{", pos)
            _assert(brace_open > pos, "Malformed if (tid == 0) block")
            depth = 0
            end_pos = brace_open
            for k in range(brace_open, len(tick_body)):
                if tick_body[k] == "{":
                    depth += 1
                elif tick_body[k] == "}":
                    depth -= 1
                    if depth == 0:
                        end_pos = k
                        break
            blk = tick_body[brace_open : end_pos + 1]
            _assert(
                not re.search(r"for\s*\([^;]*;\s*[^;]*<\s*(?:n_max|s_n_awake)\b", blk),
                "Serial node scan found inside 'if (tid == 0)' per-tick block!",
            )
            idx = end_pos + 1
        search_pos = post_pos + 1
    _assert(n_kernels >= min_gpu_kernels, f"Expected >= {min_gpu_kernels} GPU kernels in {cu_path.name}, found {n_kernels}")
    print(f"  [Check 0b]  Shared Static CUDA SIMT Hygiene (threads={m_thr.group(1)}, {n_kernels} kernels, 0 serial scans): PASS")

    # Check 0c: Morphogenesis Anti-Hardcoding
    hpp_code = _strip_cpp_comments(hpp_path.read_text(encoding="utf-8"))
    m_sr = re.search(r"bool is_sensory_recipient\([^)]*\)[^{]*\{([^}]*)\}", hpp_code, flags=re.S)
    _assert(m_sr is not None and "dev_p[0]" in m_sr.group(1), "is_sensory_recipient() must use evolved dev_p[0]")
    for bad_c in ("0.8", "0.2", "32", "N_max", "N_hid", "n_hid"):
        _assert(
            not re.search(rf"(?<![A-Za-z0-9_]){re.escape(bad_c)}(?![A-Za-z0-9_])", m_sr.group(1)),
            f"Hardcoded sensory-split token '{bad_c}' in is_sensory_recipient()",
        )

    m_bw = re.search(r"int8_t birth_weight_q\([^)]*\)[^{]*\{(.*?)\n  \}", hpp_code, flags=re.S)
    _assert(m_bw is not None and "0.65" not in m_bw.group(1), "Hardcoded 0.65 found in birth_weight_q()")
    for tok in ("dev_p[1]", "dev_p[2]", "dev_p[3]"):
        _assert(tok in m_bw.group(1), f"Missing '{tok}' in birth_weight_q()")

    if version_num >= 52:
        _assert(
            not re.search(r"\bbirth_s2_q\b", hpp_code),
            "Banned port-ID birth stamp `birth_s2_q` found in core/streamlm_v52+.hpp!",
        )
        _assert(
            not re.search(r"\bS2_T\b", hpp_code),
            "Banned `S2_T` matrix found in core/streamlm_v52+.hpp!",
        )
    else:
        m_bs2 = re.search(r"int8_t birth_s2_q\([^)]*\)[^{]*\{(.*?)\n  \}", hpp_code, flags=re.S)
        _assert(m_bs2 is not None and "dev_p[1]" in m_bs2.group(1), "Missing dev_p[1] in birth_s2_q()")
        _assert("Real(1.0)" not in m_bs2.group(1) and "Real(1)" not in m_bs2.group(1), "Hardcoded S2=1 in birth_s2_q()")
    print("  [Check 0c]  Shared Static Morphogenesis Anti-Hardcoding (dev_p[0..3]): PASS")
    return {"gpu_threads": int(m_thr.group(1)), "gpu_kernels": n_kernels}


def record_and_verify_perf_receipt(
    version_root: Path,
    stage_a_step_ms: float,
    stage_b_gen_wall_ms: float,
    stage_b_gpu_kernel_ms: float,
    conf1k_blocks: int,
    gpu_sm_count: int = 84,
    stressed_stage_b_gen_wall_ms: Optional[float] = None,
    stressed_max_wL1_1k: Optional[float] = None,
    mean_gpu_power_watts: Optional[float] = None,
    idle_gpu_power_watts: float = 50.0,
    seeds_count: int = 3,
    stage_a_steps_per_seed: int = 210,
    stage_b_gens_per_seed: int = 330,
    audit_overhead_min: float = 6.0,
) -> Dict[str, Any]:
    """Write and validate `PERF_RECEIPT.json` from end-to-end timed Stage-A + Stage-B benchmarks
    (with batch supply, evolved high-plasticity stragglers, and live GPU board power INCLUDED)."""
    root = Path(version_root).resolve()
    duty = float(stage_b_gpu_kernel_ms) / max(1e-3, float(stage_b_gen_wall_ms))
    wave_1k = compute_sm_wave_metrics(
        conf1k_blocks,
        n_sm=gpu_sm_count,
        min_efficiency=PERF_THRESHOLDS["min_sm_wave_efficiency_1k"],
    )
    eff_gen_ms = max(
        float(stage_b_gen_wall_ms),
        float(stressed_stage_b_gen_wall_ms) if stressed_stage_b_gen_wall_ms is not None else float(stage_b_gen_wall_ms),
    )
    per_seed_ms = float(stage_a_steps_per_seed) * float(stage_a_step_ms) + float(stage_b_gens_per_seed) * eff_gen_ms
    est_total_min = float(seeds_count) * per_seed_ms / 60000.0 + float(audit_overhead_min)

    errors: List[str] = []
    if duty < PERF_THRESHOLDS["min_gpu_duty_cycle"]:
        errors.append(
            f"GPU duty cycle {duty:.1%} < {PERF_THRESHOLDS['min_gpu_duty_cycle']:.0%} "
            f"(kernel={stage_b_gpu_kernel_ms:.1f}ms vs wall={stage_b_gen_wall_ms:.1f}ms -> CPU starvation!)"
        )
    if not wave_1k["ok"]:
        errors.append(
            f"N=1,024 kernel SM wave efficiency {wave_1k['wave_efficiency']:.1%} < "
            f"{PERF_THRESHOLDS['min_sm_wave_efficiency_1k']:.0%} ({conf1k_blocks} blocks on {gpu_sm_count} SMs "
            f"= {wave_1k['n_waves']} waves, tail={wave_1k['tail_blocks']}/{gpu_sm_count})"
        )
    if int(wave_1k["n_waves"]) < int(PERF_THRESHOLDS["min_conf1k_waves"]):
        errors.append(
            f"N=1,024 confirmation grid has only {wave_1k['n_waves']} SM wave ({conf1k_blocks} blocks on {gpu_sm_count} SMs); "
            f"must launch >= {int(PERF_THRESHOLDS['min_conf1k_waves'])} waves (>={int(PERF_THRESHOLDS['min_conf1k_waves']) * gpu_sm_count} blocks) "
            f"to fill multi-block/SM occupancy and hide high-plasticity stragglers!"
        )
    if stage_a_step_ms > PERF_THRESHOLDS["max_stage_a_step_ms"]:
        errors.append(f"Stage-A {stage_a_step_ms:.1f} ms/step > {PERF_THRESHOLDS['max_stage_a_step_ms']:.1f} ms limit")
    if stage_b_gen_wall_ms > PERF_THRESHOLDS["max_stage_b_gen_wall_ms"]:
        errors.append(f"Stage-B end-to-end {stage_b_gen_wall_ms:.1f} ms/gen > {PERF_THRESHOLDS['max_stage_b_gen_wall_ms']:.1f} ms limit")

    if stressed_max_wL1_1k is None or float(stressed_max_wL1_1k) < PERF_THRESHOLDS["min_stressed_max_wL1_1k"]:
        errors.append(
            f"Stressed straggler benchmark max_wL1_1k={stressed_max_wL1_1k} < "
            f"{PERF_THRESHOLDS['min_stressed_max_wL1_1k']:.0f} (must benchmark hot high-plasticity stragglers, not cold N(0,0.22) stones!)"
        )
    if stressed_stage_b_gen_wall_ms is None or float(stressed_stage_b_gen_wall_ms) > PERF_THRESHOLDS["max_stressed_stage_b_gen_wall_ms"]:
        errors.append(
            f"Stressed straggler Stage-B {stressed_stage_b_gen_wall_ms} ms/gen > "
            f"{PERF_THRESHOLDS['max_stressed_stage_b_gen_wall_ms']:.1f} ms limit"
        )
    pwr_delta = (float(mean_gpu_power_watts) - float(idle_gpu_power_watts)) if mean_gpu_power_watts is not None else 0.0
    if mean_gpu_power_watts is None or float(mean_gpu_power_watts) < PERF_THRESHOLDS["min_mean_gpu_power_watts"]:
        errors.append(
            f"Mean GPU board power {mean_gpu_power_watts} W < {PERF_THRESHOLDS['min_mean_gpu_power_watts']:.1f} W "
            f"(single-SM straggler sawtooth illusion detected!)"
        )
    elif pwr_delta < PERF_THRESHOLDS["min_power_above_idle_watts"]:
        errors.append(
            f"GPU power rise above idle +{pwr_delta:.1f} W < +{PERF_THRESHOLDS['min_power_above_idle_watts']:.1f} W "
            f"(idle={idle_gpu_power_watts:.1f} W -> mean={float(mean_gpu_power_watts):.1f} W)"
        )
    if est_total_min > PERF_THRESHOLDS["max_estimated_3seed_total_min"]:
        errors.append(f"Estimated {seeds_count}-seed total runtime {est_total_min:.1f} min > {PERF_THRESHOLDS['max_estimated_3seed_total_min']:.1f} min budget")

    receipt: Dict[str, Any] = {
        "ok": len(errors) == 0,
        "timestamp_unix": round(time.time(), 3),
        "code_sha256": compute_version_code_sha256(root),
        "stage_a_step_ms": round(float(stage_a_step_ms), 2),
        "stage_b_gen_wall_ms": round(float(stage_b_gen_wall_ms), 2),
        "stage_b_gpu_kernel_ms": round(float(stage_b_gpu_kernel_ms), 2),
        "stressed_stage_b_gen_wall_ms": round(float(stressed_stage_b_gen_wall_ms), 2) if stressed_stage_b_gen_wall_ms is not None else None,
        "stressed_max_wL1_1k": round(float(stressed_max_wL1_1k), 1) if stressed_max_wL1_1k is not None else None,
        "idle_gpu_power_watts": round(float(idle_gpu_power_watts), 2),
        "mean_gpu_power_watts": round(float(mean_gpu_power_watts), 2) if mean_gpu_power_watts is not None else None,
        "power_above_idle_watts": round(pwr_delta, 2),
        "gpu_duty_cycle": round(duty, 4),
        "conf1k_sm_wave": wave_1k,
        "estimated_3seed_total_min": round(est_total_min, 2),
        "thresholds": PERF_THRESHOLDS,
        "errors": errors,
    }
    (root / "PERF_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise AssertionError("[Gate-4B PERF_RECEIPT FAIL] " + "; ".join(errors))
    return receipt


def verify_existing_perf_receipt(version_root: Path) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Verify `PERF_RECEIPT.json` exists, matches current `code_sha256`, and passes all straggler & power thresholds."""
    root = Path(version_root).resolve()
    rpath = root / "PERF_RECEIPT.json"
    if not rpath.is_file():
        return (
            False,
            [
                f"[Gate-4B FAIL] Missing {root.name}/PERF_RECEIPT.json. Run end-to-end throughput + stressed straggler + wattage benchmark "
                f"(`--write-perf-receipt`) before launching detached systemd-run!"
            ],
            {},
        )
    try:
        rec = json.loads(rpath.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"[Gate-4B FAIL] Malformed PERF_RECEIPT.json: {exc}"], {}

    errs: List[str] = []
    cur_sha = compute_version_code_sha256(root)
    if rec.get("code_sha256") != cur_sha:
        errs.append(
            f"[Gate-4B FAIL] Stale {root.name}/PERF_RECEIPT.json: code changed since benchmark "
            f"(receipt={str(rec.get('code_sha256'))[:12]} vs current={cur_sha[:12]}). Re-run `--write-perf-receipt`!"
        )
    if not rec.get("ok"):
        errs.append(f"[Gate-4B FAIL] {root.name}/PERF_RECEIPT.json recorded failure: {rec.get('errors')}")
    if float(rec.get("gpu_duty_cycle", 0.0)) < PERF_THRESHOLDS["min_gpu_duty_cycle"]:
        errs.append(f"[Gate-4B FAIL] gpu_duty_cycle={rec.get('gpu_duty_cycle')} < {PERF_THRESHOLDS['min_gpu_duty_cycle']}")
    w1k = rec.get("conf1k_sm_wave") or {}
    if float(w1k.get("wave_efficiency", 0.0)) < PERF_THRESHOLDS["min_sm_wave_efficiency_1k"]:
        errs.append(
            f"[Gate-4B FAIL] conf1k SM wave_efficiency={w1k.get('wave_efficiency')} < "
            f"{PERF_THRESHOLDS['min_sm_wave_efficiency_1k']}"
        )
    if int(w1k.get("n_waves", 0)) < int(PERF_THRESHOLDS["min_conf1k_waves"]):
        errs.append(
            f"[Gate-4B FAIL] conf1k n_waves={w1k.get('n_waves')} < {int(PERF_THRESHOLDS['min_conf1k_waves'])} "
            f"(requires >=2 SM waves to hide high-plasticity stragglers)"
        )
    if float(rec.get("stressed_max_wL1_1k") or 0.0) < PERF_THRESHOLDS["min_stressed_max_wL1_1k"]:
        errs.append(
            f"[Gate-4B FAIL] stressed_max_wL1_1k={rec.get('stressed_max_wL1_1k')} < "
            f"{PERF_THRESHOLDS['min_stressed_max_wL1_1k']}"
        )
    if float(rec.get("stressed_stage_b_gen_wall_ms") or 99999.0) > PERF_THRESHOLDS["max_stressed_stage_b_gen_wall_ms"]:
        errs.append(
            f"[Gate-4B FAIL] stressed_stage_b_gen_wall_ms={rec.get('stressed_stage_b_gen_wall_ms')} > "
            f"{PERF_THRESHOLDS['max_stressed_stage_b_gen_wall_ms']} ms"
        )
    if float(rec.get("mean_gpu_power_watts") or 0.0) < PERF_THRESHOLDS["min_mean_gpu_power_watts"]:
        errs.append(
            f"[Gate-4B FAIL] mean_gpu_power_watts={rec.get('mean_gpu_power_watts')} W < "
            f"{PERF_THRESHOLDS['min_mean_gpu_power_watts']} W (low-wattage SM sawtooth rejected!)"
        )
    if float(rec.get("power_above_idle_watts") or 0.0) < PERF_THRESHOLDS["min_power_above_idle_watts"]:
        errs.append(
            f"[Gate-4B FAIL] power_above_idle_watts={rec.get('power_above_idle_watts')} W < "
            f"+{PERF_THRESHOLDS['min_power_above_idle_watts']} W"
        )
    if float(rec.get("estimated_3seed_total_min", 999.0)) > PERF_THRESHOLDS["max_estimated_3seed_total_min"]:
        errs.append(
            f"[Gate-4B FAIL] estimated_3seed_total_min={rec.get('estimated_3seed_total_min')} min > "
            f"{PERF_THRESHOLDS['max_estimated_3seed_total_min']} min"
        )
    return len(errs) == 0, errs, rec


def verify_ecological_bridge_viability(
    eval_fn: Any,
    founder_dnas: List[Tuple[str, np.ndarray]],
    silent_stone_dna: np.ndarray,
    min_surplus_over_silent_stone: float = 5.0,
) -> Dict[str, Any]:
    """Check 5b (Empirical Savanna Bridge Viability Gate):
    Evaluate actual living 1-hop/multi-hop reference brains (`founder_dnas`) against `silent_stone_dna`
    using the native C++ engine `eval_fn(dna_1d) -> float` on the stage validation batch (`ramp = 1.0`).

    Requires `max(founder_fit) >= silent_stone_fit + min_surplus_over_silent_stone`.
    Catches `v24 Stage-3` (`Stone = -94.89` beating `v16_s1 = -96.40`, `v16_s3 = -98.77`, `v22_s3 = -102.57`!)
    in 50 ms before wasting hours of GPU evolution into guaranteed Silent-Stone extinction.
    """
    stone_fit = float(eval_fn(silent_stone_dna))
    scores: Dict[str, float] = {}
    for label, dna in founder_dnas:
        scores[str(label)] = round(float(eval_fn(dna)), 3)
    best_lbl = max(scores, key=lambda k: scores[k])
    best_fit = scores[best_lbl]
    surplus = best_fit - stone_fit
    ok = bool(surplus >= float(min_surplus_over_silent_stone))
    rep = {
        "silent_stone_fit": round(stone_fit, 3),
        "founder_fits": scores,
        "best_founder": best_lbl,
        "best_surplus_over_stone": round(surplus, 3),
        "min_required_surplus": round(float(min_surplus_over_silent_stone), 3),
        "ok": ok,
    }
    _assert(
        ok,
        f"Check 5b Savanna Bridge Extinction Trap: Silent Stone ({stone_fit:+.2f}) outscored or tied all living "
        f"reference brains ({scores}, best surplus={surplus:+.2f} < +{min_surplus_over_silent_stone:.1f}) -> "
        f"evolution will collapse into Silent Stones!",
    )
    return rep

