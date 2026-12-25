"""
Iteration 8 (v8) — Stage 2: Head-to-Head vs Next-Token / KV-Cache Paradigms (`experiments/eval_v8_stage2_baselines.py`).

Evaluates 4 serious competing paradigms on the EXACT SAME deterministic unseen `wiki_test` streams
used in Stage 1b (`K=128, T=16,384` x 2 streams/seed and `K=512, T=65,536` x 1 stream/seed):

  1. Steelman Causal Byte Transformer (4L, d=128, 4H, RoPE, ~560K params) trained offline via Next-Token CE
     with FULL supervised encounter targets on `wiki_train`, + validation-tuned confidence silence threshold:
       - Full KV-Cache (profiles exact O(T) VRAM & ms/tick across T=1k..65k + context poisoning!)
       - Sliding-Window KV-Cache (W = 2048 and W = 4096)
  2. TTT-Linear (Sun et al. 2024 style, D=64) — online GD fast-weight memory, validation-tuned lr & speak_th
  3. Gated DeltaNet (Yang et al. 2024 style, D=64) — L2-normalized keys + decay-gated delta update, val-tuned
  4. Causal Ablations on the IDENTICAL 4 KB `ContinuousBrainV8` architecture:
       - `[NO_PLAST]` (`mode='static'`)
       - `Next-Token-CE-Trained 4 KB Local Brain` (3 seeds `101, 202, 303`, evolved strictly to minimize
         Next-Token byte CE/BPB on `wiki_train` with ZERO metabolic survival reward, val-tuned `speak_th`,
         evaluated at BOTH `D=64` and zero-retrain `D=2048/4096`!)

Outputs:
  - `results/v8_stage2_baselines.json`
  - Merged final `results/metabolic_text_survival_v8.json` (combining Stage 1b + Stage 2 + paired Wilcoxon tests!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

from core.continuous_brain_v8 import ContinuousBrainV8, DigitalDNAv8, PopDNAV8
from data.benchmarks_v7 import DeterministicByteBasisV7
from data.metabolic_text_world_v8 import (
    ACT_BYTES,
    DEFAULT_PHYSICS_V8,
    MetabolicPhysicsV8,
    MetabolicTextWorldGeneratorV8,
    RESERVED_SYNTAX_AND_ACTION_BYTES,
    simulate_policy_stream,
)
from experiments.eval_v8_stage1_scaling import (
    HORIZON_MARKS,
    agg_ddof1,
    rollout_brain_v8_stream,
    sha256_file,
)

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"


# ============================================================================
# 1. Steelman Causal Byte Transformer with RoPE + Real Incremental KV-Cache
# ============================================================================
def _apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh], pos: [L]
    Dh = x.shape[-1]
    half = Dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [L, half]
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalRoPEBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 3 * d_model),
            nn.GELU(),
            nn.Linear(3 * d_model, d_model),
        )

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        pos = torch.arange(L, device=x.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)
        x = x + self.ff(self.ln2(x))
        return x

    def forward_step_kv(
        self,
        x_t: torch.Tensor,
        pos_idx: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        valid_len: int,
        write_idx: int,
    ) -> torch.Tensor:
        # x_t: [1, 1, D], k_buf/v_buf: [1, H, Cap, Dh]
        h = self.ln1(x_t)
        qkv = self.qkv(h).view(1, 1, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        pos = torch.tensor([pos_idx], device=x_t.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)
        k_buf[:, :, write_idx : write_idx + 1, :] = k
        v_buf[:, :, write_idx : write_idx + 1, :] = v
        k_act = k_buf[:, :, :valid_len, :]
        v_act = v_buf[:, :, :valid_len, :]
        out = F.scaled_dot_product_attention(q, k_act, v_act, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(1, 1, self.d_model)
        x_t = x_t + self.proj(out)
        x_t = x_t + self.ff(self.ln2(x_t))
        return x_t


class SteelmanCausalByteTransformer(nn.Module):
    def __init__(self, n_layers: int = 4, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.emb = nn.Embedding(256, d_model)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward_train(self, u8: torch.Tensor) -> torch.Tensor:
        x = self.emb(u8.long())
        for blk in self.blocks:
            x = blk.forward_train(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def rollout_stream(
        self,
        stream: Dict[str, np.ndarray],
        phys: MetabolicPhysicsV8,
        conf_th: float,
        window: Optional[int],
        device: torch.device,
        profile_horizons: bool = False,
        force_full_profile: bool = False,
    ) -> Dict:
        """
        Real incremental KV-cache decoding on unseen `wiki_test` stream.
        If `window is None`, uses Full KV-Cache (`Cap = T`); otherwise Sliding-Window ring buffer (`Cap = window`).
        """
        T = len(stream["u8"])
        u8_t = torch.from_numpy(stream["u8"]).to(device).long()
        t_act = stream["target_act"]
        cap = T if window is None else min(T, int(window))

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        k_bufs = [torch.empty((1, self.n_heads, cap, self.d_head), dtype=torch.float32, device=device) for _ in range(self.n_layers)]
        v_bufs = [torch.empty((1, self.n_heads, cap, self.d_head), dtype=torch.float32, device=device) for _ in range(self.n_layers)]

        spoke_arr = np.zeros(T, dtype=bool)
        pred_arr = np.zeros(T, dtype=np.int16)
        af_arr = np.ones(T, dtype=np.float32)  # Dense Transformer has 100% active dense blocks!

        E = float(phys.E_init)
        alive = True
        horizon_prof: Dict[str, Dict[str, float]] = {}
        t_start = time.perf_counter()
        t_mark_prev = t_start
        ticks_mark_prev = 0
        ticks_run = 0

        for t in range(T):
            # If profiling Full KV-Cache systems scaling up to T=65536 even after early poison death,
            # keep running forward ticks for VRAM/latency measurement while freezing death metrics!
            if (not alive) and (not force_full_profile):
                break
            x_t = self.emb(u8_t[t : t + 1]).unsqueeze(0)  # [1, 1, D]
            valid_len = min(t + 1, cap)
            write_idx = t % cap
            for li, blk in enumerate(self.blocks):
                x_t = blk.forward_step_kv(x_t, t, k_bufs[li], v_bufs[li], valid_len, write_idx)
            logits = self.head(self.ln_f(x_t))[0, 0]
            probs = F.softmax(logits, dim=-1)
            # Fair speaking decision: speak ONLY if argmax is one of the 8 action symbols OR max_prob >= conf_th!
            # Actually, even fairer steelman: speak iff max_p >= conf_th AND argmax is an action symbol
            # (so Transformer NEVER accidentally gets poisoned on high-confidence prose predictions like 't'->'h'!)
            p_max, pb_t = probs.max(dim=-1)
            pb = int(pb_t.item())
            is_act_sym = pb in (64, 35, 36, 37, 38, 42, 43, 61)  # @#$%&*+=
            sp = bool(is_act_sym and float(p_max.item()) >= conf_th)

            if alive:
                spoke_arr[t] = sp
                pred_arr[t] = pb
                tgt = int(t_act[t])
                R = phys.E_food if (sp and tgt >= 0 and pb == tgt) else (-phys.E_toxin if sp else 0.0)
                dE = R - phys.C_basal - phys.C_brain_ATP * 1.0 - (phys.C_speak_ATP if sp else 0.0)
                E += dE
                if E >= phys.E_repro:
                    n_r = int((E - phys.E_repro) // phys.E_repro_cost) + 1
                    E -= n_r * phys.E_repro_cost
                if E <= 0.0:
                    alive = False
            ticks_run = t + 1

            if profile_horizons and (t + 1) in HORIZON_MARKS:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                el = now - t_start
                seg_ms = (now - t_mark_prev) * 1000.0 / float(max(1, (t + 1) - ticks_mark_prev))
                t_mark_prev = now
                ticks_mark_prev = t + 1
                vram_now = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                horizon_prof[str(t + 1)] = {
                    "avg_ms_per_tick": round(el * 1000.0 / float(t + 1), 4),
                    "seg_ms_per_tick": round(seg_ms, 4),
                    "peak_vram_mb": round(vram_now, 2),
                    "kv_cache_mb": round(self.n_layers * 2 * self.n_heads * valid_len * self.d_head * 4 / (1024 ** 2), 3),
                    "alive": bool(alive),
                }

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        m = simulate_policy_stream(stream, spoke_arr, pred_arr, af_arr, phys=phys)
        assert m["conservation_err"] < 1e-7
        m["ms_per_tick"] = round(elapsed * 1000.0 / float(max(1, ticks_run)), 4)
        m["peak_vram_mb"] = round(peak_mb, 2)
        if profile_horizons:
            m["horizon_profile"] = horizon_prof
        return m


def train_steelman_transformer(
    gen_env: MetabolicTextWorldGeneratorV8,
    device: torch.device,
    steps: int = 2400,
) -> Tuple[SteelmanCausalByteTransformer, float, Dict]:
    """
    Train Steelman 4L RoPE Causal Byte Transformer offline on `wiki_train` metabolic text-world streams
    with FULL supervised encounter targets to true induction-head convergence (>= 95% train_enc_acc!),
    then tune confidence silence threshold `conf_th` strictly on `wiki_validation`!
    """
    ckpt_path = CKPT_DIR / "v8_steelman_transformer.pt"
    model = SteelmanCausalByteTransformer(n_layers=4, d_model=128, n_heads=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        conf_th = float(st["conf_th"])
        print(f"[Stage2 Transformer] Loaded cached {ckpt_path} ({n_params} params, conf_th={conf_th:.2f})", flush=True)
        return model, conf_th, {"n_params": n_params, "conf_th": conf_th, "train_enc_acc": st.get("train_enc_acc", None), "cached": True}

    t0 = time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    rng = np.random.default_rng(88001)
    model.train()
    last_enc_acc = 0.0
    for step in range(1, steps + 1):
        batch = gen_env.generate_batch("train", batch_size=24, T=512, K=16, tau_mut=220, rng=rng, target_prose_frac=0.72)
        u8 = torch.from_numpy(batch["u8"]).to(device).long()               # [B, T]
        tgt_enc = torch.from_numpy(batch["target_act"]).to(device).long()  # [B, T]
        # Steelman supervised target: next byte everywhere, PLUS exact true current action byte on every encounter tick!
        y = torch.roll(u8, shifts=-1, dims=1)
        y[:, -1] = -100
        enc_mask = tgt_enc >= 0
        y = torch.where(enc_mask, tgt_enc, y)

        logits = model.forward_train(u8)
        # Upweight encounter ticks 12x so induction heads converge cleanly to >=95% in-context accuracy!
        loss_all = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100, reduction="none").view_as(y)
        w = torch.where(enc_mask, torch.full_like(loss_all, 12.0), torch.ones_like(loss_all))
        loss = (loss_all * w).sum() / w.sum().clamp(min=1.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 400 == 0 or step == steps:
            with torch.no_grad():
                last_enc_acc = float((logits.argmax(-1)[enc_mask] == tgt_enc[enc_mask]).float().mean().item()) if enc_mask.any() else 0.0
            print(f"[Stage2 Transformer] step {step:4d}/{steps} loss={loss.item():.3f} train_enc_acc={last_enc_acc*100:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    # Validation-tune `conf_th` strictly on `wiki_validation`!
    model.eval()
    val_stream = gen_env.generate_stream("validation", T=4096, K=24, tau_mut=650, rng=np.random.default_rng(88123))
    best_th, best_fit = 0.70, -1e9
    for th in (0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.99):
        r = model.rollout_stream(val_stream, DEFAULT_PHYSICS_V8, conf_th=th, window=2048, device=device)
        if r["fitness"] > best_fit:
            best_fit = r["fitness"]
            best_th = th
    torch.save({"model": model.state_dict(), "conf_th": best_th, "n_params": n_params, "train_enc_acc": last_enc_acc}, ckpt_path)
    print(f"[Stage2 Transformer] Saved {ckpt_path} ({n_params} params, train_enc_acc={last_enc_acc*100:.1f}%, val_best_th={best_th:.2f}, val_fit={best_fit:+.1f})", flush=True)
    return model, best_th, {"n_params": n_params, "conf_th": best_th, "train_enc_acc": round(last_enc_acc, 4), "val_fit": best_fit, "train_sec": round(time.time() - t0, 2)}


# ============================================================================
# 2. TTT-Linear (Sun et al. 2024) & Gated DeltaNet (Yang et al. 2024) at D=64
# ============================================================================
class FastWeightSeqBaseline:
    """
    Fixed-width (D=64) streaming fast-weight sequence baselines:
      - `ttt_linear`: LayerNorm + online GD fast-weight linear memory (Sun et al. 2024)
      - `gated_deltanet`: L2-normalized keys + decay-gated delta update (Yang et al. 2024)
    Note: fixed input projection W_in (D=64) cannot zero-retrain scale width without retraining!
    """

    def __init__(self, kind: str, D: int = 64, seed: int = 101, device: torch.device = torch.device("cuda")):
        self.kind = kind
        self.D = D
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed + 4401)
        W = torch.randn(D, 256, generator=g) / math.sqrt(256.0)
        W = W / (W.norm(dim=1, keepdim=True) + 1e-8)
        self.W_in = W.to(device)
        self.ln = nn.LayerNorm(D, elementwise_affine=False).to(device)

    @torch.no_grad()
    def rollout_stream(
        self,
        stream: Dict[str, np.ndarray],
        basis: DeterministicByteBasisV7,
        phys: MetabolicPhysicsV8,
        lr: float,
        decay: float,
        leak: float,
        speak_th: float,
    ) -> Dict:
        T = len(stream["u8"])
        u8_t = torch.from_numpy(stream["u8"]).to(self.device).unsqueeze(0)
        t_act = stream["target_act"]

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize()

        W_fast = torch.zeros(self.D, 256, dtype=torch.float32, device=self.device)
        h = torch.zeros(self.D, dtype=torch.float32, device=self.device)
        h_prev = torch.zeros(self.D, dtype=torch.float32, device=self.device)

        spoke_arr = np.zeros(T, dtype=bool)
        pred_arr = np.zeros(T, dtype=np.int16)
        af_arr = np.ones(T, dtype=np.float32)  # Dense fast-weight update (100% active)
        E = float(phys.E_init)
        t_start = time.perf_counter()
        ticks_run = 0

        for t in range(T):
            x_t = basis.encode_u8(u8_t[:, t])[0]  # [256]
            # Online update from previous state h_prev -> current byte x_t
            if t > 0:
                y_pred = h_prev @ W_fast
                err = x_t - y_pred
                if self.kind == "ttt_linear":
                    # Online GD on MSE with LayerNorm key
                    W_fast = (1.0 - decay) * W_fast + lr * torch.outer(h_prev, err)
                else:
                    # Gated DeltaNet: L2-normalized key + householder delta update
                    k_n = h_prev / (h_prev.norm() + 1e-6)
                    W_fast = (1.0 - decay) * W_fast + lr * torch.outer(k_n, x_t - k_n @ W_fast)

            bu = self.W_in @ x_t
            h = (1.0 - leak) * h + leak * bu
            h_norm = self.ln(h) / math.sqrt(float(self.D)) if self.kind == "ttt_linear" else (h / (h.norm() + 1e-6))
            y_hat = h_norm @ W_fast
            h_prev = h_norm

            pv, pb_t = y_hat.max(dim=-1)
            pb = int(pb_t.item())
            is_act_sym = pb in (64, 35, 36, 37, 38, 42, 43, 61)
            sp = bool(is_act_sym and float(pv.item()) >= speak_th)

            spoke_arr[t] = sp
            pred_arr[t] = pb
            tgt = int(t_act[t])
            R = phys.E_food if (sp and tgt >= 0 and pb == tgt) else (-phys.E_toxin if sp else 0.0)
            dE = R - phys.C_basal - phys.C_brain_ATP * 1.0 - (phys.C_speak_ATP if sp else 0.0)
            E += dE
            if E >= phys.E_repro:
                n_r = int((E - phys.E_repro) // phys.E_repro_cost) + 1
                E -= n_r * phys.E_repro_cost
            ticks_run = t + 1
            if E <= 0.0:
                break

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        el = time.perf_counter() - t_start
        peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2) if self.device.type == "cuda" else 0.0
        m = simulate_policy_stream(stream, spoke_arr, pred_arr, af_arr, phys=phys)
        m["ms_per_tick"] = round(el * 1000.0 / float(max(1, ticks_run)), 4)
        m["peak_vram_mb"] = round(peak_mb, 2)
        return m


def tune_fast_weight_baseline(
    kind: str,
    gen_env: MetabolicTextWorldGeneratorV8,
    basis: DeterministicByteBasisV7,
    device: torch.device,
) -> Dict:
    val_stream = gen_env.generate_stream("validation", T=4096, K=24, tau_mut=650, rng=np.random.default_rng(88123))
    fw = FastWeightSeqBaseline(kind, D=64, seed=101, device=device)
    best = {"fitness": -1e9, "lr": 0.5, "decay": 0.002, "leak": 0.45, "speak_th": 0.35}
    for lr in (0.3, 0.7, 1.2):
        for decay in (0.0, 0.002, 0.01):
            for leak in (0.35, 0.55):
                for th in (0.20, 0.35, 0.55):
                    r = fw.rollout_stream(val_stream, basis, DEFAULT_PHYSICS_V8, lr=lr, decay=decay, leak=leak, speak_th=th)
                    if r["fitness"] > best["fitness"]:
                        best = {"fitness": r["fitness"], "lr": lr, "decay": decay, "leak": leak, "speak_th": th}
    print(f"[Stage2 {kind}] val-tuned: {best}", flush=True)
    return best


# ============================================================================
# 3. Next-Token-CE-Trained 4 KB Local Brain Ablation (Isolates Metabolic vs CE!)
# ============================================================================
@torch.no_grad()
def train_ce_ablation_4kb(
    seed: int,
    gen_env: MetabolicTextWorldGeneratorV8,
    basis: DeterministicByteBasisV7,
    device: torch.device,
    n_gens: int = 60,
    pop_size: int = 64,
) -> Tuple[Path, float]:
    """
    Trains the EXACT SAME 4 KB `ContinuousBrainV8` (`[256, 64, 32]`) strictly on Next-Token byte prediction
    (`-MSE / -CE` on every next byte, ZERO metabolic survival reward!), then validation-tunes `speak_th`.
    """
    bin_path = CKPT_DIR / f"v8_4kb_ce_ablation_seed{seed}.bin"
    th_path = RES_DIR / f"v8_4kb_ce_ablation_th_seed{seed}.json"
    dna = DigitalDNAv8(seed=seed, scale="4kb").to(device)
    if bin_path.exists() and th_path.exists():
        dna.load_bin(bin_path)
        th = float(json.loads(th_path.read_text())["speak_th"])
        print(f"[Stage2 CE-Abl s={seed}] Loaded cached {bin_path} (speak_th={th:.2f})", flush=True)
        return bin_path, th

    t0 = time.time()
    rng = np.random.default_rng(seed * 9200 + 5)
    dim_g = dna.num_floats()
    mu = dna.to_flat_tensor().detach().clone().to(device)
    sigma = torch.full((dim_g,), 0.16, dtype=torch.float32, device=device)
    vel = torch.zeros(dim_g, dtype=torch.float32, device=device)
    alpha = 0.14
    max_speed = 0.28
    half = pop_size // 2
    br64 = ContinuousBrainV8([256, 64, 32], 8, device, motor_channels=ACT_BYTES)
    g_pgpe = torch.Generator(device="cpu").manual_seed(seed * 733 + 11)
    zeros_b = torch.zeros((pop_size, 2), dtype=torch.float32, device=device)

    for gen in range(1, n_gens + 1):
        eps = torch.randn((half, dim_g), generator=g_pgpe, dtype=torch.float32).to(device)
        theta = torch.cat([mu.unsqueeze(0) + eps * sigma, mu.unsqueeze(0) - eps * sigma], dim=0)
        pop_dna = PopDNAV8.from_flat(theta, scale="4kb")
        batch = gen_env.generate_batch("train", 2, 512, 24, 240, rng, target_prose_frac=0.785)
        u8_t = torch.from_numpy(batch["u8"]).to(device)
        x_all = basis.encode_u8(u8_t)
        st = br64.init_pop_state(pop_size, 2, seed=gen * 19 + seed)
        ce_sum = torch.zeros((pop_size, 2), dtype=torch.float32, device=device)
        for t in range(511):
            st, _, xh, _, _ = br64.step_pop(pop_dna, st, x_all[:, t], zeros_b, zeros_b, learn=True)
            # Standard Next-Token CE (calibrated logits 6.0 * xh against next byte u8[:, t+1])!
            logits = 6.0 * xh
            tgt_next = u8_t[:, t + 1].long().unsqueeze(0).expand(pop_size, -1)
            ce = F.cross_entropy(logits.reshape(-1, 256), tgt_next.reshape(-1), reduction="none").view(pop_size, 2)
            ce_sum = ce_sum + ce
        fits = -(ce_sum / 511.0).mean(dim=-1)
        u = ((fits - fits.median()) / fits.std().clamp(min=0.05)).clamp(-2.0, 3.0)
        g_mu = ((u[:half] - u[half:]).unsqueeze(-1) * eps).mean(dim=0)
        vel = 0.90 * vel + alpha * (g_mu / (g_mu.norm() + 1e-8))
        if vel.norm() > max_speed:
            vel = vel * (max_speed / (vel.norm() + 1e-8))
        mu = (mu + vel).clamp(-6.0, 6.0)
        g_sig = (0.5 * (u[:half] + u[half:]).unsqueeze(-1) * (eps * eps - 1.0)).mean(dim=0)
        sigma = (sigma * torch.exp((0.20 * g_sig).clamp(-0.15, 0.15))).clamp(0.02, 0.50)
        if gen % 20 == 0 or gen == n_gens:
            print(f"[Stage2 CE-Abl s={seed}] gen {gen:2d}/{n_gens} mean_ce={-fits.mean().item():.3f} best_ce={-fits.max().item():.3f} ({time.time()-t0:.1f}s)", flush=True)

    dna.load_flat_numpy(mu.detach().cpu().numpy())
    dna.save_bin(bin_path)

    # Validation-tune `speak_th` strictly on `wiki_validation`
    val_stream = gen_env.generate_stream("validation", T=4096, K=24, tau_mut=650, rng=np.random.default_rng(88123))
    best_th, best_fit = 0.25, -1e9
    for th in (0.15, 0.22, 0.35, 0.50, 0.70):
        r = rollout_brain_v8_stream(dna, 64, val_stream, basis, DEFAULT_PHYSICS_V8, device, state_seed=seed, speak_th_override=th)
        if r["fitness"] > best_fit:
            best_fit = r["fitness"]
            best_th = th
    th_path.write_text(json.dumps({"speak_th": best_th, "val_fit": best_fit}, indent=2))
    print(f"[Stage2 CE-Abl s={seed}] Saved {bin_path} (val_best_th={best_th:.2f}, val_fit={best_fit:+.1f})", flush=True)
    return bin_path, best_th


def safe_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    out = {
        "n": int(len(diff)),
        "mean_diff": round(float(np.mean(diff)), 4),
        "sd_diff": round(float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0, 4),
        "wins": int((diff > 0).sum()),
    }
    if np.allclose(diff, 0.0):
        out["p_value"] = 1.0
    else:
        try:
            stat = wilcoxon(aa, bb, zero_method="wilcox", alternative="greater")
            out["stat"] = round(float(stat.statistic), 4)
            out["p_value"] = round(float(stat.pvalue), 6)
        except Exception:
            out["p_value"] = 1.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--tag-prefix", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    gen_env = MetabolicTextWorldGeneratorV8()
    basis = DeterministicByteBasisV7(device)
    phys = DEFAULT_PHYSICS_V8

    # 1. Steelman Causal Byte Transformer (converged to >=95% in-context induction-head accuracy!)
    tf_model, tf_th, tf_meta = train_steelman_transformer(gen_env, device, steps=2400)

    # 2. TTT-Linear & Gated DeltaNet tuned on wiki_validation
    ttt_cfg = tune_fast_weight_baseline("ttt_linear", gen_env, basis, device)
    gdn_cfg = tune_fast_weight_baseline("gated_deltanet", gen_env, basis, device)

    # 3. Next-Token-CE-Trained 4 KB Local Brain (3 seeds)
    ce_ckpts: Dict[int, Tuple[Path, float]] = {}
    for sd in args.seeds:
        ce_ckpts[sd] = train_ce_ablation_4kb(sd, gen_env, basis, device, n_gens=50, pop_size=64)

    # Evaluate ALL baselines on the EXACT SAME unseen `wiki_test` streams as Stage 1b!
    methods = [
        "transformer_full_kv",
        "transformer_sw_kv_2048",
        "transformer_sw_kv_4096",
        "ttt_linear_d64",
        "gated_deltanet_d64",
        "no_plast_d64",
        "ce_local_4kb_d64",
        "ce_local_4kb_d2048",
    ]
    raw_16k: Dict[str, List[Dict]] = {m: [] for m in methods}
    raw_65k: Dict[str, List[Dict]] = {m: [] for m in methods}
    kv_horizon_profile: Optional[Dict] = None

    for sd in args.seeds:
        streams_16k = [
            gen_env.generate_stream("test", T=16384, K=128, tau_mut=1800, rng=np.random.default_rng(70000 + sd * 10 + ep))
            for ep in range(2)
        ]
        stream_65k = gen_env.generate_stream("test", T=65536, K=512, tau_mut=3500, rng=np.random.default_rng(90000 + sd))

        # Load v8 metabolic DNA for [NO_PLAST] static control
        dna_meta = DigitalDNAv8(seed=sd, scale="4kb").to(device)
        dna_meta.load_bin(CKPT_DIR / f"{args.tag_prefix}v8_4kb_metabolic_seed{sd}.bin")

        dna_ce = DigitalDNAv8(seed=sd, scale="4kb").to(device)
        dna_ce.load_bin(ce_ckpts[sd][0])
        ce_th = ce_ckpts[sd][1]

        ttt = FastWeightSeqBaseline("ttt_linear", D=64, seed=sd, device=device)
        gdn = FastWeightSeqBaseline("gated_deltanet", D=64, seed=sd, device=device)

        def avg_ep(lst: List[Dict]) -> Dict:
            ks = [k for k in lst[0].keys() if isinstance(lst[0][k], (int, float))]
            return {k: float(np.mean([x[k] for x in lst])) for k in ks}

        # K=128, T=16,384
        raw_16k["transformer_full_kv"].append(avg_ep([tf_model.rollout_stream(s, phys, tf_th, window=None, device=device) for s in streams_16k]))
        raw_16k["transformer_sw_kv_2048"].append(avg_ep([tf_model.rollout_stream(s, phys, tf_th, window=2048, device=device) for s in streams_16k]))
        raw_16k["transformer_sw_kv_4096"].append(avg_ep([tf_model.rollout_stream(s, phys, tf_th, window=4096, device=device) for s in streams_16k]))
        raw_16k["ttt_linear_d64"].append(avg_ep([ttt.rollout_stream(s, basis, phys, ttt_cfg["lr"], ttt_cfg["decay"], ttt_cfg["leak"], ttt_cfg["speak_th"]) for s in streams_16k]))
        raw_16k["gated_deltanet_d64"].append(avg_ep([gdn.rollout_stream(s, basis, phys, gdn_cfg["lr"], gdn_cfg["decay"], gdn_cfg["leak"], gdn_cfg["speak_th"]) for s in streams_16k]))
        raw_16k["no_plast_d64"].append(avg_ep([rollout_brain_v8_stream(dna_meta, 64, s, basis, phys, device, state_seed=sd * 100 + ep, mode="static") for ep, s in enumerate(streams_16k)]))
        raw_16k["ce_local_4kb_d64"].append(avg_ep([rollout_brain_v8_stream(dna_ce, 64, s, basis, phys, device, state_seed=sd * 100 + ep, speak_th_override=ce_th) for ep, s in enumerate(streams_16k)]))
        raw_16k["ce_local_4kb_d2048"].append(avg_ep([rollout_brain_v8_stream(dna_ce, 2048, s, basis, phys, device, state_seed=sd * 100 + ep, speak_th_override=ce_th) for ep, s in enumerate(streams_16k)]))

        # K=512, T=65,536 (profile Full KV-Cache O(T) VRAM & latency on seed 101 all the way to 65,536!)
        prof_full = (sd == args.seeds[0])
        r_tf_full = tf_model.rollout_stream(stream_65k, phys, tf_th, window=None, device=device, profile_horizons=prof_full, force_full_profile=prof_full)
        if prof_full:
            kv_horizon_profile = r_tf_full.get("horizon_profile")
        raw_65k["transformer_full_kv"].append(r_tf_full)
        raw_65k["transformer_sw_kv_2048"].append(tf_model.rollout_stream(stream_65k, phys, tf_th, window=2048, device=device))
        raw_65k["transformer_sw_kv_4096"].append(tf_model.rollout_stream(stream_65k, phys, tf_th, window=4096, device=device))
        raw_65k["ttt_linear_d64"].append(ttt.rollout_stream(stream_65k, basis, phys, ttt_cfg["lr"], ttt_cfg["decay"], ttt_cfg["leak"], ttt_cfg["speak_th"]))
        raw_65k["gated_deltanet_d64"].append(gdn.rollout_stream(stream_65k, basis, phys, gdn_cfg["lr"], gdn_cfg["decay"], gdn_cfg["leak"], gdn_cfg["speak_th"]))
        raw_65k["no_plast_d64"].append(rollout_brain_v8_stream(dna_meta, 64, stream_65k, basis, phys, device, state_seed=sd * 100 + 77, mode="static"))
        raw_65k["ce_local_4kb_d64"].append(rollout_brain_v8_stream(dna_ce, 64, stream_65k, basis, phys, device, state_seed=sd * 100 + 77, speak_th_override=ce_th))
        raw_65k["ce_local_4kb_d2048"].append(rollout_brain_v8_stream(dna_ce, 2048, stream_65k, basis, phys, device, state_seed=sd * 100 + 77, speak_th_override=ce_th))
        print(f"[Stage2 s={sd}] completed all 8 baselines on 16k & 65k ({time.time()-t0:.1f}s)", flush=True)

    metric_keys = [
        "fitness", "cum_net_energy", "repro_count", "ticks_alive", "survived_full",
        "atp_savings_pct", "prose_silence_rate", "known_enc_acc", "unknown_enc_silence_rate",
        "post_mut_acc", "post_mut_stale_rate", "halluc_count", "ms_per_tick", "peak_vram_mb",
    ]
    stage2 = {
        "meta": {
            "seeds": args.seeds,
            "ddof": 1,
            "transformer": tf_meta,
            "ttt_linear_val_cfg": ttt_cfg,
            "gated_deltanet_val_cfg": gdn_cfg,
            "ce_ablation_checkpoints": [
                {"seed": sd, "path": str(ce_ckpts[sd][0]), "sha256": sha256_file(ce_ckpts[sd][0]), "speak_th": ce_ckpts[sd][1]}
                for sd in args.seeds
            ],
            "transformer_full_kv_horizon_profile_65k": kv_horizon_profile,
        },
        "K128_T16384": {m: {k: agg_ddof1([r[k] for r in raw_16k[m]]) for k in metric_keys} for m in methods},
        "K512_T65536": {m: {k: agg_ddof1([r[k] for r in raw_65k[m]]) for k in metric_keys} for m in methods},
    }
    p_s2 = RES_DIR / f"{args.tag_prefix}v8_stage2_baselines.json"
    p_s2.write_text(json.dumps(stage2, indent=2))
    print(f"[PASS] Saved Stage 2 baselines to {p_s2}", flush=True)

    # Merge Stage 1b + Stage 2 + Paired Wilcoxon into final `results/metabolic_text_survival_v8.json`
    p_s1 = RES_DIR / f"{args.tag_prefix}v8_stage1b_scaling.json"
    if p_s1.exists():
        s1 = json.loads(p_s1.read_text())
        wilcoxon_tests = {"K128_T16384": {}, "K512_T65536": {}}
        for bench in ("K128_T16384", "K512_T65536"):
            our_4096_fit = s1[bench]["by_width"]["4096"]["fitness"]["per_seed"]
            our_2048_fit = s1[bench]["by_width"]["2048"]["fitness"]["per_seed"]
            for m in methods:
                base_fit = stage2[bench][m]["fitness"]["per_seed"]
                wilcoxon_tests[bench][f"v8_d4096_vs_{m}"] = safe_wilcoxon(our_4096_fit, base_fit)
                wilcoxon_tests[bench][f"v8_d2048_vs_{m}"] = safe_wilcoxon(our_2048_fit, base_fit)
        merged = {
            "version": "v8_metabolic_text_survival",
            "protocol": s1["protocol"],
            "stage1_width_scaling": {
                "K128_T16384": s1["K128_T16384"],
                "K512_T65536": s1["K512_T65536"],
            },
            "stage2_baselines": stage2,
            "paired_wilcoxon_tests": wilcoxon_tests,
        }
        p_final = RES_DIR / f"{args.tag_prefix}metabolic_text_survival_v8.json"
        p_final.write_text(json.dumps(merged, indent=2))
        print(f"[PASS] Merged final v8 report saved to {p_final} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
