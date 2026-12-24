"""
Iteration 5 (v5) — "Scaling Local Optimizers Up" (Strict Zero-Crutch Bitter-Lesson Constitution):
Pure Universal 3-Cell Zero-Softmax, Zero-NLMS, Zero-Loopback, Self-Timed Autonomous Continuous Brain.

Aligned 1-to-1 with the StreamDNA v7.1 Bitter-Lesson constitution:
  1. ZERO external mode switches (`think_mode`, `think_flag`), ZERO external schedules (`K_denoise`,
     `sigma_k`, `sigma_gate`), ZERO hidden second passes (`self_consistency_learn`, `h1_override`),
     ZERO Layer-0 hallucination loopback (`0.5 * xi`), ZERO Softmax/Attention/Embedding/NLMS,
     ZERO manual feature engineering (`1 - c_depth`, `1 - bu_pres`, `td * bu`), ZERO magic output caps
     or non-zero `W_td` initializations.
  2. Universal 3-Cell Immutable Digital DNA (`C_theta + L_phi + G_omega`):
       - C_theta (9 -> h_c -> 6): [u, bu, td, rate, u_rms, r_prev, c_depth, c_time, 1]
           -> (leak, beta_in, drv, rel_th, flr_th, noise_amp)
         1-line membrane update: un_raw = (1 - leak) * u + beta_in * drv + eps_n,
         un = 3.5 * tanh(un_raw / 3.5), with branchless spontaneous noise `(1 - g_out_prev) * noise_amp * eps`.
       - L_phi   (8 -> h_l -> 3): [x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, 1]
           -> dw_unit = (1 - m_in) * pre_g * (tanh(err_unit) * tanh(o0) - relu_tanh(o1) * w_unit)
           -> dm      = pre_g * tanh(o2),  m clamped to [0.0, 0.96].
       - G_omega (6 -> h_g -> 1): [r_0, x0h_rel, top_rms, top_rdelt, u1_delta_rel, 1]
           -> g_out = relu_tanh(o) in [0, 1).
  3. Parameterized DNA-Capacity Scaling (`scale in {"small", "base", "large"}`):
       - small: (h_c=10, h_l=7,  h_g=4)  ->   265 float32 = 1,060 bytes (1.04 KB)
       - base:  (h_c=20, h_l=14, h_g=8)  ->   520 float32 = 2,080 bytes (2.03 KB)
       - large: (h_c=40, h_l=28, h_g=16) -> 1,030 float32 = 4,120 bytes (4.02 KB)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DNA_SCALES_V5: Dict[str, Tuple[int, int, int]] = {
    # (C_HID, L_HID, G_HID) -> 1x : 2x : 4x scaling
    "small": (10, 7, 4),    #   265 floats = 1,060 B (1.04 KB)
    "base": (20, 14, 8),    #   520 floats = 2,080 B (2.03 KB)
    "large": (40, 28, 16),  # 1,030 floats = 4,120 B (4.02 KB)
}


def relu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1) activation that is EXACTLY 0.0 for x <= 0."""
    return torch.tanh(F.relu(x))


def safe_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x.clamp(-16.0, 16.0))


def safe_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.clamp(-16.0, 16.0))


# ============================================================================
# 1. Pure Universal 3-Cell Immutable Digital DNA v5 (~1 KB / ~2 KB / ~4 KB)
# ============================================================================
class DigitalDNAv5(nn.Module):
    """
    Universal 3-Cell Immutable Digital DNA:
      - C_theta (9 -> h_c -> 6): local neuron cell
      - L_phi   (8 -> h_l -> 3): local 3-factor metaplastic synaptic cell
      - G_omega (6 -> h_g -> 1): pure internal output/motor gate
    """

    C_IN, C_OUT = 9, 6
    L_IN, L_OUT = 8, 3
    G_IN, G_OUT = 6, 1

    def __init__(self, seed: int = 101, scale: str = "base"):
        super().__init__()
        if scale not in DNA_SCALES_V5:
            raise ValueError(f"Unknown scale '{scale}'; choose from {list(DNA_SCALES_V5)}")
        self.scale = scale
        self.c_hid, self.l_hid, self.g_hid = DNA_SCALES_V5[scale]

        gen = torch.Generator()
        gen.manual_seed(seed)

        # C_theta: [u, bu, td, rate, u_rms, r_prev, c_depth, c_time, 1] -> [leak, beta_in, drv, rel_th, flr_th, noise_amp]
        c_s = math.sqrt(20.0 / float(self.c_hid))
        self.c_w1 = nn.Parameter(torch.randn(self.c_hid, self.C_IN, generator=gen) * 0.60)
        self.c_w2 = nn.Parameter(torch.randn(self.C_OUT, self.c_hid, generator=gen) * (0.20 * c_s))
        self.c_b2 = nn.Parameter(torch.tensor([0.0, 0.5, 0.0, 0.0, 0.05, 0.35], dtype=torch.float32))

        # L_phi: [x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, 1] -> [hebb, decay, dm]
        l_s = math.sqrt(14.0 / float(self.l_hid))
        self.l_w1 = nn.Parameter(torch.randn(self.l_hid, self.L_IN, generator=gen) * 0.25)
        self.l_w2 = nn.Parameter(torch.randn(self.L_OUT, self.l_hid, generator=gen) * (0.15 * l_s))
        self.l_b2 = nn.Parameter(torch.tensor([0.50, -0.80, 0.20], dtype=torch.float32))

        # G_omega: [r_0, x0h_rel, top_rms, top_rdelt, u1_delta_rel, 1] -> g_out in [0, 1)
        g_s = math.sqrt(8.0 / float(self.g_hid))
        self.g_w1 = nn.Parameter(torch.randn(self.g_hid, self.G_IN, generator=gen) * 0.50)
        self.g_w2 = nn.Parameter(torch.randn(self.G_OUT, self.g_hid, generator=gen) * (0.20 * g_s))
        self.g_b2 = nn.Parameter(torch.tensor([0.45], dtype=torch.float32))

    def num_floats(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_bytes(self) -> int:
        return self.num_floats() * 4

    def to_flat_numpy(self) -> np.ndarray:
        parts = [p.detach().cpu().float().contiguous().view(-1).numpy() for p in self.parameters()]
        return np.concatenate(parts, axis=0).astype(np.float32)

    def load_flat_numpy(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if arr.size != self.num_floats():
            raise ValueError(f"Expected {self.num_floats()} floats for scale='{self.scale}', got {arr.size}")
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                chunk = torch.from_numpy(arr[offset : offset + n].copy()).view_as(p).to(p.device, p.dtype)
                p.copy_(chunk)
                offset += n

    def save_bin(self, path: Path | str) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_flat_numpy().tobytes()
        path.write_bytes(raw)
        return len(raw)

    def load_bin(self, path: Path | str) -> None:
        raw = Path(path).read_bytes()
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        self.load_flat_numpy(arr)

    def eval_neuron(
        self,
        u: torch.Tensor,
        bu: torch.Tensor,
        td: torch.Tensor,
        rate: torch.Tensor,
        u_rms: torch.Tensor,
        r_prev: torch.Tensor,
        c_depth: torch.Tensor,
        c_time: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ones = torch.ones_like(u)
        x = torch.stack([u, bu, td, rate, u_rms, r_prev, c_depth, c_time, ones], dim=-1)  # [B, D, 9]
        h = F.silu(F.linear(x, self.c_w1))
        o = F.linear(h, self.c_w2, self.c_b2)
        leak = safe_sigmoid(o[..., 0])
        beta_in = safe_sigmoid(o[..., 1])
        drv = o[..., 2]
        rel_th = safe_sigmoid(o[..., 3])
        flr_th = relu_tanh(o[..., 4])
        noise_amp = relu_tanh(o[..., 5])
        return leak, beta_in, drv, rel_th, flr_th, noise_amp

    def eval_synapse(
        self,
        x_pre: torch.Tensor,
        err_unit: torch.Tensor,
        yp_unit: torch.Tensor,
        w_unit: torch.Tensor,
        m: torch.Tensor,
        r_layer: torch.Tensor,
        pre_energy: torch.Tensor,
        ablate_m: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Universal Local 3-Factor Metaplastic Synaptic Cell L_phi (ZERO NLMS crutch).
        Physical conservation laws:
          1. Exact locality:         x_pre == 0 => dw == 0, dm == 0
          2. Exact equilibrium:      err_unit == 0 => Hebbian term == 0
          3. Zero forced leak:       decay = relu_tanh(o1) >= 0 (exact 0 when o1 <= 0)
          4. Metaplastic protection: (1 - m_in) attenuates plastic drift up to 25x (m in [0, 0.96])
        """
        m_in = torch.zeros_like(m) if ablate_m else m
        ones = torch.ones_like(w_unit)
        x = torch.stack([x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, ones], dim=-1)
        h = F.silu(F.linear(x, self.l_w1))
        o = F.linear(h, self.l_w2, self.l_b2)

        pre_g = safe_tanh(x_pre.abs())
        hebb = safe_tanh(err_unit) * safe_tanh(o[..., 0])
        decay = relu_tanh(o[..., 1])
        dw_unit = (1.0 - m_in) * pre_g * (hebb - decay * w_unit)
        if ablate_m:
            dm = torch.zeros_like(m)
        else:
            dm = pre_g * safe_tanh(o[..., 2])
        return dw_unit, dm

    def eval_gate(
        self,
        r_0: torch.Tensor,
        x0h_rel: torch.Tensor,
        top_rms: torch.Tensor,
        top_rdelt: torch.Tensor,
        u1_delta_rel: torch.Tensor,
    ) -> torch.Tensor:
        """Pure internal cortical output/motor gate G_omega (ZERO external mode or schedule input)."""
        ones = torch.ones_like(r_0)
        x = torch.stack([r_0, x0h_rel, top_rms, top_rdelt, u1_delta_rel, ones], dim=-1)
        h = F.silu(F.linear(x, self.g_w1))
        o = F.linear(h, self.g_w2, self.g_b2).squeeze(-1)
        return relu_tanh(o)


# ============================================================================
# 2. Persistent Continuous Brain State v5 (with built-in `expand_batch`)
# ============================================================================
@dataclass
class BrainStateV5:
    u: List[torch.Tensor]
    h: List[torch.Tensor]
    h_prev: List[torch.Tensor]
    rate: List[torch.Tensor]
    x_hat: List[torch.Tensor]
    x_pred: List[torch.Tensor]
    W_bu: List[torch.Tensor]
    M_bu: List[torch.Tensor]
    W_td: List[torch.Tensor]
    M_td: List[torch.Tensor]
    block_active: List[torch.Tensor]
    block_active_prev: List[torch.Tensor]
    block_used: List[torch.Tensor]
    last_r_layer: List[torch.Tensor]
    g_out: torch.Tensor
    last_r0: torch.Tensor
    x0_rms_ema: torch.Tensor
    ticks: int = 0
    active_blocks_sum: int = 0
    total_blocks_sum: int = 0

    def detach(self) -> "BrainStateV5":
        return BrainStateV5(
            u=[t.detach() for t in self.u],
            h=[t.detach() for t in self.h],
            h_prev=[t.detach() for t in self.h_prev],
            rate=[t.detach() for t in self.rate],
            x_hat=[t.detach() for t in self.x_hat],
            x_pred=[t.detach() for t in self.x_pred],
            W_bu=[t.detach() for t in self.W_bu],
            M_bu=[t.detach() for t in self.M_bu],
            W_td=[t.detach() for t in self.W_td],
            M_td=[t.detach() for t in self.M_td],
            block_active=[t.detach() for t in self.block_active],
            block_active_prev=[t.detach() for t in self.block_active_prev],
            block_used=[t.detach() for t in self.block_used],
            last_r_layer=[t.detach() for t in self.last_r_layer],
            g_out=self.g_out.detach(),
            last_r0=self.last_r0.detach(),
            x0_rms_ema=self.x0_rms_ema.detach(),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def clone(self) -> "BrainStateV5":
        return BrainStateV5(
            u=[t.clone() for t in self.u],
            h=[t.clone() for t in self.h],
            h_prev=[t.clone() for t in self.h_prev],
            rate=[t.clone() for t in self.rate],
            x_hat=[t.clone() for t in self.x_hat],
            x_pred=[t.clone() for t in self.x_pred],
            W_bu=[t.clone() for t in self.W_bu],
            M_bu=[t.clone() for t in self.M_bu],
            W_td=[t.clone() for t in self.W_td],
            M_td=[t.clone() for t in self.M_td],
            block_active=[t.clone() for t in self.block_active],
            block_active_prev=[t.clone() for t in self.block_active_prev],
            block_used=[t.clone() for t in self.block_used],
            last_r_layer=[t.clone() for t in self.last_r_layer],
            g_out=self.g_out.clone(),
            last_r0=self.last_r0.clone(),
            x0_rms_ema=self.x0_rms_ema.clone(),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def expand_batch(self, mult: int) -> "BrainStateV5":
        if mult == 1:
            return self.clone()
        return BrainStateV5(
            u=[t.repeat_interleave(mult, dim=0) for t in self.u],
            h=[t.repeat_interleave(mult, dim=0) for t in self.h],
            h_prev=[t.repeat_interleave(mult, dim=0) for t in self.h_prev],
            rate=[t.repeat_interleave(mult, dim=0) for t in self.rate],
            x_hat=[t.repeat_interleave(mult, dim=0) for t in self.x_hat],
            x_pred=[t.repeat_interleave(mult, dim=0) for t in self.x_pred],
            W_bu=[t.repeat_interleave(mult, dim=0) for t in self.W_bu],
            M_bu=[t.repeat_interleave(mult, dim=0) for t in self.M_bu],
            W_td=[t.repeat_interleave(mult, dim=0) for t in self.W_td],
            M_td=[t.repeat_interleave(mult, dim=0) for t in self.M_td],
            block_active=[t.repeat_interleave(mult, dim=0) for t in self.block_active],
            block_active_prev=[t.repeat_interleave(mult, dim=0) for t in self.block_active_prev],
            block_used=[t.repeat_interleave(mult, dim=0) for t in self.block_used],
            last_r_layer=[t.repeat_interleave(mult, dim=0) for t in self.last_r_layer],
            g_out=self.g_out.repeat_interleave(mult, dim=0),
            last_r0=self.last_r0.repeat_interleave(mult, dim=0),
            x0_rms_ema=self.x0_rms_ema.repeat_interleave(mult, dim=0),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def wipe_activations(self) -> "BrainStateV5":
        return BrainStateV5(
            u=[torch.zeros_like(t) for t in self.u],
            h=[torch.zeros_like(t) for t in self.h],
            h_prev=[torch.zeros_like(t) for t in self.h_prev],
            rate=[torch.zeros_like(t) for t in self.rate],
            x_hat=[torch.zeros_like(t) for t in self.x_hat],
            x_pred=[torch.zeros_like(t) for t in self.x_pred],
            W_bu=[t.clone() for t in self.W_bu],
            M_bu=[t.clone() for t in self.M_bu],
            W_td=[t.clone() for t in self.W_td],
            M_td=[t.clone() for t in self.M_td],
            block_active=[torch.zeros_like(t) for t in self.block_active],
            block_active_prev=[torch.zeros_like(t) for t in self.block_active_prev],
            block_used=[t.clone() for t in self.block_used],
            last_r_layer=[torch.zeros_like(t) for t in self.last_r_layer],
            g_out=torch.zeros_like(self.g_out),
            last_r0=torch.ones_like(self.last_r0),
            x0_rms_ema=self.x0_rms_ema.clone(),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )


# ============================================================================
# 3. ContinuousBrainV5: Pure Single-Pass Zero-Crutch Predictive Stack
# ============================================================================
class ContinuousBrainV5:
    def __init__(
        self,
        dims: Sequence[int],
        block_size: int = 16,
        device: Optional[torch.device] = None,
    ):
        if len(dims) < 2:
            raise ValueError("dims must have at least 2 layers [D_0, D_1, ...]")
        self.dims = [int(d) for d in dims]
        self.n_layers = len(self.dims)
        self.block_size = int(block_size)
        self.n_blocks = [(d + self.block_size - 1) // self.block_size for d in self.dims]
        self.device = device if device is not None else torch.device("cpu")

        self._c_depth: List[torch.Tensor] = []
        self._c_time: List[torch.Tensor] = []
        for l in range(self.n_layers):
            D = self.dims[l]
            cd = float(l - 1) / float(self.n_layers - 2) if (self.n_layers > 2 and l >= 1) else 0.0
            self._c_depth.append(torch.full((1, D), cd, dtype=torch.float32, device=self.device))
            if D > 1:
                ct = torch.linspace(0.0, 1.0, D, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                ct = torch.full((1, 1), 0.5, dtype=torch.float32, device=self.device)
            self._c_time.append(ct)

    def init_state(self, batch_size: int, seed: int = 0) -> BrainStateV5:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 95001)

        u, h, h_prev, rate, x_hat, x_pred = [], [], [], [], [], []
        block_active, block_active_prev, block_used = [], [], []
        last_r_layer = []
        for l, D in enumerate(self.dims):
            z = torch.zeros(batch_size, D, dtype=torch.float32, device=self.device)
            u.append(z)
            h.append(z.clone())
            h_prev.append(z.clone())
            rate.append(z.clone())
            x_hat.append(z.clone())
            x_pred.append(z.clone())
            zb = torch.zeros(batch_size, self.n_blocks[l], dtype=torch.bool, device=self.device)
            block_active.append(zb)
            block_active_prev.append(zb.clone())
            block_used.append(zb.clone())
            last_r_layer.append(torch.zeros(batch_size, dtype=torch.float32, device=self.device))

        W_bu, M_bu, W_td, M_td = [], [], [], []
        for l in range(self.n_layers - 1):
            D_lo, D_hi = self.dims[l], self.dims[l + 1]
            raw = torch.randn(batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
            raw = raw / torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + 1e-8)
            W_bu.append(raw.to(self.device))
            M_bu.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            # Clean zero top-down init at ALL layers (zero magic constants!)
            W_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            M_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))

        init_rms = 1.0 / math.sqrt(float(self.dims[0]))
        return BrainStateV5(
            u=u,
            h=h,
            h_prev=h_prev,
            rate=rate,
            x_hat=x_hat,
            x_pred=x_pred,
            W_bu=W_bu,
            M_bu=M_bu,
            W_td=W_td,
            M_td=M_td,
            block_active=block_active,
            block_active_prev=block_active_prev,
            block_used=block_used,
            last_r_layer=last_r_layer,
            g_out=torch.zeros(batch_size, dtype=torch.float32, device=self.device),
            last_r0=torch.ones(batch_size, dtype=torch.float32, device=self.device),
            x0_rms_ema=torch.full((batch_size,), init_rms, dtype=torch.float32, device=self.device),
            ticks=0,
            active_blocks_sum=0,
            total_blocks_sum=0,
        )

    def _project_topdown(self, h_src: List[torch.Tensor], W_td: List[torch.Tensor]) -> List[torch.Tensor]:
        out_hat: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            out_hat.append(torch.einsum("bk,bki->bi", h_src[l + 1], W_td[l]))
        out_hat.append(torch.zeros_like(h_src[-1]))
        return out_hat

    def _compute_residuals(
        self,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor],
        h_curr: List[torch.Tensor],
        x_pred: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        err_pred: List[torch.Tensor] = []
        layer_res: List[torch.Tensor] = []
        src_rms_list: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            src = x0_ext if l == 0 else h_curr[l]
            if l == 0 and ext_mask is not None:
                di = ext_mask * (src - x_pred[l])
                den2 = (ext_mask * src * src).sum(dim=-1)
                rms = torch.sqrt((ext_mask * src * src).mean(dim=-1) + 1e-4)
            else:
                di = src - x_pred[l]
                den2 = (src * src).sum(dim=-1)
                rms = torch.sqrt((src * src).mean(dim=-1) + 1e-4)
            num2 = (di * di).sum(dim=-1)
            rl = torch.sqrt(num2 + 1e-8) / (torch.sqrt(den2 + 1e-8) + 0.15)
            err_pred.append(di)
            layer_res.append(rl)
            src_rms_list.append(rms)
        err_pred.append(torch.zeros_like(h_curr[-1]))
        layer_res.append(layer_res[-1])
        src_rms_list.append(src_rms_list[-1])
        return err_pred, layer_res, src_rms_list

    def _forward_layers(
        self,
        dna: DigitalDNAv5,
        x0_bu: torch.Tensor,
        u_in: List[torch.Tensor],
        h_in: List[torch.Tensor],
        rate_in: List[torch.Tensor],
        x_pred: List[torch.Tensor],
        W_bu: List[torch.Tensor],
        block_used: List[torch.Tensor],
        last_r_layer: List[torch.Tensor],
        g_out_prev: torch.Tensor,
        eval_frozen: bool,
        disable_td: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        B_sz = x0_bu.shape[0]
        # Branchless spontaneous membrane noise naturally quiets as g_out_prev -> 1
        free_factor = (1.0 - g_out_prev).unsqueeze(-1)

        u_new: List[torch.Tensor] = [u_in[0]]
        h_new: List[torch.Tensor] = [h_in[0]]
        rate_new: List[torch.Tensor] = [rate_in[0]]
        act_new: List[torch.Tensor] = [torch.zeros(B_sz, self.n_blocks[0], dtype=torch.bool, device=self.device)]

        top_delta2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        top_norm2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        u1_delta_rel = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        soft_act_sum = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        for l in range(1, self.n_layers):
            D = self.dims[l]
            NB = self.n_blocks[l]
            BS = self.block_size
            src_lo = x0_bu if l == 1 else h_new[l - 1]

            if (l + 1 < self.n_layers) and (not disable_td):
                td_raw = x_pred[l]
                td_raw = td_raw - td_raw.mean(dim=-1, keepdim=True)
                td_rms = torch.sqrt((td_raw * td_raw).mean(dim=-1, keepdim=True) + 0.04)
                td = td_raw / td_rms
            else:
                td = torch.zeros(B_sz, D, dtype=torch.float32, device=self.device)

            if eval_frozen:
                used_mask_unit = block_used[l].repeat_interleave(BS, dim=-1)[:, :D].float()
            else:
                used_mask_unit = None

            bu_raw = torch.einsum("bki,bi->bk", W_bu[l - 1], src_lo)
            bu_raw = bu_raw - bu_raw.mean(dim=-1, keepdim=True)
            if used_mask_unit is not None:
                bu_raw = bu_raw * used_mask_unit
            bu_rms_val = torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 0.04)
            bu = bu_raw / bu_rms_val

            u_rms_val = torch.sqrt((u_in[l] * u_in[l]).mean(dim=-1, keepdim=True) + 1e-6)
            u_rms_exp = u_rms_val.expand(B_sz, D)
            r_prev_exp = safe_tanh(last_r_layer[l - 1]).unsqueeze(-1).expand(B_sz, D)

            c_depth = self._c_depth[l].expand(B_sz, D)
            c_time = self._c_time[l].expand(B_sz, D)

            leak, beta_in, drv, rel_th, flr_th, namp = dna.eval_neuron(
                u_in[l],
                bu,
                td,
                rate_in[l],
                u_rms_exp,
                r_prev_exp,
                c_depth,
                c_time,
            )

            # Strictly branchless spontaneous noise & 1-line membrane integration
            if rng is not None:
                eps = torch.randn((B_sz, D), generator=rng, dtype=torch.float32, device="cpu").to(self.device)
            else:
                eps = torch.randn((B_sz, D), dtype=torch.float32, device=self.device)
            eps_n = free_factor * namp * eps
            un_raw = (1.0 - leak) * u_in[l] + beta_in * drv + eps_n
            un = 3.5 * torch.tanh(un_raw / 3.5)
            if used_mask_unit is not None:
                un = un * used_mask_unit

            if l == 1:
                du1 = un - u_in[1]
                u1_delta_rel = torch.sqrt((du1 * du1).sum(dim=-1) / ((un * un).sum(dim=-1) + 0.04) + 1e-6)

            pad = NB * BS - D
            if pad > 0:
                un_p = F.pad(un, (0, pad))
                rth_p = F.pad(rel_th, (0, pad))
                fth_p = F.pad(flr_th, (0, pad))
                cnt = torch.full((1, NB), float(BS), dtype=torch.float32, device=self.device)
                cnt[0, -1] = float(D - (NB - 1) * BS)
            else:
                un_p, rth_p, fth_p = un, rel_th, flr_th
                cnt = float(BS)

            un_blk = un_p.view(B_sz, NB, BS)
            rth_blk = rth_p.view(B_sz, NB, BS)
            fth_blk = fth_p.view(B_sz, NB, BS)

            pos_blk = F.relu(un_blk)
            S_b = torch.sqrt((pos_blk * pos_blk).sum(dim=-1) / cnt + 1e-6)
            if eval_frozen:
                S_b = S_b * block_used[l].float()
            S_max = S_b.max(dim=-1, keepdim=True).values

            rth_mean = rth_blk.sum(dim=-1) / cnt
            fth_mean = fth_blk.sum(dim=-1) / cnt
            g_b = F.relu(S_b - (rth_mean * S_max + fth_mean))
            if eval_frozen:
                g_b = g_b * block_used[l].float()

            soft_act_sum = soft_act_sum + torch.tanh(8.0 * g_b).mean()

            h_raw_blk = g_b.unsqueeze(-1) * pos_blk
            blk_h2 = (h_raw_blk * h_raw_blk).sum(dim=-1, keepdim=True)
            hn_blk = h_raw_blk / (0.25 + torch.sqrt(blk_h2 + 1e-6))
            hn_flat = hn_blk.view(B_sz, NB * BS)[:, :D]

            lay_h2 = (hn_flat * hn_flat).sum(dim=-1, keepdim=True)
            hn = hn_flat / torch.sqrt(lay_h2 + 0.25)

            if l == self.n_layers - 1:
                dh = hn - h_in[l]
                top_delta2 = (dh * dh).sum(dim=-1)
                top_norm2 = (hn * hn).sum(dim=-1)

            ra = 0.10 * leak
            rn = (1.0 - ra) * rate_in[l] + ra * hn
            act_b = (g_b > 0.0)

            u_new.append(un)
            h_new.append(hn)
            rate_new.append(rn)
            act_new.append(act_b)

        soft_act_frac = soft_act_sum / float(max(1, self.n_layers - 1))
        return u_new, h_new, rate_new, act_new, top_delta2, top_norm2, u1_delta_rel, soft_act_frac

    def _apply_plasticity(
        self,
        dna: DigitalDNAv5,
        h_td_src: List[torch.Tensor],
        h_bu_src: List[torch.Tensor],
        err_pred: List[torch.Tensor],
        x_pred: List[torch.Tensor],
        layer_res: List[torch.Tensor],
        src_rms: List[torch.Tensor],
        W_bu: List[torch.Tensor],
        M_bu: List[torch.Tensor],
        W_td: List[torch.Tensor],
        M_td: List[torch.Tensor],
        block_active_td: List[torch.Tensor],
        block_active_bu: List[torch.Tensor],
        block_used: List[torch.Tensor],
        mode: str = "full",
        delta_lr: float = 0.02,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        if mode == "static":
            used_out = [block_used[0]]
            for l in range(1, self.n_layers):
                used_out.append(block_used[l] | block_active_bu[l] | block_active_td[l])
            return W_bu, M_bu, W_td, M_td, used_out

        ablate_m = (mode == "no_m")
        W_bu_new, M_bu_new, W_td_new, M_td_new = [], [], [], []
        used_out = [block_used[0]]

        for l in range(self.n_layers - 1):
            D_lo, D_hi = self.dims[l], self.dims[l + 1]
            ep_lo = err_pred[l]
            xp_lo = x_pred[l]
            rl = layer_res[l]
            rms_l = src_rms[l].view(-1, 1, 1)

            hp = h_td_src[l + 1]
            hc = h_bu_src[l + 1]
            hp_en = (hp * hp).sum(dim=-1)
            hc_en = (hc * hc).sum(dim=-1)

            inv_rms = 1.0 / rms_l
            ep_td_u = (ep_lo.unsqueeze(1) * inv_rms).expand(-1, D_hi, D_lo)
            xp_td_u = (xp_lo.unsqueeze(1) * inv_rms).expand(-1, D_hi, D_lo)
            w_td_u = W_td[l] * inv_rms

            ep_n2 = (ep_lo * ep_lo).sum(dim=-1, keepdim=True)
            inv_ep = 1.0 / torch.sqrt(ep_n2 + 0.04)
            ep_bu_u = (ep_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)
            xp_bu_u = (xp_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)

            hp_exp = hp.unsqueeze(-1).expand(-1, D_hi, D_lo)
            hc_exp = hc.unsqueeze(-1).expand(-1, D_hi, D_lo)
            rl_exp = rl.view(-1, 1, 1).expand(-1, D_hi, D_lo)
            hp_en_exp = hp_en.view(-1, 1, 1).expand(-1, D_hi, D_lo)
            hc_en_exp = hc_en.view(-1, 1, 1).expand(-1, D_hi, D_lo)

            if mode == "delta":
                dw_td = delta_lr * hp_exp * ep_lo.unsqueeze(1).expand(-1, D_hi, D_lo)
                dw_bu = delta_lr * hc_exp * ep_bu_u
                w_td_n = (W_td[l] + dw_td).clamp(-3.5, 3.5)
                m_td_n = M_td[l]
                w_bu_n = (W_bu[l] + dw_bu).clamp(-3.5, 3.5)
                m_bu_n = M_bu[l]
            else:
                B_sz = hp_exp.shape[0]
                dw_both, dm_both = dna.eval_synapse(
                    torch.cat([hp_exp, hc_exp], dim=0),
                    torch.cat([ep_td_u, ep_bu_u], dim=0),
                    torch.cat([xp_td_u, xp_bu_u], dim=0),
                    torch.cat([w_td_u, W_bu[l]], dim=0),
                    torch.cat([M_td[l], M_bu[l]], dim=0),
                    torch.cat([rl_exp, rl_exp], dim=0),
                    torch.cat([hp_en_exp, hc_en_exp], dim=0),
                    ablate_m=ablate_m,
                )
                dw_td_u, dw_bu = dw_both[:B_sz], dw_both[B_sz:]
                dm_td, dm_bu = dm_both[:B_sz], dm_both[B_sz:]
                w_td_n = (W_td[l] + rms_l * dw_td_u).clamp(-3.5, 3.5)
                m_td_n = (M_td[l] + 0.50 * dm_td).clamp(0.0, 0.96)
                w_bu_n = (W_bu[l] + dw_bu).clamp(-3.5, 3.5)
                m_bu_n = (M_bu[l] + 0.50 * dm_bu).clamp(0.0, 0.96)

            W_td_new.append(w_td_n)
            M_td_new.append(m_td_n)
            W_bu_new.append(w_bu_n)
            M_bu_new.append(m_bu_n)
            used_out.append(block_used[l + 1] | block_active_td[l + 1] | block_active_bu[l + 1])

        return W_bu_new, M_bu_new, W_td_new, M_td_new, used_out

    def step(
        self,
        dna: DigitalDNAv5,
        state: BrainStateV5,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor] = None,
        learn: bool = True,
        mode: str = "full",
        delta_lr: float = 0.02,
        disable_td: bool = False,
        eval_frozen: bool = False,
        track_stats: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[BrainStateV5, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONE single universal continuous predictive-coding step (zero mode flags, zero hidden 2nd pass)."""
        B_sz = x0_ext.shape[0]
        h_prev = [t for t in state.h]
        act_prev = [t for t in state.block_active]

        # Strictly pure physical sensory input (ZERO Layer-0 loopback!)
        xo = ext_mask * x0_ext if ext_mask is not None else x0_ext
        obs_n2 = (xo * xo).sum(dim=-1, keepdim=True)
        x0_bu = xo / torch.sqrt(obs_n2 + 0.04)

        # Smooth dimension-invariant sensory RMS tracker (zero hard threshold!)
        cur_rms = torch.sqrt((xo * xo).mean(dim=-1) + 1e-8)
        has_obs = torch.tanh(obs_n2.squeeze(-1) * 10.0)
        x0_rms_ema = (1.0 - 0.15 * has_obs) * state.x0_rms_ema + (0.15 * has_obs) * cur_rms

        x_pred = self._project_topdown(h_prev, state.W_td)

        u_new, h_new, rate_new, act_new, top_delta2, top_norm2, u1_delta_rel, soft_act_frac = self._forward_layers(
            dna=dna,
            x0_bu=x0_bu,
            u_in=state.u,
            h_in=state.h,
            rate_in=state.rate,
            x_pred=x_pred,
            W_bu=state.W_bu,
            block_used=state.block_used,
            last_r_layer=state.last_r_layer,
            g_out_prev=state.g_out,
            eval_frozen=eval_frozen,
            disable_td=disable_td,
            rng=rng,
        )

        err_pred, layer_res, src_rms = self._compute_residuals(x0_ext, ext_mask, h_new, x_pred)
        last_r0 = layer_res[0]

        W_bu_n, M_bu_n, W_td_n, M_td_n = state.W_bu, state.M_bu, state.W_td, state.M_td
        if eval_frozen:
            used_n = state.block_used
        else:
            used_n = [state.block_used[0]] + [
                state.block_used[l] | act_new[l] | act_prev[l] for l in range(1, self.n_layers)
            ]

        if learn:
            W_bu_n, M_bu_n, W_td_n, M_td_n, used_n = self._apply_plasticity(
                dna=dna,
                h_td_src=h_prev,
                h_bu_src=h_new,
                err_pred=err_pred,
                x_pred=x_pred,
                layer_res=layer_res,
                src_rms=src_rms,
                W_bu=W_bu_n,
                M_bu=M_bu_n,
                W_td=W_td_n,
                M_td=M_td_n,
                block_active_td=act_prev,
                block_active_bu=act_new,
                block_used=used_n,
                mode=mode,
                delta_lr=delta_lr,
            )

        x_hat_new = self._project_topdown(h_new, W_td_n)

        # Pure internal cortical summaries for G_omega (ZERO external mode or schedule input!)
        x0h_rms = torch.sqrt((x_hat_new[0] * x_hat_new[0]).mean(dim=-1) + 1e-8)
        x0h_rel = x0h_rms / (x0_rms_ema + 1e-4)
        top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + 1e-8)
        top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 0.04) + 1e-6)
        g_out = dna.eval_gate(last_r0, x0h_rel, top_rms, top_rdelt, u1_delta_rel)

        x0_out = g_out.unsqueeze(-1) * x_hat_new[0]

        if track_stats:
            act_cnt = sum(int(act_new[l].sum().item()) for l in range(1, self.n_layers))
            tot_cnt = sum(B_sz * self.n_blocks[l] for l in range(1, self.n_layers))
        else:
            act_cnt = 0
            tot_cnt = 0

        new_state = BrainStateV5(
            u=u_new,
            h=h_new,
            h_prev=h_prev,
            rate=rate_new,
            x_hat=x_hat_new,
            x_pred=x_pred,
            W_bu=W_bu_n,
            M_bu=M_bu_n,
            W_td=W_td_n,
            M_td=M_td_n,
            block_active=act_new,
            block_active_prev=act_prev,
            block_used=used_n,
            last_r_layer=[t for t in layer_res],
            g_out=g_out,
            last_r0=last_r0,
            x0_rms_ema=x0_rms_ema,
            ticks=state.ticks + 1,
            active_blocks_sum=state.active_blocks_sum + act_cnt,
            total_blocks_sum=state.total_blocks_sum + tot_cnt,
        )
        return new_state, x0_out, x_hat_new[0], g_out, soft_act_frac

    def think_and_emit(
        self,
        dna: DigitalDNAv5,
        state: BrainStateV5,
        max_ticks: int = 12,
        emit_th: float = 0.15,
        disable_td: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor], BrainStateV5]:
        """
        Pure Self-Timed Autonomous Settling: simply runs the EXACT SAME `step()` under sensory silence
        (`x0_ext = 0, ext_mask = 0`, ZERO mode switches, ZERO external K/sigma_k!) until `G_omega` opens.
        """
        B_sz, D0 = state.x_hat[0].shape
        zero_x0 = torch.zeros(B_sz, D0, dtype=torch.float32, device=self.device)
        zero_mask = torch.zeros(B_sz, D0, dtype=torch.float32, device=self.device)

        cur = state.clone()
        g0 = cur.g_out
        hat0 = cur.x_hat[0]
        out0 = g0.unsqueeze(-1) * hat0

        g_trace: List[torch.Tensor] = [g0]
        hat_trace: List[torch.Tensor] = [hat0]

        emitted = g0 > emit_th
        emit_ticks = torch.where(
            emitted,
            torch.ones(B_sz, dtype=torch.float32, device=self.device),
            torch.full((B_sz,), float(max_ticks), dtype=torch.float32, device=self.device),
        )
        emitted_out = out0.clone()
        emitted_hat = hat0.clone()

        for tick in range(2, max_ticks + 1):
            cur, x_out_t, x_hat_t, g_t, _ = self.step(
                dna=dna,
                state=cur,
                x0_ext=zero_x0,
                ext_mask=zero_mask,
                learn=False,
                disable_td=disable_td,
                track_stats=False,
                rng=rng,
            )
            g_trace.append(g_t)
            hat_trace.append(x_hat_t)

            newly_emitted = (~emitted) & (g_t > emit_th)
            emitted_out = torch.where(newly_emitted.unsqueeze(-1), x_out_t, emitted_out)
            emitted_hat = torch.where(newly_emitted.unsqueeze(-1), x_hat_t, emitted_hat)
            emit_ticks = torch.where(newly_emitted, torch.full_like(emit_ticks, float(tick)), emit_ticks)
            emitted = emitted | newly_emitted

        emitted_out = torch.where(emitted.unsqueeze(-1), emitted_out, cur.x_hat[0])
        emitted_hat = torch.where(emitted.unsqueeze(-1), emitted_hat, cur.x_hat[0])

        return emitted_out, emitted_hat, emit_ticks, g_trace, hat_trace, cur
