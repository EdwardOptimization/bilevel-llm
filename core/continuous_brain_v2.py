"""
Iteration 2 (v2) — First-Principles Zero-Softmax Pure Continuous Bilevel Language Brain.

Upgrades over Iteration 1 (strictly preserving 100% Bitter-Lesson compliance & ZERO Softmax):
  1. ZERO external NLMS denominator (`0.50 / (1 + ||h||^2)` REMOVED!):
     - Layer-plus-block smooth divisive normalization bounds ||h||_2 in (0, 1) across
       arbitrary widths D = 64..1024 while keeping losing blocks EXACT ZERO (Hardware Block-Zero Skip).
     - L_phi (8 -> 16 -> 3) receives purely dimensionless local signals
       [x_pre, err_local, y_pred, w, m, r_layer, pre_energy, 1.0] and outputs raw (dw, dm)
       directly (`W <- clamp(W + dw, -3.5, 3.5)`), learning both high-entropy prose damping
       and high-load continual consolidation natively!
  2. Active Hierarchical Top-Down Feedback (L = 2 -> 3 -> 4 -> 6):
     - Top-down predictions `td = x_pred[l]` are smoothly RMS-normalized to O(1) scale
       when non-zero so deeper slow layers (c_depth -> 1.0) genuinely modulate Layer 1
       across non-Markov distractors and multi-sentence paragraphs.
  3. True Persistent-State Bidirectional Predictive Diffusion (`K = 1 -> 2 -> 4 -> 8 -> 16`):
     - `settle_and_emit` evolves `cur` persistently across all K silent settling ticks
       (no per-tick `state.clone()` reset!) using the EXACT SAME bidirectional layers
       (C_theta + W_bu + W_td).
     - Smooth branchless `sigma_gate = tanh(20 * sigma)` feeds G_omega so exact 0.0000
       silent gating extrapolates cleanly to unseen K = 8 and K = 16!
  4. Immutable Digital DNA = 423 float32 = 1,692 bytes (1.65 KB):
     - C_theta (8 -> 14 -> 5): 187 floats (748 B)
     - L_phi   (8 -> 16 -> 3): 179 floats (716 B)
     - G_omega (6 ->  8 -> 1):  57 floats (228 B)
  5. STRICTLY ZERO Softmax, ZERO token IDs, ZERO embeddings, STRICTLY torch.no_grad() at deployment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def relu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1) activation that is EXACTLY 0.0 for x <= 0."""
    return torch.tanh(F.relu(x))


def safe_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x.clamp(-16.0, 16.0))


def safe_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.clamp(-16.0, 16.0))


# ============================================================================
# 1. Immutable Digital DNA v2 (423 float32 = 1,692 bytes = 1.65 KB)
# ============================================================================
class DigitalDNAv2(nn.Module):
    """
    Universal Immutable Digital DNA v2:
      - C_theta (8 -> 14 -> 5): 8*14 + 14*5 + 5 = 187 floats (748 B)
      - L_phi   (8 -> 16 -> 3): 8*16 + 16*3 + 3 = 179 floats (716 B)
      - G_omega (6 ->  8 -> 1): 6*8  +  8*1 + 1 =  57 floats (228 B)
    Total = 423 float32 = 1,692 bytes (1.65 KB).

    NO hand-tuned biological scalar tables, NO NLMS denominators,
    NO layer/token special cases, NO hand-written EWC/myelin formulas, ZERO Softmax.
    """

    C_IN, C_HID, C_OUT = 8, 14, 5
    L_IN, L_HID, L_OUT = 8, 16, 3
    G_IN, G_HID, G_OUT = 6, 8, 1

    def __init__(self, seed: int = 101):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)

        # C_theta: [u, bu, td, rate, sigma, c_depth, c_time, 1] -> (leak, drive_res, rel_th, flr_th, noise)
        self.c_w1 = nn.Parameter(torch.randn(self.C_HID, self.C_IN, generator=gen) * 0.25)
        self.c_w2 = nn.Parameter(torch.randn(self.C_OUT, self.C_HID, generator=gen) * 0.15)
        # Mild initial rel_th (~0.55) so cortical columns start reasonably sparse & responsive
        self.c_b2 = nn.Parameter(torch.tensor([0.0, 0.0, 0.2, -0.5, -0.5], dtype=torch.float32))

        # L_phi: [x_pre, err_local, y_pred, w, m, r_layer, pre_energy, 1] -> (hebb_gain, decay_logit, dm_logit)
        self.l_w1 = nn.Parameter(torch.randn(self.L_HID, self.L_IN, generator=gen) * 0.25)
        self.l_w2 = nn.Parameter(torch.randn(self.L_OUT, self.L_HID, generator=gen) * 0.15)
        # Positive initial Hebbian gain, zero forced decay, positive initial maturity growth (no dead m=0 clamp)
        self.l_b2 = nn.Parameter(torch.tensor([0.5, -1.0, 0.4], dtype=torch.float32))

        # G_omega: [r_0, x0h_rms, top_rms, top_rdelt, sigma_gate, 1] -> g_out in [0, 1]
        self.g_w1 = nn.Parameter(torch.randn(self.G_HID, self.G_IN, generator=gen) * 0.25)
        self.g_w2 = nn.Parameter(torch.randn(self.G_OUT, self.G_HID, generator=gen) * 0.15)
        self.g_b2 = nn.Parameter(torch.tensor([0.8], dtype=torch.float32))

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
            raise ValueError(f"Expected {self.num_floats()} floats, got {arr.size}")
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
        sigma: torch.Tensor,
        c_depth: torch.Tensor,
        c_time: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ones = torch.ones_like(u)
        x = torch.stack([u, bu, td, rate, sigma, c_depth, c_time, ones], dim=-1)  # [B, D, 8]
        h = F.silu(F.linear(x, self.c_w1))
        o = F.linear(h, self.c_w2, self.c_b2)
        leak = safe_sigmoid(o[..., 0])
        # Excitatory residual on bu prevents inverted-sign saddle while letting C_theta freely
        # integrate top-down `td`, recurrent `u`, homeostasis, and sigma!
        drive = bu + o[..., 1]
        rel_th = safe_sigmoid(o[..., 2])
        floor_th = relu_tanh(o[..., 3])
        noise_amp = relu_tanh(o[..., 4])
        return leak, drive, rel_th, floor_th, noise_amp

    def eval_synapse(
        self,
        x_pre: torch.Tensor,
        err_local: torch.Tensor,
        y_pred: torch.Tensor,
        w: torch.Tensor,
        m: torch.Tensor,
        r_layer: torch.Tensor,
        pre_energy: torch.Tensor,
        ablate_m: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Universal Local 3-Factor Synaptic Cell L_phi (ZERO external NLMS crutch!).
        Enforces ONLY physical conservation laws:
          1. Exact locality:    x_pre == 0 => dw == 0, dm == 0
          2. Exact equilibrium: err_local == 0 => Hebbian term == 0
          3. Zero forced leak:  decay = relu_tanh(o1) >= 0 (exact 0 when o1 <= 0)
        """
        m_in = torch.zeros_like(m) if ablate_m else m
        ones = torch.ones_like(w)
        x = torch.stack([x_pre, err_local, y_pred, w, m_in, r_layer, pre_energy, ones], dim=-1)
        h = F.silu(F.linear(x, self.l_w1))
        o = F.linear(h, self.l_w2, self.l_b2)

        pre_g = safe_tanh(x_pre.abs())
        # Smooth bounded step range [-2, +2]; L_phi itself learns damping for noisy prose & mature memories!
        hebb = safe_tanh(err_local) * (2.0 * safe_tanh(o[..., 0]))
        decay = relu_tanh(o[..., 1])
        dw = pre_g * (hebb - decay * w)
        if ablate_m:
            dm = torch.zeros_like(m)
        else:
            dm = pre_g * safe_tanh(o[..., 2])
        return dw, dm

    def eval_gate(
        self,
        r_0: torch.Tensor,
        x0h_rms: torch.Tensor,
        top_rms: torch.Tensor,
        top_rdelt: torch.Tensor,
        sigma_gate: torch.Tensor,
    ) -> torch.Tensor:
        ones = torch.ones_like(r_0)
        x = torch.stack([r_0, x0h_rms, top_rms, top_rdelt, sigma_gate, ones], dim=-1)
        h = F.silu(F.linear(x, self.g_w1))
        o = F.linear(h, self.g_w2, self.g_b2).squeeze(-1)
        return relu_tanh(o)


# ============================================================================
# 2. Persistent Continuous Brain State v2
# ============================================================================
@dataclass
class BrainStateV2:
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
    g_out: torch.Tensor
    last_r0: torch.Tensor
    ticks: int = 0
    active_blocks_sum: int = 0
    total_blocks_sum: int = 0

    def detach(self) -> "BrainStateV2":
        return BrainStateV2(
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
            g_out=self.g_out.detach(),
            last_r0=self.last_r0.detach(),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def clone(self) -> "BrainStateV2":
        return BrainStateV2(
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
            g_out=self.g_out.clone(),
            last_r0=self.last_r0.clone(),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def wipe_activations(self) -> "BrainStateV2":
        """Wipe ALL dynamic activations (u, h, h_prev, rate, x_hat, x_pred) = 0; keep ONLY plastic (W, M)!"""
        return BrainStateV2(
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
            g_out=torch.zeros_like(self.g_out),
            last_r0=torch.ones_like(self.last_r0),
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )


# ============================================================================
# 3. ContinuousBrainV2: Zero-Softmax, Zero-NLMS, Hierarchical Predictive-Diffusion Stack
# ============================================================================
class ContinuousBrainV2:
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
            cd = ((l - 1) / (self.n_layers - 2)) if (self.n_layers > 2 and l >= 1) else 0.0
            self._c_depth.append(torch.full((1, D), cd, dtype=torch.float32, device=self.device))
            if D > 1:
                ct = torch.linspace(0.0, 1.0, D, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                ct = torch.full((1, 1), 0.5, dtype=torch.float32, device=self.device)
            self._c_time.append(ct)

    def init_state(self, batch_size: int, seed: int = 0) -> BrainStateV2:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 82001)

        u, h, h_prev, rate, x_hat, x_pred = [], [], [], [], [], []
        block_active, block_active_prev, block_used = [], [], []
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

        W_bu, M_bu, W_td, M_td = [], [], [], []
        for l in range(self.n_layers - 1):
            D_lo, D_hi = self.dims[l], self.dims[l + 1]
            raw = torch.randn(batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
            raw = raw / torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + 1e-8)
            W_bu.append(raw.to(self.device))
            M_bu.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            if l == 0:
                # Sensory boundary readout W_td[0] strictly starts at 0.0 (honest Static = 0.0!)
                W_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            else:
                # Internal cortical feedback pathways W_td[l >= 1] start with isotropic random
                # feedback-alignment projections (mirror of W_bu) so top-down `td` flows from tick 1!
                raw_td = torch.randn(batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
                raw_td = raw_td / torch.sqrt((raw_td * raw_td).sum(dim=-1, keepdim=True) + 1e-8)
                W_td.append(raw_td.to(self.device))
            M_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))

        return BrainStateV2(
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
            g_out=torch.zeros(batch_size, dtype=torch.float32, device=self.device),
            last_r0=torch.ones(batch_size, dtype=torch.float32, device=self.device),
            ticks=0,
            active_blocks_sum=0,
            total_blocks_sum=0,
        )

    def _project_topdown(self, h_src: List[torch.Tensor], W_td: List[torch.Tensor]) -> List[torch.Tensor]:
        out_hat: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            xh = torch.einsum("bk,bki->bi", h_src[l + 1], W_td[l])
            out_hat.append(xh)
        out_hat.append(torch.zeros_like(h_src[-1]))
        return out_hat

    def _compute_residuals(
        self,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor],
        h_curr: List[torch.Tensor],
        x_pred: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        err_pred: List[torch.Tensor] = []
        layer_res: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            src = x0_ext if l == 0 else h_curr[l]
            if l == 0 and ext_mask is not None:
                di = ext_mask * (src - x_pred[l])
                den2 = (ext_mask * src * src).sum(dim=-1)
            else:
                di = src - x_pred[l]
                den2 = (src * src).sum(dim=-1)
            num2 = (di * di).sum(dim=-1)
            rl = torch.sqrt(num2 + 1e-8) / (torch.sqrt(den2 + 1e-8) + 0.15)
            err_pred.append(di)
            layer_res.append(rl)
        err_pred.append(torch.zeros_like(h_curr[-1]))
        layer_res.append(layer_res[-1])
        return err_pred, layer_res

    def _forward_layers(
        self,
        dna: DigitalDNAv2,
        x0_bu: torch.Tensor,
        u_in: List[torch.Tensor],
        h_in: List[torch.Tensor],
        rate_in: List[torch.Tensor],
        x_pred: List[torch.Tensor],
        W_bu: List[torch.Tensor],
        block_used: List[torch.Tensor],
        g_out_prev: torch.Tensor,
        sigma_vec: torch.Tensor,
        learn: bool,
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
    ]:
        """
        Same-tick bottom-up propagation + active O(1)-normalized top-down `td` +
        C_theta integration + block-local competition + smooth layer-bounded divisive
        normalization (||h||_2 in (0, 1) across ALL widths D = 64..1024, ZERO Softmax!).
        Also returns soft differentiable active block fraction for outer metabolic regularization.
        """
        B_sz = x0_bu.shape[0]
        free_factor = (1.0 - g_out_prev).unsqueeze(-1)

        u_new: List[torch.Tensor] = [u_in[0]]
        h_new: List[torch.Tensor] = [h_in[0]]
        rate_new: List[torch.Tensor] = [rate_in[0]]
        act_new: List[torch.Tensor] = [torch.zeros(B_sz, self.n_blocks[0], dtype=torch.bool, device=self.device)]

        top_delta2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        top_norm2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        soft_act_sum = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        for l in range(1, self.n_layers):
            D = self.dims[l]
            NB = self.n_blocks[l]
            BS = self.block_size
            src_lo = x0_bu if l == 1 else h_new[l - 1]

            # Active top-down feedback from layer l+1, smoothly scaled to O(1) when non-zero!
            if (l + 1 < self.n_layers) and (not disable_td):
                td_raw = x_pred[l]
                td_rms = torch.sqrt((td_raw * td_raw).mean(dim=-1, keepdim=True) + 1e-2)
                td = td_raw / td_rms
            else:
                td = torch.zeros(B_sz, D, dtype=torch.float32, device=self.device)

            if not learn:
                used_mask_unit = block_used[l].repeat_interleave(BS, dim=-1)[:, :D].float()
            else:
                used_mask_unit = None

            # Pure branchless GEMM + RMSNorm (ZERO Attention Softmax!)
            bu_raw = torch.einsum("bki,bi->bk", W_bu[l - 1], src_lo)
            if used_mask_unit is not None:
                bu_raw = bu_raw * used_mask_unit
            bu_rms = torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 1e-4)
            bu = bu_raw / bu_rms

            c_depth = self._c_depth[l].expand(B_sz, D)
            c_time = self._c_time[l].expand(B_sz, D)
            sigma_exp = sigma_vec.unsqueeze(-1).expand(B_sz, D)

            leak, drv, rel_th, flr_th, namp = dna.eval_neuron(
                u_in[l], bu, td, rate_in[l], sigma_exp, c_depth, c_time
            )

            if (sigma_vec > 0.0).any():
                if rng is not None:
                    eps = torch.randn((B_sz, D), generator=rng, dtype=torch.float32, device="cpu").to(self.device)
                else:
                    eps = torch.randn((B_sz, D), dtype=torch.float32, device=self.device)
                eps_n = free_factor * sigma_exp * namp * eps
            else:
                eps_n = 0.0

            un = ((1.0 - leak) * u_in[l] + drv + eps_n).clamp(-5.0, 5.0)
            if used_mask_unit is not None:
                un = un * used_mask_unit

            # Block-local competition (exact zero losing blocks -> Hardware Block-Zero Skip!)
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
            S_b = torch.sqrt((pos_blk * pos_blk).sum(dim=-1) / cnt + 1e-6)  # [B, NB]
            if not learn:
                S_b = S_b * block_used[l].float()
            S_max = S_b.max(dim=-1, keepdim=True).values

            rth_mean = rth_blk.sum(dim=-1) / cnt
            fth_mean = fth_blk.sum(dim=-1) / cnt
            g_b = F.relu(S_b - (rth_mean * S_max + fth_mean))  # [B, NB]
            if not learn:
                g_b = g_b * block_used[l].float()

            # Soft active block fraction (differentiable telemetry for outer metabolic loss ONLY!)
            soft_act_sum = soft_act_sum + torch.tanh(8.0 * g_b).mean()

            h_raw_blk = g_b.unsqueeze(-1) * pos_blk  # [B, NB, BS]
            blk_h2 = (h_raw_blk * h_raw_blk).sum(dim=-1, keepdim=True)  # [B, NB, 1]
            inv_blk = torch.where(
                blk_h2 > 0.0,
                1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8)),
                torch.zeros_like(blk_h2),
            )
            hn_blk = h_raw_blk * inv_blk
            hn_flat = hn_blk.view(B_sz, NB * BS)[:, :D]

            # Smooth layer-bounded divisive normalization: bounds ||h||_2 in (0, 1) across ALL widths D = 64..1024
            # -> eliminates ANY need for external NLMS step-size denominators in plasticity!
            lay_h2 = (hn_flat * hn_flat).sum(dim=-1, keepdim=True)
            hn = torch.where(
                lay_h2 > 0.0,
                hn_flat / torch.sqrt(lay_h2 + 0.25),
                torch.zeros_like(hn_flat),
            )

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
        return u_new, h_new, rate_new, act_new, top_delta2, top_norm2, soft_act_frac

    def _apply_plasticity(
        self,
        dna: DigitalDNAv2,
        h_td_src: List[torch.Tensor],
        h_bu_src: List[torch.Tensor],
        err_pred: List[torch.Tensor],
        x_pred: List[torch.Tensor],
        layer_res: List[torch.Tensor],
        W_bu: List[torch.Tensor],
        M_bu: List[torch.Tensor],
        W_td: List[torch.Tensor],
        M_td: List[torch.Tensor],
        block_active_td: List[torch.Tensor],
        block_active_bu: List[torch.Tensor],
        block_used: List[torch.Tensor],
        mode: str = "full",
        delta_lr: float = 0.35,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        100% Bitter-Lesson Local Plasticity via ONE L_phi (ZERO external NLMS denominator!):
          - 'static': dw = dm = 0
          - 'delta' : hand-coded online Delta baseline (`dw = lr * x_pre * err`)
          - 'no_m'  : Bilevel DNA v2 with maturity m clamped to 0
          - 'full'  : Full Bilevel DNA v2 (L_phi with maturity m)
        """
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
            ep_lo = err_pred[l]  # [B, D_lo]
            xp_lo = x_pred[l]    # [B, D_lo]
            rl = layer_res[l]    # [B]

            hp = h_td_src[l + 1]  # [B, D_hi], ||hp||_2 in [0, 1)
            hc = h_bu_src[l + 1]  # [B, D_hi], ||hc||_2 in [0, 1)

            # Dimensionless local presynaptic energy in [0, 1) passed into L_phi (NO external denominator!)
            hp_en = (hp * hp).sum(dim=-1)  # [B]
            hc_en = (hc * hc).sum(dim=-1)  # [B]

            # Unit-scaled residual for modality/dimension-balanced W_bu encoder
            ep_n2 = (ep_lo * ep_lo).sum(dim=-1, keepdim=True)
            inv_ep = 1.0 / torch.sqrt(ep_n2 + 1e-2)

            hp_exp = hp.unsqueeze(-1).expand(-1, D_hi, D_lo)
            hc_exp = hc.unsqueeze(-1).expand(-1, D_hi, D_lo)
            ep_exp = ep_lo.unsqueeze(1).expand(-1, D_hi, D_lo)
            xp_exp = xp_lo.unsqueeze(1).expand(-1, D_hi, D_lo)
            ep_u_exp = (ep_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)
            xp_u_exp = (xp_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)
            rl_exp = rl.view(-1, 1, 1).expand(-1, D_hi, D_lo)
            hp_en_exp = hp_en.view(-1, 1, 1).expand(-1, D_hi, D_lo)
            hc_en_exp = hc_en.view(-1, 1, 1).expand(-1, D_hi, D_lo)

            if mode == "delta":
                # Pure hand-coded online Delta rule (no maturity, no learned meta-plasticity)
                dw_td = delta_lr * hp_exp * ep_exp
                dw_bu = delta_lr * hc_exp * ep_u_exp
                w_td_n = (W_td[l] + dw_td).clamp(-3.5, 3.5)
                m_td_n = M_td[l]
                w_bu_n = (W_bu[l] + dw_bu).clamp(-3.5, 3.5)
                m_bu_n = M_bu[l]
            else:
                dw_td, dm_td = dna.eval_synapse(
                    hp_exp, ep_exp, xp_exp, W_td[l], M_td[l], rl_exp, hp_en_exp, ablate_m=ablate_m
                )
                dw_bu, dm_bu = dna.eval_synapse(
                    hc_exp, ep_u_exp, xp_u_exp, W_bu[l], M_bu[l], rl_exp, hc_en_exp, ablate_m=ablate_m
                )
                # Pure direct update — ZERO external NLMS denominator!
                w_td_n = (W_td[l] + dw_td).clamp(-3.5, 3.5)
                m_td_n = (M_td[l] + 0.25 * dm_td).clamp(0.0, 1.0)
                w_bu_n = (W_bu[l] + dw_bu).clamp(-3.5, 3.5)
                m_bu_n = (M_bu[l] + 0.25 * dm_bu).clamp(0.0, 1.0)

            W_td_new.append(w_td_n)
            M_td_new.append(m_td_n)
            W_bu_new.append(w_bu_n)
            M_bu_new.append(m_bu_n)
            used_out.append(block_used[l + 1] | block_active_td[l + 1] | block_active_bu[l + 1])

        return W_bu_new, M_bu_new, W_td_new, M_td_new, used_out

    def step(
        self,
        dna: DigitalDNAv2,
        state: BrainStateV2,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor] = None,
        sigma: float = 0.0,
        learn: bool = True,
        denoise_learn: bool = False,
        mode: str = "full",
        delta_lr: float = 0.35,
        disable_td: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[BrainStateV2, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ONE synchronized continuous-time tick (ZERO Softmax, ZERO NLMS crutch).
        Returns: (new_state, x0_out, x0_hat, g_out, soft_act_frac)
        """
        B_sz, D0 = x0_ext.shape
        sigma_vec = torch.full((B_sz,), float(sigma), dtype=torch.float32, device=self.device)

        h_prev = [t for t in state.h]
        act_prev = [t for t in state.block_active]

        if ext_mask is not None:
            xo = ext_mask * x0_ext
            xi = (1.0 - ext_mask) * state.x_hat[0]
            obs_n2 = (xo * xo).sum(dim=-1, keepdim=True)
            img_n2 = (xi * xi).sum(dim=-1, keepdim=True)
            x0_bu = xo / torch.sqrt(obs_n2 + 1e-2) + 0.5 * xi / torch.sqrt(img_n2 + 1e-2)
        else:
            obs_n2 = (x0_ext * x0_ext).sum(dim=-1, keepdim=True)
            x0_bu = x0_ext / torch.sqrt(obs_n2 + 1e-2)

        x_pred = self._project_topdown(h_prev, state.W_td)

        u_new, h_new, rate_new, act_new, top_delta2, top_norm2, soft_act_frac = self._forward_layers(
            dna=dna,
            x0_bu=x0_bu,
            u_in=state.u,
            h_in=state.h,
            rate_in=state.rate,
            x_pred=x_pred,
            W_bu=state.W_bu,
            block_used=state.block_used,
            g_out_prev=state.g_out,
            sigma_vec=sigma_vec,
            learn=learn,
            disable_td=disable_td,
            rng=rng,
        )

        err_pred, layer_res = self._compute_residuals(x0_ext, ext_mask, h_new, x_pred)
        last_r0 = layer_res[0]

        W_bu_n, M_bu_n, W_td_n, M_td_n, used_n = (
            state.W_bu,
            state.M_bu,
            state.W_td,
            state.M_td,
            state.block_used,
        )
        if learn:
            W_bu_n, M_bu_n, W_td_n, M_td_n, used_n = self._apply_plasticity(
                dna=dna,
                h_td_src=h_prev,
                h_bu_src=h_new,
                err_pred=err_pred,
                x_pred=x_pred,
                layer_res=layer_res,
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

            # Strictly local self-supervised denoising micro-tick on ALREADY-OBSERVED x0_ext
            if denoise_learn and mode != "static":
                if rng is not None:
                    sig_d = (0.28 * torch.rand((B_sz,), generator=rng, dtype=torch.float32)).to(self.device)
                    eps_d = torch.randn((B_sz, D0), generator=rng, dtype=torch.float32).to(self.device)
                else:
                    sig_d = 0.28 * torch.rand((B_sz,), dtype=torch.float32, device=self.device)
                    eps_d = torch.randn((B_sz, D0), dtype=torch.float32, device=self.device)
                x_rms = torch.sqrt((x0_ext * x0_ext).mean(dim=-1, keepdim=True) + 1e-8)
                sd_col = sig_d.unsqueeze(-1)
                x_noisy = (1.0 - sd_col) * x0_ext + sd_col * (eps_d * x_rms)
                xn_n2 = (x_noisy * x_noisy).sum(dim=-1, keepdim=True)
                x0_bu_d = x_noisy / torch.sqrt(xn_n2 + 1e-2)

                _, h_d, _, act_d, _, _, _ = self._forward_layers(
                    dna=dna,
                    x0_bu=x0_bu_d,
                    u_in=state.u,
                    h_in=state.h,
                    rate_in=state.rate,
                    x_pred=x_pred,
                    W_bu=W_bu_n,
                    block_used=used_n,
                    g_out_prev=state.g_out,
                    sigma_vec=sig_d,
                    learn=True,
                    disable_td=disable_td,
                    rng=rng,
                )
                x_pred_d = self._project_topdown(h_d, W_td_n)
                err_d, res_d = self._compute_residuals(x0_ext, ext_mask, h_d, x_pred_d)
                W_bu_n, M_bu_n, W_td_n, M_td_n, used_n = self._apply_plasticity(
                    dna=dna,
                    h_td_src=h_d,
                    h_bu_src=h_d,
                    err_pred=err_d,
                    x_pred=x_pred_d,
                    layer_res=res_d,
                    W_bu=W_bu_n,
                    M_bu=M_bu_n,
                    W_td=W_td_n,
                    M_td=M_td_n,
                    block_active_td=act_d,
                    block_active_bu=act_d,
                    block_used=used_n,
                    mode=mode,
                    delta_lr=delta_lr,
                )

        x_hat_new = self._project_topdown(h_new, W_td_n)

        # Smooth branchless dimensionless gate summaries for G_omega!
        # `tanh(20 * sigma)` is exact 0.0 when sigma == 0 and >= 0.41 even at tick 15 of K=16!
        x0h_rms = torch.sqrt((x_hat_new[0] * x_hat_new[0]).mean(dim=-1) + 1e-8)
        top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + 1e-8)
        top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 1e-6) + 1e-8)
        sigma_gate = torch.tanh(sigma_vec * 20.0)
        g_out = dna.eval_gate(last_r0, x0h_rms, top_rms, top_rdelt, sigma_gate)

        x0_out = g_out.unsqueeze(-1) * x_hat_new[0]

        act_cnt = sum(int(act_new[l].sum().item()) for l in range(1, self.n_layers))
        tot_cnt = sum(B_sz * self.n_blocks[l] for l in range(1, self.n_layers))

        new_state = BrainStateV2(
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
            g_out=g_out,
            last_r0=last_r0,
            ticks=state.ticks + 1,
            active_blocks_sum=state.active_blocks_sum + act_cnt,
            total_blocks_sum=state.total_blocks_sum + tot_cnt,
        )
        return new_state, x0_out, x_hat_new[0], g_out, soft_act_frac

    def settle_and_emit(
        self,
        dna: DigitalDNAv2,
        state: BrainStateV2,
        K_denoise: int = 1,
        sigma_max: float = 0.35,
        sensory_rms: Optional[float] = None,
        persistent_settle: bool = True,
        disable_td: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], BrainStateV2]:
        """
        True Persistent-State Zero-Softmax Iterative Predictive Diffusion (K = 1..16).

        When persistent_settle=True (default in v2!):
          `cur` branches ONCE from `state` and evolves CONTINUOUSLY across all k = 1..K
          silent bidirectional settling ticks (NO per-tick `state.clone()` reset!).
        When persistent_settle=False:
          diagnostic ablation comparing against Iteration 1's per-tick context-anchored settling.
        """
        B_sz, D0 = state.x_hat[0].shape
        if sensory_rms is None:
            sensory_rms = 1.0 / math.sqrt(float(D0))
        if K_denoise <= 1:
            x0_hat = state.x_hat[0]
            x0_out = state.g_out.unsqueeze(-1) * x0_hat
            return x0_out, x0_hat, [state.g_out], state

        prior = state.x_hat[0]
        prior_rms = torch.sqrt((prior * prior).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)

        if rng is not None:
            eps0 = torch.randn((B_sz, D0), generator=rng, dtype=torch.float32).to(self.device)
        else:
            eps0 = torch.randn((B_sz, D0), dtype=torch.float32, device=self.device)
        draft = (1.0 - sigma_max) * prior + sigma_max * (eps0 * prior_rms)

        g_trace: List[torch.Tensor] = []
        x0_out = torch.zeros_like(prior)
        x0_hat = prior
        cur = state.clone()

        for k in range(1, K_denoise + 1):
            if k < K_denoise:
                sig_k = sigma_max * (1.0 - float(k - 1) / float(K_denoise))
            else:
                sig_k = 0.0

            st_in = cur if persistent_settle else state.clone()
            cur, x0_out, x0_hat, g_k, _ = self.step(
                dna=dna,
                state=st_in,
                x0_ext=draft,
                ext_mask=None,
                sigma=sig_k,
                learn=False,
                denoise_learn=False,
                disable_td=disable_td,
                rng=rng,
            )
            g_trace.append(g_k)

            if k < K_denoise:
                step_alpha = 1.0 / float(K_denoise - k + 1)
                sig_next = 0.6 * sigma_max * (1.0 - float(k) / float(K_denoise))
                if rng is not None:
                    eps_k = torch.randn((B_sz, D0), generator=rng, dtype=torch.float32).to(self.device)
                else:
                    eps_k = torch.randn((B_sz, D0), dtype=torch.float32, device=self.device)
                h_rms = torch.sqrt((x0_hat * x0_hat).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=sensory_rms * 0.5)
                draft = (1.0 - step_alpha) * draft + step_alpha * x0_hat + sig_next * (eps_k * h_rms)

        return x0_out, x0_hat, g_trace, cur
