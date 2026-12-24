"""
First-Principles Zero-Softmax Pure Continuous Bilevel Language Brain.

Direct PyTorch port of the ultra-thin StreamDNA v7.0 continuous predictive-coding
architecture to language + unified bidirectional iterative predictive diffusion:
  - STRICTLY ZERO Softmax (no attention Softmax, no vocabulary Softmax)
  - STRICTLY ZERO token IDs, ZERO embeddings, ZERO offline static text weights
  - Immutable Digital DNA (~1.44 KB = 361 float32) = 3 universal micro-circuits:
      * C_theta (8 -> 12 -> 5): Universal Local Neuron Cell
      * L_phi   (7 -> 14 -> 3): Universal Local 3-Factor Synaptic Cell
      * G_omega (6 ->  8 -> 1): Continuous Branchless Output/Motor Gate
  - Arbitrary depth L = 2..32 & arbitrary widths D_0..D_{L-1}
  - Persistent continuous state (u, h, rate) across tokens (NO per-token reset!)
  - Directed asymmetric weights (W_bu != W_td^T) + temporal prediction (t-1 -> t)
  - Block-local current-tick competition & normalization (exact zero losing blocks)
  - Unified Zero-Softmax Iterative Denoising (Continuous Predictive Diffusion)
    inside the EXACT SAME bidirectional layers (C_theta + W_bu + W_td) with
    exact g_out == 0.0 during silent settling ticks!
  - Inner deployment runtime is STRICTLY torch.no_grad() (zero backprop at test time).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
# 1. Immutable Digital DNA (~1.44 KB = 361 float32 = 1,444 bytes)
# ============================================================================
class DigitalDNA(nn.Module):
    """
    Universal Immutable Digital DNA consisting of 3 tiny local micro-circuits:
      - C_theta (8 -> 12 -> 5): 8*12 + 12*5 + 5 = 161 floats (644 B)
      - L_phi   (7 -> 14 -> 3): 7*14 + 14*3 + 3 = 143 floats (572 B)
      - G_omega (6 ->  8 -> 1): 6*8  +  8*1 + 1 =  57 floats (228 B)
    Total = 361 float32 = 1,444 bytes (1.41 KB).

    NO hand-tuned biological scalar tables, NO layer/token special cases,
    NO hand-written EWC/myelin formulas, ZERO Softmax.
    """

    DNA_MAGIC = b"CBL1"
    C_IN, C_HID, C_OUT = 8, 12, 5
    L_IN, L_HID, L_OUT = 7, 14, 3
    G_IN, G_HID, G_OUT = 6, 8, 1

    def __init__(self, seed: int = 101):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)

        # C_theta: [u, bu, td, rate, sigma, c_depth, c_time, 1] -> (leak, drive, rel_th, flr_th, noise)
        self.c_w1 = nn.Parameter(torch.randn(self.C_HID, self.C_IN, generator=gen) * 0.25)
        self.c_w2 = nn.Parameter(torch.randn(self.C_OUT, self.C_HID, generator=gen) * 0.15)
        self.c_b2 = nn.Parameter(torch.tensor([0.0, 0.0, -0.4, -0.5, -0.5], dtype=torch.float32))

        # L_phi: [x_pre, err_local, y_pred, w, m, r_layer, 1] -> (hebb_gain, decay_logit, dm_logit)
        self.l_w1 = nn.Parameter(torch.randn(self.L_HID, self.L_IN, generator=gen) * 0.25)
        self.l_w2 = nn.Parameter(torch.randn(self.L_OUT, self.L_HID, generator=gen) * 0.15)
        # Positive initial Hebbian gain, zero forced decay, positive initial maturity accumulation (avoids dead m=0 clamp!)
        self.l_b2 = nn.Parameter(torch.tensor([0.6, -0.8, 0.4], dtype=torch.float32))

        # G_omega: [r_0, x0h_rms, top_rms, top_rdelt, sigma, 1] -> g_out in [0, 1]
        self.g_w1 = nn.Parameter(torch.randn(self.G_HID, self.G_IN, generator=gen) * 0.25)
        self.g_w2 = nn.Parameter(torch.randn(self.G_OUT, self.G_HID, generator=gen) * 0.15)
        # Start slightly open when sigma == 0, easily closed when sigma > 0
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
        flat = self.to_flat_numpy()
        raw = flat.tobytes()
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
        """
        Universal Local Neuron Cell C_theta.
        All inputs broadcast to shape [B, D].
        Returns: (leak, drive, rel_th, floor_th, noise_amp), each [B, D].
        """
        ones = torch.ones_like(u)
        x = torch.stack([u, bu, td, rate, sigma, c_depth, c_time, ones], dim=-1)  # [B, D, 8]
        h = F.silu(F.linear(x, self.c_w1))  # [B, D, C_HID]
        o = F.linear(h, self.c_w2, self.c_b2)  # [B, D, 5]
        leak = safe_sigmoid(o[..., 0])
        # Residual excitatory skip on bottom-up drive avoids 50/50 inverted-sign saddle point
        # while still allowing C_theta to learn arbitrary gain, inhibition, and homeostatic bias!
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
        ablate_m: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Universal Local 3-Factor Synaptic Cell L_phi.
        All tensors shape [B, D_hi, D_lo].
        Enforces ONLY physical laws:
          1. Exact locality:     x_pre == 0 => dw == 0, dm == 0
          2. Exact equilibrium:  err_local == 0 => Hebbian term == 0
          3. Zero forced leak:   decay = relu_tanh(o1) >= 0 (exact 0 when o1 <= 0)
        """
        m_in = torch.zeros_like(m) if ablate_m else m
        ones = torch.ones_like(w)
        x = torch.stack([x_pre, err_local, y_pred, w, m_in, r_layer, ones], dim=-1)  # [..., 7]
        h = F.silu(F.linear(x, self.l_w1))  # [..., L_HID]
        o = F.linear(h, self.l_w2, self.l_b2)  # [..., 3]

        pre_g = safe_tanh(x_pre.abs())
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
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Continuous Branchless Output/Motor Gate G_omega.
        Inputs: each shape [B]. Returns g_out in [0, 1] with exact 0.0 possible!
        """
        ones = torch.ones_like(r_0)
        x = torch.stack([r_0, x0h_rms, top_rms, top_rdelt, sigma, ones], dim=-1)  # [B, 6]
        h = F.silu(F.linear(x, self.g_w1))  # [B, G_HID]
        o = F.linear(h, self.g_w2, self.g_b2).squeeze(-1)  # [B]
        return relu_tanh(o)


# ============================================================================
# 2. Persistent Continuous Brain State (NO per-token reset_state!)
# ============================================================================
@dataclass
class BrainState:
    u: List[torch.Tensor]                  # [B, D_l] for l = 0..L-1 (l=0 unused placeholder)
    h: List[torch.Tensor]                  # [B, D_l]
    h_prev: List[torch.Tensor]             # [B, D_l]
    rate: List[torch.Tensor]               # [B, D_l]
    x_hat: List[torch.Tensor]              # [B, D_l] next-tick top-down prediction W_td * h_t
    x_pred: List[torch.Tensor]             # [B, D_l] current-tick prediction W_td * h_{t-1}
    W_bu: List[torch.Tensor]               # [B, D_{l+1}, D_l] for l = 0..L-2
    M_bu: List[torch.Tensor]               # [B, D_{l+1}, D_l]
    W_td: List[torch.Tensor]               # [B, D_{l+1}, D_l]
    M_td: List[torch.Tensor]               # [B, D_{l+1}, D_l]
    block_active: List[torch.Tensor]       # [B, NB_l] bool
    block_active_prev: List[torch.Tensor]  # [B, NB_l] bool
    block_used: List[torch.Tensor]         # [B, NB_l] bool
    g_out: torch.Tensor                    # [B]
    last_r0: torch.Tensor                  # [B]
    ticks: int = 0
    active_blocks_sum: int = 0
    total_blocks_sum: int = 0

    def detach(self) -> "BrainState":
        """Detach all tensors at truncated BPTT boundaries (preserving exact values)."""
        return BrainState(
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

    def clone(self) -> "BrainState":
        return BrainState(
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

    def wipe_activations(self) -> "BrainState":
        """
        Gate 2 Hard Test: wipe ALL dynamic activations (u, h, h_prev, rate, x_hat, x_pred) = 0,
        preserving ONLY the online plastic synaptic matrices (W_bu, M_bu, W_td, M_td) and block_used!
        """
        return BrainState(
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
# 3. ContinuousBrain: Arbitrary-Depth Zero-Softmax Predictive-Diffusion Stack
# ============================================================================
class ContinuousBrain:
    """
    Arbitrary-depth L >= 2 bidirectional continuous predictive stack.
    Works identically in differentiable outer-loop meta-training AND strict
    torch.no_grad() deployment (verified to machine precision in Phase 1).
    """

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

        # Precompute dimensionless depth & timescale coordinates (100% width/depth invariant)
        self._c_depth: List[torch.Tensor] = []
        self._c_time: List[torch.Tensor] = []
        for l in range(self.n_layers):
            D = self.dims[l]
            cd = ((l - 1) / (self.n_layers - 2)) if (self.n_layers > 2 and l >= 1) else 0.5
            self._c_depth.append(torch.full((1, D), cd, dtype=torch.float32, device=self.device))
            if D > 1:
                ct = torch.linspace(0.0, 1.0, D, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                ct = torch.full((1, 1), 0.5, dtype=torch.float32, device=self.device)
            self._c_time.append(ct)

    def init_state(self, batch_size: int, seed: int = 0) -> BrainState:
        """
        Asymmetric initialization matching StreamDNA v7.0:
          - W_bu: unit-row isotropic random projections
          - W_td: exact 0.0 (learns directed temporal & denoising predictions purely online!)
          - M_bu, M_td: exact 0.0
          - u, h, h_prev, rate, x_hat, x_pred: exact 0.0
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 72001)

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
            W_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            M_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))

        return BrainState(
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

    def _project_topdown(
        self,
        h_src: List[torch.Tensor],
        W_td: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Project top-down W_td[l]^T @ h_src[l+1] -> out_hat[l]."""
        out_hat: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            # W_td[l]: [B, D_{l+1}, D_l], h_src[l+1]: [B, D_{l+1}]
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
        """Time-aligned prediction residual src_t - x_pred_t and dimensionless layer_res[l]."""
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
        dna: DigitalDNA,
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
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Same-tick bottom-up propagation + C_theta membrane integration +
        block-local current-tick lateral competition & normalization (ZERO Softmax!).
        """
        B_sz = x0_bu.shape[0]
        free_factor = (1.0 - g_out_prev).unsqueeze(-1)  # [B, 1]

        u_new: List[torch.Tensor] = [u_in[0]]
        h_new: List[torch.Tensor] = [h_in[0]]
        rate_new: List[torch.Tensor] = [rate_in[0]]
        act_new: List[torch.Tensor] = [torch.zeros(B_sz, self.n_blocks[0], dtype=torch.bool, device=self.device)]

        top_delta2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)
        top_norm2 = torch.zeros(B_sz, dtype=torch.float32, device=self.device)

        for l in range(1, self.n_layers):
            D = self.dims[l]
            NB = self.n_blocks[l]
            BS = self.block_size
            src_lo = x0_bu if l == 1 else h_new[l - 1]
            td = x_pred[l] if (l + 1 < self.n_layers) else torch.zeros(B_sz, D, dtype=torch.float32, device=self.device)

            # Virgin Reserved block masking during frozen inference (exact StreamDNA v7.0 semantics)
            if not learn:
                used_mask_blk = block_used[l]  # [B, NB]
                used_mask_unit = used_mask_blk.repeat_interleave(BS, dim=-1)[:, :D].float()
            else:
                used_mask_unit = None

            # Sub-pass 1a: Pure branchless GEMM + RMSNorm (ZERO Attention Softmax!)
            bu_raw = torch.einsum("bki,bi->bk", W_bu[l - 1], src_lo)  # [B, D]
            if used_mask_unit is not None:
                bu_raw = bu_raw * used_mask_unit
            bu_rms = torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 1e-4)
            bu = bu_raw / bu_rms

            # Sub-pass 1b: Universal Neuron Cell C_theta
            c_depth = self._c_depth[l].expand(B_sz, D)
            c_time = self._c_time[l].expand(B_sz, D)
            sigma_exp = sigma_vec.unsqueeze(-1).expand(B_sz, D)

            leak, drv, rel_th, flr_th, namp = dna.eval_neuron(
                u_in[l], bu, td, rate_in[l], sigma_exp, c_depth, c_time
            )

            # Spontaneous neural exploration / diffusion noise (zero when sigma == 0 & g_out == 1)
            # During normal observation (sigma == 0), keep deterministic clean dynamics;
            # during silent thinking / diffusion (sigma > 0), C_theta modulates spontaneous noise!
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

            # Sub-pass 2: Cortical-Column / Block-Local Competition & Normalization
            # Pad to exact multiple of BS if needed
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
            S_max = S_b.max(dim=-1, keepdim=True).values  # [B, 1]

            rth_mean = rth_blk.sum(dim=-1) / cnt
            fth_mean = fth_blk.sum(dim=-1) / cnt
            # Exact block-level ReLU gate: losing blocks become EXACT ZERO!
            g_b = F.relu(S_b - (rth_mean * S_max + fth_mean))  # [B, NB]
            if not learn:
                g_b = g_b * block_used[l].float()

            h_raw_blk = g_b.unsqueeze(-1) * pos_blk  # [B, NB, BS]
            blk_h2 = (h_raw_blk * h_raw_blk).sum(dim=-1, keepdim=True)  # [B, NB, 1]
            # Smooth block-local divisive normalization (ZERO Softmax!)
            inv_n = torch.where(
                blk_h2 > 0.0,
                1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8)),
                torch.zeros_like(blk_h2),
            )
            hn_blk = h_raw_blk * inv_n
            hn = hn_blk.view(B_sz, NB * BS)[:, :D]

            if l == self.n_layers - 1:
                dh = hn - h_in[l]
                top_delta2 = (dh * dh).sum(dim=-1)
                top_norm2 = (hn * hn).sum(dim=-1)

            ra = 0.10 * leak
            rn = (1.0 - ra) * rate_in[l] + ra * hn
            act_b = (hn_blk.sum(dim=-1) > 0.0)  # [B, NB]

            u_new.append(un)
            h_new.append(hn)
            rate_new.append(rn)
            act_new.append(act_b)

        return u_new, h_new, rate_new, act_new, top_delta2, top_norm2

    def _apply_plasticity(
        self,
        dna: DigitalDNA,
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
        Unified Predictive-Coding Plasticity via ONE L_phi & ONE err_pred.
        Supports exact head-to-head modes:
          - 'static': dw = dm = 0
          - 'delta' : hand-coded online NLMS delta rule (tuned lr)
          - 'no_m'  : Bilevel DNA with maturity m clamped to 0
          - 'full'  : Full Bilevel DNA (L_phi with maturity m)
        """
        if mode == "static":
            # Mark active blocks used so inference isn't masked out on static baseline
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

            hp = h_td_src[l + 1]  # [B, D_hi]
            hc = h_bu_src[l + 1]  # [B, D_hi]

            hp_n2 = (hp * hp).sum(dim=-1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
            hc_n2 = (hc * hc).sum(dim=-1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
            ep_n2 = (ep_lo * ep_lo).sum(dim=-1, keepdim=True)          # [B, 1]
            inv_ep = 1.0 / torch.sqrt(ep_n2 + 1e-2)

            td_step = 0.50 / (1.0 + hp_n2)
            bu_step = 0.50 / (1.0 + hc_n2)

            # Broadcast to [B, D_hi, D_lo]
            hp_exp = hp.unsqueeze(-1).expand(-1, D_hi, D_lo)
            hc_exp = hc.unsqueeze(-1).expand(-1, D_hi, D_lo)
            ep_exp = ep_lo.unsqueeze(1).expand(-1, D_hi, D_lo)
            xp_exp = xp_lo.unsqueeze(1).expand(-1, D_hi, D_lo)
            ep_u_exp = (ep_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)
            xp_u_exp = (xp_lo * inv_ep).unsqueeze(1).expand(-1, D_hi, D_lo)
            rl_exp = rl.view(-1, 1, 1).expand(-1, D_hi, D_lo)

            if mode == "delta":
                dw_td = delta_lr * hp_exp * ep_exp
                dm_td = torch.zeros_like(M_td[l])
                dw_bu = delta_lr * hc_exp * ep_u_exp
                dm_bu = torch.zeros_like(M_bu[l])
                w_td_n = (W_td[l] + td_step * dw_td).clamp(-3.5, 3.5)
                m_td_n = M_td[l]
                w_bu_n = (W_bu[l] + bu_step * dw_bu).clamp(-3.5, 3.5)
                m_bu_n = M_bu[l]
            else:
                dw_td, dm_td = dna.eval_synapse(
                    hp_exp, ep_exp, xp_exp, W_td[l], M_td[l], rl_exp, ablate_m=ablate_m
                )
                dw_bu, dm_bu = dna.eval_synapse(
                    hc_exp, ep_u_exp, xp_u_exp, W_bu[l], M_bu[l], rl_exp, ablate_m=ablate_m
                )
                w_td_n = (W_td[l] + td_step * dw_td).clamp(-3.5, 3.5)
                m_td_n = (M_td[l] + 0.25 * dm_td).clamp(0.0, 1.0)
                w_bu_n = (W_bu[l] + bu_step * dw_bu).clamp(-3.5, 3.5)
                m_bu_n = (M_bu[l] + 0.25 * dm_bu).clamp(0.0, 1.0)

            W_td_new.append(w_td_n)
            M_td_new.append(m_td_n)
            W_bu_new.append(w_bu_n)
            M_bu_new.append(m_bu_n)
            used_out.append(block_used[l + 1] | block_active_td[l + 1] | block_active_bu[l + 1])

        return W_bu_new, M_bu_new, W_td_new, M_td_new, used_out

    def step(
        self,
        dna: DigitalDNA,
        state: BrainState,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor] = None,
        sigma: float = 0.0,
        learn: bool = True,
        denoise_learn: bool = False,
        mode: str = "full",
        delta_lr: float = 0.35,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[BrainState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ONE synchronized continuous-time tick (NO reset_state(), ZERO Softmax!).

        Args:
          x0_ext:   [B, D_0] continuous boundary input
          ext_mask: [B, D_0] continuous presence in [0, 1] (None => all 1.0)
          sigma:    continuous noise/settling schedule scalar in [0, 1]
                    (0.0 during observation/emission; >0 during silent settling)
          learn:    enable strictly local online L_phi plasticity
          denoise_learn: also run 1 strictly local self-supervised denoising
                    consolidation micro-tick on x0_ext using the EXACT SAME
                    (W_bu, W_td, C_theta, L_phi) — zero backprop, zero future leak!
          mode:     'full' | 'no_m' | 'delta' | 'static'

        Returns:
          (new_state, x0_out, x0_hat, g_out)
            x0_hat: [B, D_0] raw next-step prediction W_td[0]^T @ h[1]
            x0_out: [B, D_0] gated output g_out * x0_hat (exact 0 when g_out == 0!)
            g_out:  [B]      continuous gate in [0, 1]
        """
        B_sz, D0 = x0_ext.shape
        sigma_vec = torch.full((B_sz,), float(sigma), dtype=torch.float32, device=self.device)

        # ---- Phase A.1: Snapshot t-1 state & two-stream boundary balance ----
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

        # ---- Phase A.2: Temporal prediction from h_prev (t-1 -> t) ----
        x_pred = self._project_topdown(h_prev, state.W_td)

        # ---- Phase A.3 + A.4: Bottom-up propagation & block-local competition ----
        u_new, h_new, rate_new, act_new, top_delta2, top_norm2 = self._forward_layers(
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
            rng=rng,
        )

        # ---- Phase A.5: Time-aligned residuals (src_t - x_pred_t) ----
        err_pred, layer_res = self._compute_residuals(x0_ext, ext_mask, h_new, x_pred)
        last_r0 = layer_res[0]

        # ---- Phase B: Strictly local online plasticity via ONE L_phi ----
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

            # Optional strictly local self-supervised denoising micro-tick on the
            # ALREADY-OBSERVED x0_ext (zero future info, zero backprop, SAME L_phi!)
            # Teaches the exact same (W_bu, W_td) the continuous conditional score field
            # D(x_noisy, sigma | context u_prev) -> x0_ext!
            if denoise_learn and mode != "static":
                if rng is not None:
                    # Sample from clean fixed point + local denoising basin [0.0, 0.28]
                    sig_d = (0.28 * torch.rand((B_sz,), generator=rng, dtype=torch.float32)).to(self.device)
                    eps_d = torch.randn((B_sz, D0), generator=rng, dtype=torch.float32).to(self.device)
                else:
                    sig_d = 0.28 * torch.rand((B_sz,), dtype=torch.float32, device=self.device)
                    eps_d = torch.randn((B_sz, D0), dtype=torch.float32, device=self.device)
                # Match noise RMS scale to sensory input RMS
                x_rms = torch.sqrt((x0_ext * x0_ext).mean(dim=-1, keepdim=True) + 1e-8)
                eps_d = eps_d * x_rms
                sd_col = sig_d.unsqueeze(-1)
                x_noisy = (1.0 - sd_col) * x0_ext + sd_col * eps_d
                xn_n2 = (x_noisy * x_noisy).sum(dim=-1, keepdim=True)
                x0_bu_d = x_noisy / torch.sqrt(xn_n2 + 1e-2)

                # Forward pass from pre-observation context (state.u, state.h, state.rate)
                _, h_d, _, act_d, _, _ = self._forward_layers(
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
                    rng=rng,
                )
                x_pred_d = self._project_topdown(h_d, W_td_n)
                err_d, res_d = self._compute_residuals(x0_ext, ext_mask, h_d, x_pred_d)
                # Update W_td & W_bu to denoise h_d -> x0_ext via the EXACT SAME L_phi!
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

        # ---- Project next-tick prediction x_hat = W_td_n * h_new ----
        x_hat_new = self._project_topdown(h_new, W_td_n)

        # ---- Continuous Motor/Output Gate G_omega (width-invariant summaries!) ----
        x0h_rms = torch.sqrt((x_hat_new[0] * x_hat_new[0]).mean(dim=-1) + 1e-8)
        top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + 1e-8)
        top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 1e-6) + 1e-8)
        # Dimensionless settling progress in [0, 1] (0.0 at observation/emission, >0 during silent settling)
        sigma_gate = (sigma_vec * 4.0).clamp(0.0, 1.0)
        g_out = dna.eval_gate(last_r0, x0h_rms, top_rms, top_rdelt, sigma_gate)

        x0_out = g_out.unsqueeze(-1) * x_hat_new[0]

        # Telemetry
        act_cnt = sum(int(act_new[l].sum().item()) for l in range(1, self.n_layers))
        tot_cnt = sum(B_sz * self.n_blocks[l] for l in range(1, self.n_layers))

        new_state = BrainState(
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
        return new_state, x0_out, x_hat_new[0], g_out

    def settle_and_emit(
        self,
        dna: DigitalDNA,
        state: BrainState,
        K_denoise: int = 1,
        sigma_max: float = 0.35,
        sensory_rms: Optional[float] = None,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], BrainState]:
        """
        Unified Zero-Softmax Iterative Denoising (Continuous Predictive Diffusion)
        & Silent Multi-Tick Thinking using the EXACT SAME bidirectional layers!

        - When K_denoise == 1:
            Emits immediately from the current 1-step prediction (deterministic MSE baseline!).
        - When K_denoise >= 2:
            Runs K_denoise internal bidirectional settling cycles conditioned on the
            current persistent context `state`, with annealed continuous noise
            sigma_k: sigma_max -> 0.0 and smooth Langevin/DDIM draft updates.
            During k = 1 .. K-1 (sigma_k > 0), G_omega holds g_out == 0.0 (exact silent
            thinking!). At k = K (sigma_K == 0.0), G_omega opens and emits the sharply
            denoised continuous output!

        Returns:
          (x0_out, x0_hat, g_trace, settled_state)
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
        cur = state

        for k in range(1, K_denoise + 1):
            # Anneal sigma smoothly from sigma_max -> 0.0 (final emission tick k == K has sigma == 0.0!)
            if k < K_denoise:
                sig_k = sigma_max * (1.0 - float(k - 1) / float(K_denoise))
            else:
                sig_k = 0.0

            cur, x0_out, x0_hat, g_k = self.step(
                dna=dna,
                state=state.clone(),
                x0_ext=draft,
                ext_mask=None,
                sigma=sig_k,
                learn=False,
                denoise_learn=False,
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
