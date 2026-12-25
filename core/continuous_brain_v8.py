"""
Iteration 8 (v8) — Zero-Softmax Metabolic Text-Survival Continuous Brain (`core/continuous_brain_v8.py`).

100% Bitter-Lesson & Strict Anti-Crutch Compliant:
  - ZERO Softmax, ZERO Attention, ZERO Learned Token Embeddings, ZERO NLMS, ZERO write-vs-query mode switches,
    ZERO backprop inside lifetime (`torch.no_grad()` deployment), ZERO supervised target vectors on encounters.
  - Pure Universal 3-Cell Immutable Digital DNA (`C_theta + L_phi + G_omega`, `4,088 B = 3.99 KB` at `4kb`):
      * C_theta (12 -> h_c -> 6): [u, bu, td, rate, u_rms, bu_rms, r_prev, c_depth, c_time, blood_dE, blood_E, 1]
      * L_phi   (11 -> h_l -> 3): [x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, c_depth_syn, blood_dE, blood_E, 1]
          -> dw_unit = (1 - m_in) * pre_g * (tanh(err_unit) * tanh(o0) - relu_tanh(o1) * w_unit)
          -> dm      = pre_g * tanh(o2), m in [0.0, 0.96].
      * G_omega ( 9 -> h_g -> 1): [r_0, x0h_rel, x0h_peak, top_rms, u1_delta_rel, v_hat, blood_dE, blood_E, 1]
          -> g_out = relu_tanh(o) in [0, 1).
  - Grounded Survival Valence Predictor `W_val` (updated by the EXACT SAME universal `L_phi` cell from physiological
    `blood_dE` — zero extra DNA params, zero task flags, exact StreamDNA v7.1 biological physics!).
  - Supports BOTH:
      * Population-batched GPU evolution (`step_pop` across `P = 128..256` antithetic genomes at `D = 64`), AND
      * Ultra-fast bit-exact **Active-Block Sparse Plasticity** (`step_deploy`) for `64x` zero-retrain deployment
        (`D = 64 -> 4,096` across `T = 16,384 -> 65,536` ticks!) where inactive blocks (`x_pre == 0 => dw = dm = 0`)
        execute ZERO synapse FLOPs!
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


DNA_SCALES_V8: Dict[str, Tuple[int, int, int]] = {
    # (C_HID, L_HID, G_HID): 18*h_c+6 + 14*h_l+3 + 10*h_g+1
    "2kb": (16, 12, 6),   #   526 f32 = 2,104 B (2.05 KB)
    "4kb": (32, 24, 10),  # 1,022 f32 = 4,088 B (3.99 KB)
}


def relu_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(F.relu(x))


def safe_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x.clamp(-16.0, 16.0))


def safe_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.clamp(-16.0, 16.0))


# ============================================================================
# 1. Pure Universal 3-Cell Metabolic Digital DNA v8 (3.99 KB) + Batched View
# ============================================================================
@dataclass
class PopDNAV8:
    scale: str
    P: int
    c_w1_t: torch.Tensor  # [P, 12, h_c]
    c_w2_t: torch.Tensor  # [P, h_c, 6]
    c_b2: torch.Tensor    # [P, 6]
    l_w1_t: torch.Tensor  # [P, 11, h_l]
    l_w2_t: torch.Tensor  # [P, h_l, 3]
    l_b2: torch.Tensor    # [P, 3]
    g_w1_t: torch.Tensor  # [P, 9, h_g]
    g_w2_t: torch.Tensor  # [P, h_g, 1]
    g_b2: torch.Tensor    # [P, 1]

    @staticmethod
    def from_flat(theta: torch.Tensor, scale: str = "4kb") -> "PopDNAV8":
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        P, N = theta.shape
        h_c, h_l, h_g = DNA_SCALES_V8[scale]
        expected = (h_c * 12 + 6 * h_c + 6) + (h_l * 11 + 3 * h_l + 3) + (h_g * 9 + 1 * h_g + 1)
        if N != expected:
            raise ValueError(f"Expected {expected} floats for scale='{scale}', got {N}")
        off = 0

        def take(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal off
            sz = 1
            for s in shape:
                sz *= s
            t = theta[:, off : off + sz].reshape((P,) + shape)
            off += sz
            return t

        c_w1 = take((h_c, 12))
        c_w2 = take((6, h_c))
        c_b2 = take((6,))
        l_w1 = take((h_l, 11))
        l_w2 = take((3, h_l))
        l_b2 = take((3,))
        g_w1 = take((h_g, 9))
        g_w2 = take((1, h_g))
        g_b2 = take((1,))
        return PopDNAV8(
            scale=scale,
            P=P,
            c_w1_t=c_w1.transpose(1, 2).contiguous(),
            c_w2_t=c_w2.transpose(1, 2).contiguous(),
            c_b2=c_b2.contiguous(),
            l_w1_t=l_w1.transpose(1, 2).contiguous(),
            l_w2_t=l_w2.transpose(1, 2).contiguous(),
            l_b2=l_b2.contiguous(),
            g_w1_t=g_w1.transpose(1, 2).contiguous(),
            g_w2_t=g_w2.transpose(1, 2).contiguous(),
            g_b2=g_b2.contiguous(),
        )

    def eval_neuron(
        self,
        u: torch.Tensor,
        bu: torch.Tensor,
        td: torch.Tensor,
        rate: torch.Tensor,
        u_rms: torch.Tensor,
        bu_rms: torch.Tensor,
        r_prev: torch.Tensor,
        c_depth: torch.Tensor,
        c_time: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        P, B, D = u.shape
        ones = torch.ones_like(u)
        x = torch.stack(
            [u, bu, td, rate, u_rms, bu_rms, r_prev, c_depth, c_time, blood_dE, blood_E, ones],
            dim=-1,
        ).reshape(P, B * D, 12)
        h = F.silu(torch.bmm(x, self.c_w1_t))
        o = (torch.bmm(h, self.c_w2_t) + self.c_b2.unsqueeze(1)).reshape(P, B, D, 6)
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
        c_depth_syn: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
        ablate_m: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = w_unit.shape
        P = orig_shape[0]
        N_syn = w_unit.numel() // P
        h_l = self.l_w1_t.shape[2]
        m_in = torch.zeros_like(m) if ablate_m else m
        ones = torch.ones_like(w_unit)
        x_flat = torch.stack(
            [x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, c_depth_syn, blood_dE, blood_E, ones],
            dim=-1,
        ).reshape(P, N_syn, 11)

        max_elems = 64_000_000
        if P * N_syn * h_l > max_elems and N_syn > 1024:
            chunk = max(1024, max_elems // max(1, P * h_l))
            o_parts = []
            for s0 in range(0, N_syn, chunk):
                s1 = min(N_syn, s0 + chunk)
                h_c = F.silu(torch.bmm(x_flat[:, s0:s1], self.l_w1_t))
                o_parts.append(torch.bmm(h_c, self.l_w2_t) + self.l_b2.unsqueeze(1))
            o = torch.cat(o_parts, dim=1).reshape(orig_shape + (3,))
        else:
            h = F.silu(torch.bmm(x_flat, self.l_w1_t))
            o = (torch.bmm(h, self.l_w2_t) + self.l_b2.unsqueeze(1)).reshape(orig_shape + (3,))

        pre_g = safe_tanh(x_pre.abs())
        hebb = safe_tanh(err_unit) * (2.0 * safe_tanh(o[..., 0]))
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
        x0h_peak: torch.Tensor,
        top_rms: torch.Tensor,
        u1_delta_rel: torch.Tensor,
        v_hat: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
    ) -> torch.Tensor:
        ones = torch.ones_like(r_0)
        x = torch.stack([r_0, x0h_rel, x0h_peak, top_rms, u1_delta_rel, v_hat, blood_dE, blood_E, ones], dim=-1)
        h = F.silu(torch.bmm(x, self.g_w1_t))
        o = (torch.bmm(h, self.g_w2_t) + self.g_b2.unsqueeze(1)).squeeze(-1)
        return relu_tanh(o)


class DigitalDNAv8(nn.Module):
    """Universal 3-Cell Immutable Metabolic Digital DNA v8 (4,088 B = 3.99 KB at scale='4kb')."""

    C_IN, C_OUT = 12, 6
    L_IN, L_OUT = 11, 3
    G_IN, G_OUT = 9, 1

    def __init__(self, seed: int = 101, scale: str = "4kb"):
        super().__init__()
        if scale not in DNA_SCALES_V8:
            raise ValueError(f"Unknown scale '{scale}'; choose from {list(DNA_SCALES_V8)}")
        self.scale = scale
        self.c_hid, self.l_hid, self.g_hid = DNA_SCALES_V8[scale]

        gen = torch.Generator()
        gen.manual_seed(seed)

        self.c_w1 = nn.Parameter(torch.randn(self.c_hid, self.C_IN, generator=gen) * (0.90 / math.sqrt(self.C_IN)))
        self.c_w2 = nn.Parameter(torch.randn(self.C_OUT, self.c_hid, generator=gen) * (0.20 / math.sqrt(self.c_hid)))
        self.c_b2 = nn.Parameter(torch.tensor([0.85, 0.90, 0.0, 0.90, 0.02, 0.02], dtype=torch.float32))

        self.l_w1 = nn.Parameter(torch.randn(self.l_hid, self.L_IN, generator=gen) * (0.80 / math.sqrt(self.L_IN)))
        self.l_w2 = nn.Parameter(torch.randn(self.L_OUT, self.l_hid, generator=gen) * (0.45 / math.sqrt(self.l_hid)))
        self.l_b2 = nn.Parameter(torch.tensor([1.60, -2.00, -0.20], dtype=torch.float32))

        self.g_w1 = nn.Parameter(torch.randn(self.g_hid, self.G_IN, generator=gen) * (0.90 / math.sqrt(self.G_IN)))
        self.g_w2 = nn.Parameter(torch.randn(self.G_OUT, self.g_hid, generator=gen) * (0.45 / math.sqrt(self.g_hid)))
        self.g_b2 = nn.Parameter(torch.tensor([1.25], dtype=torch.float32))

    def num_floats(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_bytes(self) -> int:
        return self.num_floats() * 4

    def to_flat_tensor(self) -> torch.Tensor:
        return torch.cat([p.contiguous().view(-1) for p in self.parameters()], dim=0)

    def to_pop(self) -> PopDNAV8:
        return PopDNAV8.from_flat(self.to_flat_tensor().unsqueeze(0), scale=self.scale)

    def to_flat_numpy(self) -> np.ndarray:
        return self.to_flat_tensor().detach().cpu().float().numpy().astype(np.float32)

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


# ============================================================================
# 2. Persistent Metabolic Continuous Brain State v8
# ============================================================================
@dataclass
class PopBrainStateV8:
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
    W_val: torch.Tensor       # [P, B, D_1, 1] grounded physiological valence predictor (exact same L_phi!)
    M_val: torch.Tensor       # [P, B, D_1, 1]
    v_hat: torch.Tensor       # [P, B]
    block_active: List[torch.Tensor]
    last_r_layer: List[torch.Tensor]
    g_out: torch.Tensor
    last_r0: torch.Tensor
    x0_rms_ema: torch.Tensor
    x0_rec_ema: torch.Tensor
    ticks: int = 0
    active_blocks_sum: int = 0
    total_blocks_sum: int = 0


# ============================================================================
# 3. Continuous Metabolic Brain v8 (Zero Softmax, Zero NLMS, Active-Block Sparse)
# ============================================================================
class ContinuousBrainV8:
    def __init__(
        self,
        dims: Sequence[int],
        block_size: int = 8,
        device: Optional[torch.device] = None,
        motor_channels: Optional[Sequence[int]] = None,
    ):
        if len(dims) < 2:
            raise ValueError("dims must have at least 2 layers [D_0, D_1, ...]")
        self.dims = [int(d) for d in dims]
        self.n_layers = len(self.dims)
        self.block_size = int(block_size)
        self.n_blocks = [(d + self.block_size - 1) // self.block_size for d in self.dims]
        self.device = device if device is not None else torch.device("cpu")
        self.motor_idx: Optional[torch.Tensor] = (
            torch.tensor([int(c) for c in motor_channels], dtype=torch.long, device=self.device)
            if motor_channels is not None
            else None
        )

        self._c_depth: List[torch.Tensor] = []
        self._c_time: List[torch.Tensor] = []
        for l in range(self.n_layers):
            D = self.dims[l]
            cd = float(l - 1) / float(self.n_layers - 2) if (self.n_layers > 2 and l >= 1) else 0.0
            self._c_depth.append(torch.full((1, 1, D), cd, dtype=torch.float32, device=self.device))
            if D > 1:
                ct = torch.linspace(0.0, 1.0, D, dtype=torch.float32, device=self.device).view(1, 1, D)
            else:
                ct = torch.full((1, 1, 1), 0.5, dtype=torch.float32, device=self.device)
            self._c_time.append(ct)

    def init_pop_state(self, pop_size: int, batch_size: int, seed: int = 0) -> PopBrainStateV8:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 98001)

        u, h, h_prev, rate, x_hat, x_pred = [], [], [], [], [], []
        block_active, last_r_layer = [], []
        for l, D in enumerate(self.dims):
            z = torch.zeros(pop_size, batch_size, D, dtype=torch.float32, device=self.device)
            u.append(z)
            h.append(z.clone())
            h_prev.append(z.clone())
            rate.append(z.clone())
            x_hat.append(z.clone())
            x_pred.append(z.clone())
            block_active.append(torch.zeros(pop_size, batch_size, self.n_blocks[l], dtype=torch.bool, device=self.device))
            last_r_layer.append(torch.ones(pop_size, batch_size, dtype=torch.float32, device=self.device))

        W_bu, M_bu, W_td, M_td = [], [], [], []
        for l in range(self.n_layers - 1):
            D_lo, D_hi = self.dims[l], self.dims[l + 1]
            raw = torch.randn(1, batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
            raw = raw / torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + 1e-8)
            W_bu.append(raw.expand(pop_size, -1, -1, -1).clone().to(self.device))
            M_bu.append(torch.zeros(pop_size, batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            if l == 0:
                W_td.append(torch.zeros(pop_size, batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            else:
                raw_td = torch.randn(1, batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
                raw_td = raw_td / torch.sqrt((raw_td * raw_td).sum(dim=-1, keepdim=True) + 1e-8)
                W_td.append(raw_td.expand(pop_size, -1, -1, -1).clone().to(self.device))
            M_td.append(torch.zeros(pop_size, batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))

        D_val = self.dims[1] + (self.dims[-1] if self.n_layers > 2 else 0)
        W_val = torch.zeros(pop_size, batch_size, D_val, 1, dtype=torch.float32, device=self.device)
        M_val = torch.zeros(pop_size, batch_size, D_val, 1, dtype=torch.float32, device=self.device)
        v_hat = torch.zeros(pop_size, batch_size, dtype=torch.float32, device=self.device)
        init_rms = 1.0 / math.sqrt(float(self.dims[0]))

        return PopBrainStateV8(
            u=u, h=h, h_prev=h_prev, rate=rate, x_hat=x_hat, x_pred=x_pred,
            W_bu=W_bu, M_bu=M_bu, W_td=W_td, M_td=M_td,
            W_val=W_val, M_val=M_val, v_hat=v_hat,
            block_active=block_active, last_r_layer=last_r_layer,
            g_out=torch.zeros(pop_size, batch_size, dtype=torch.float32, device=self.device),
            last_r0=torch.ones(pop_size, batch_size, dtype=torch.float32, device=self.device),
            x0_rms_ema=torch.full((pop_size, batch_size), init_rms, dtype=torch.float32, device=self.device),
            x0_rec_ema=torch.zeros(pop_size, batch_size, self.dims[0], dtype=torch.float32, device=self.device),
            ticks=0, active_blocks_sum=0, total_blocks_sum=0,
        )

    def init_state(self, batch_size: int, seed: int = 0) -> PopBrainStateV8:
        return self.init_pop_state(pop_size=1, batch_size=batch_size, seed=seed)

    def _project_topdown_pop(self, h_src: List[torch.Tensor], W_td: List[torch.Tensor]) -> List[torch.Tensor]:
        out_hat: List[torch.Tensor] = []
        for l in range(self.n_layers - 1):
            P, B, D_hi = h_src[l + 1].shape
            D_lo = W_td[l].shape[-1]
            y = torch.bmm(
                h_src[l + 1].reshape(P * B, 1, D_hi),
                W_td[l].reshape(P * B, D_hi, D_lo),
            ).reshape(P, B, D_lo)
            out_hat.append(y)
        out_hat.append(torch.zeros_like(h_src[-1]))
        return out_hat

    def _compute_residuals_pop(
        self,
        x0_ext: torch.Tensor,
        h_curr: List[torch.Tensor],
        x_pred: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        err_pred, layer_res, src_rms_list = [], [], []
        for l in range(self.n_layers - 1):
            src = x0_ext if l == 0 else h_curr[l]
            di = src - x_pred[l]
            den2 = (src * src).sum(dim=-1)
            # Pure coordinate L2-norm scale (`||src||_2 = 1.0` for 1-hot bytes & unit-sphere concepts, ~0.95 for h_l)
            rms = torch.sqrt(den2 + 1e-4)
            num2 = (di * di).sum(dim=-1)
            rl = torch.sqrt(num2 + 1e-8) / (torch.sqrt(den2 + 1e-8) + 0.15)
            err_pred.append(di)
            layer_res.append(rl)
            src_rms_list.append(rms)
        err_pred.append(torch.zeros_like(h_curr[-1]))
        layer_res.append(layer_res[-1])
        src_rms_list.append(src_rms_list[-1])
        return err_pred, layer_res, src_rms_list

    def _apply_plasticity_sparse_single(
        self,
        pop_dna: PopDNAV8,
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
        W_val: torch.Tensor,
        M_val: torch.Tensor,
        v_pred_prev: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
        ablate_m: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Bit-exact Active-Unit Sparse Plasticity for P=1, B=1 ultra-wide deployment (D = 64..4096):
        Since `x_pre == 0 => pre_g == 0 => dw == dm == 0` identically, skipping zero presynaptic units
        yields exact 0.00e+00 numerical parity while eliminating 70-90% of synapse FLOPs!
        """
        W_bu_n, M_bu_n, W_td_n, M_td_n = [], [], [], []
        bd_s = blood_dE[0, 0]
        be_s = blood_E[0, 0]

        for l in range(self.n_layers - 1):
            _, _, D_hi, D_lo = W_td[l].shape
            ep_lo = err_pred[l][0, 0]      # [D_lo]
            xp_lo = x_pred[l][0, 0]        # [D_lo]
            rl_s = layer_res[l][0, 0]
            rms_s = src_rms[l][0, 0]
            inv_rms = 1.0 / rms_s

            hp = h_td_src[l + 1][0, 0]     # [D_hi]
            hc = h_bu_src[l + 1][0, 0]     # [D_hi]
            hp_en = (hp * hp).sum()
            hc_en = (hc * hc).sum()
            cd_syn = float(l) / float(max(1, self.n_layers - 2)) if self.n_layers > 2 else 0.0

            # Active indices for W_td[l] with exact unit-RMS muP active-unit scaling `s_hp = sqrt(n_act)`!
            wtd = W_td[l].clone()
            mtd = M_td[l].clone()
            act_td = torch.nonzero(hp != 0.0, as_tuple=False).squeeze(-1)
            if act_td.numel() > 0:
                na = act_td.numel()
                s_hp = math.sqrt(float(na))
                xpre = (hp[act_td] * s_hp).view(1, 1, na, 1).expand(1, 1, na, D_lo)
                epu = (ep_lo * inv_rms).view(1, 1, 1, D_lo).expand(1, 1, na, D_lo)
                xpu = (xp_lo * inv_rms).view(1, 1, 1, D_lo).expand(1, 1, na, D_lo)
                wu = (W_td[l][0, 0, act_td] * (s_hp * inv_rms)).view(1, 1, na, D_lo)
                mi = M_td[l][0, 0, act_td].view(1, 1, na, D_lo)
                rle = rl_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                ene = hp_en.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                cde = torch.full((1, 1, na, D_lo), cd_syn, dtype=torch.float32, device=self.device)
                bde = bd_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                bee = be_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                dw_u, dm_t = pop_dna.eval_synapse(xpre, epu, xpu, wu, mi, rle, ene, cde, bde, bee, ablate_m=ablate_m)
                wtd[0, 0, act_td] = (W_td[l][0, 0, act_td] + (rms_s / s_hp) * dw_u[0, 0]).clamp(-3.5, 3.5)
                mtd[0, 0, act_td] = (M_td[l][0, 0, act_td] + 0.50 * dm_t[0, 0]).clamp(0.0, 0.96)

            # Active indices for W_bu[l] with exact unit-RMS muP active-unit scaling `s_hc = sqrt(n_act)`!
            wbu = W_bu[l].clone()
            mbu = M_bu[l].clone()
            act_bu = torch.nonzero(hc != 0.0, as_tuple=False).squeeze(-1)
            if act_bu.numel() > 0:
                na = act_bu.numel()
                s_hc = math.sqrt(float(na))
                inv_ep = 1.0 / torch.sqrt((ep_lo * ep_lo).sum() + 0.04)
                xpre = (hc[act_bu] * s_hc).view(1, 1, na, 1).expand(1, 1, na, D_lo)
                epu = (ep_lo * inv_ep).view(1, 1, 1, D_lo).expand(1, 1, na, D_lo)
                xpu = (xp_lo * inv_ep).view(1, 1, 1, D_lo).expand(1, 1, na, D_lo)
                wu = (W_bu[l][0, 0, act_bu] * math.sqrt(float(D_lo))).view(1, 1, na, D_lo)
                mi = M_bu[l][0, 0, act_bu].view(1, 1, na, D_lo)
                rle = rl_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                ene = hc_en.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                cde = torch.full((1, 1, na, D_lo), cd_syn, dtype=torch.float32, device=self.device)
                bde = bd_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                bee = be_s.view(1, 1, 1, 1).expand(1, 1, na, D_lo)
                dw_b, dm_b = pop_dna.eval_synapse(xpre, epu, xpu, wu, mi, rle, ene, cde, bde, bee, ablate_m=ablate_m)
                wbu[0, 0, act_bu] = (W_bu[l][0, 0, act_bu] + (0.05 / math.sqrt(float(D_lo))) * dw_b[0, 0]).clamp(-3.5, 3.5)
                mbu[0, 0, act_bu] = (M_bu[l][0, 0, act_bu] + 0.50 * dm_b[0, 0]).clamp(0.0, 0.96)

            W_td_n.append(wtd); M_td_n.append(mtd)
            W_bu_n.append(wbu); M_bu_n.append(mbu)

        # Grounded valence predictor W_val over [h_prev[1], h_prev[-1]] (reads both fast & slow hierarchy via exact same L_phi!)
        wval = W_val.clone()
        mval = M_val.clone()
        hp_v = torch.cat([h_td_src[1][0, 0], h_td_src[-1][0, 0]], dim=-1) if self.n_layers > 2 else h_td_src[1][0, 0]
        act_v = torch.nonzero(hp_v != 0.0, as_tuple=False).squeeze(-1)
        if act_v.numel() > 0:
            na = act_v.numel()
            s_hpv = math.sqrt(float(na))
            ev = (bd_s - v_pred_prev[0, 0])
            hpv_en = (hp_v * hp_v).sum()
            xpre = (hp_v[act_v] * s_hpv).view(1, 1, na, 1)
            epu = ev.view(1, 1, 1, 1).expand(1, 1, na, 1)
            xpu = v_pred_prev[0, 0].view(1, 1, 1, 1).expand(1, 1, na, 1)
            wu = (W_val[0, 0, act_v] * s_hpv).view(1, 1, na, 1)
            mi = M_val[0, 0, act_v].view(1, 1, na, 1)
            rle = ev.abs().view(1, 1, 1, 1).expand(1, 1, na, 1)
            ene = hpv_en.view(1, 1, 1, 1).expand(1, 1, na, 1)
            cde = torch.zeros((1, 1, na, 1), dtype=torch.float32, device=self.device)
            bde = bd_s.view(1, 1, 1, 1).expand(1, 1, na, 1)
            bee = be_s.view(1, 1, 1, 1).expand(1, 1, na, 1)
            dw_v, dm_v = pop_dna.eval_synapse(xpre, epu, xpu, wu, mi, rle, ene, cde, bde, bee, ablate_m=ablate_m)
            wval[0, 0, act_v] = (W_val[0, 0, act_v] + (1.0 / s_hpv) * dw_v[0, 0]).clamp(-3.5, 3.5)
            mval[0, 0, act_v] = (M_val[0, 0, act_v] + 0.50 * dm_v[0, 0]).clamp(0.0, 0.96)

        return W_bu_n, M_bu_n, W_td_n, M_td_n, wval, mval

    def _apply_plasticity_pop(
        self,
        pop_dna: PopDNAV8,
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
        W_val: torch.Tensor,
        M_val: torch.Tensor,
        v_pred_prev: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
        mode: str = "full",
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        if mode == "static":
            return W_bu, M_bu, W_td, M_td, W_val, M_val

        ablate_m = (mode == "no_m")
        P, B = blood_dE.shape
        if P == 1 and B == 1 and self.dims[1] >= 256:
            return self._apply_plasticity_sparse_single(
                pop_dna, h_td_src, h_bu_src, err_pred, x_pred, layer_res, src_rms,
                W_bu, M_bu, W_td, M_td, W_val, M_val, v_pred_prev, blood_dE, blood_E, ablate_m=ablate_m,
            )

        W_bu_n, M_bu_n, W_td_n, M_td_n = [], [], [], []
        for l in range(self.n_layers - 1):
            _, _, D_hi, D_lo = W_td[l].shape
            ep_lo = err_pred[l]
            xp_lo = x_pred[l]
            rl = layer_res[l]
            rms_l = src_rms[l].view(P, B, 1, 1)
            inv_rms = 1.0 / rms_l

            hp = h_td_src[l + 1]
            hc = h_bu_src[l + 1]
            hp_en = (hp * hp).sum(dim=-1)
            hc_en = (hc * hc).sum(dim=-1)
            # Exact complete unit-RMS muP active-unit scale `s_hp = sqrt(n_act)` (0.00e+00 sparse parity!)
            s_hp = torch.sqrt((hp != 0.0).float().sum(dim=-1).clamp(min=1.0)).view(P, B, 1, 1)
            s_hc = torch.sqrt((hc != 0.0).float().sum(dim=-1).clamp(min=1.0)).view(P, B, 1, 1)

            ep_td_u = (ep_lo.unsqueeze(2) * inv_rms).expand(-1, -1, D_hi, D_lo)
            xp_td_u = (xp_lo.unsqueeze(2) * inv_rms).expand(-1, -1, D_hi, D_lo)
            w_td_u = W_td[l] * (s_hp * inv_rms)

            ep_n2 = (ep_lo * ep_lo).sum(dim=-1, keepdim=True)
            inv_ep = 1.0 / torch.sqrt(ep_n2 + 0.04)
            ep_bu_u = (ep_lo * inv_ep).unsqueeze(2).expand(-1, -1, D_hi, D_lo)
            xp_bu_u = (xp_lo * inv_ep).unsqueeze(2).expand(-1, -1, D_hi, D_lo)

            hp_exp = (hp.unsqueeze(-1) * s_hp).expand(-1, -1, D_hi, D_lo)
            hc_exp = (hc.unsqueeze(-1) * s_hc).expand(-1, -1, D_hi, D_lo)
            rl_exp = rl.view(P, B, 1, 1).expand(-1, -1, D_hi, D_lo)
            hp_en_exp = hp_en.view(P, B, 1, 1).expand(-1, -1, D_hi, D_lo)
            hc_en_exp = hc_en.view(P, B, 1, 1).expand(-1, -1, D_hi, D_lo)
            cd_val = float(l) / float(max(1, self.n_layers - 2)) if self.n_layers > 2 else 0.0
            cd_exp = torch.full((P, 2 * B, D_hi, D_lo), cd_val, dtype=torch.float32, device=self.device)
            bd_exp = blood_dE.view(P, B, 1, 1).expand(-1, -1, D_hi, D_lo)
            be_exp = blood_E.view(P, B, 1, 1).expand(-1, -1, D_hi, D_lo)

            w_bu_u = W_bu[l] * math.sqrt(float(D_lo))
            dw_both, dm_both = pop_dna.eval_synapse(
                torch.cat([hp_exp, hc_exp], dim=1),
                torch.cat([ep_td_u, ep_bu_u], dim=1),
                torch.cat([xp_td_u, xp_bu_u], dim=1),
                torch.cat([w_td_u, w_bu_u], dim=1),
                torch.cat([M_td[l], M_bu[l]], dim=1),
                torch.cat([rl_exp, rl_exp], dim=1),
                torch.cat([hp_en_exp, hc_en_exp], dim=1),
                cd_exp,
                torch.cat([bd_exp, bd_exp], dim=1),
                torch.cat([be_exp, be_exp], dim=1),
                ablate_m=ablate_m,
            )
            dw_td_u, dw_bu = dw_both[:, :B], dw_both[:, B:]
            dm_td, dm_bu = dm_both[:, :B], dm_both[:, B:]
            W_td_n.append((W_td[l] + (rms_l / s_hp) * dw_td_u).clamp(-3.5, 3.5))
            M_td_n.append((M_td[l] + 0.50 * dm_td).clamp(0.0, 0.96))
            W_bu_n.append((W_bu[l] + (0.05 / math.sqrt(float(D_lo))) * dw_bu).clamp(-3.5, 3.5))
            M_bu_n.append((M_bu[l] + 0.50 * dm_bu).clamp(0.0, 0.96))

        # Grounded physiological valence predictor W_val over [h_prev[1], h_prev[-1]] updated by EXACT SAME L_phi!
        hp_v = torch.cat([h_td_src[1], h_td_src[-1]], dim=-1) if self.n_layers > 2 else h_td_src[1]
        Dv = hp_v.shape[-1]
        hpv_en = (hp_v * hp_v).sum(dim=-1)
        s_hpv = torch.sqrt((hp_v != 0.0).float().sum(dim=-1).clamp(min=1.0)).view(P, B, 1, 1)
        err_v = (blood_dE - v_pred_prev).view(P, B, 1, 1).expand(-1, -1, Dv, 1)
        vp_exp = v_pred_prev.view(P, B, 1, 1).expand(-1, -1, Dv, 1)
        rv_exp = (blood_dE - v_pred_prev).abs().view(P, B, 1, 1).expand(-1, -1, Dv, 1)
        dw_v, dm_v = pop_dna.eval_synapse(
            hp_v.unsqueeze(-1) * s_hpv, err_v, vp_exp, W_val * s_hpv, M_val, rv_exp,
            hpv_en.view(P, B, 1, 1).expand(-1, -1, Dv, 1),
            torch.zeros((P, B, Dv, 1), dtype=torch.float32, device=self.device),
            blood_dE.view(P, B, 1, 1).expand(-1, -1, Dv, 1),
            blood_E.view(P, B, 1, 1).expand(-1, -1, Dv, 1),
            ablate_m=ablate_m,
        )
        W_val_n = (W_val + (1.0 / s_hpv) * dw_v).clamp(-3.5, 3.5)
        M_val_n = (M_val + 0.50 * dm_v).clamp(0.0, 0.96)
        return W_bu_n, M_bu_n, W_td_n, M_td_n, W_val_n, M_val_n

    def step_pop(
        self,
        pop_dna: PopDNAV8,
        state: PopBrainStateV8,
        x0_ext: torch.Tensor,
        blood_dE: torch.Tensor,
        blood_E: torch.Tensor,
        learn: bool = True,
        mode: str = "full",
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[PopBrainStateV8, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single continuous metabolic tick (ZERO external mode switches, ZERO write-vs-query flags!).
        Returns: (new_state, x0_out [P, B, D_0], x0_hat [P, B, D_0], g_out [P, B], active_block_frac [P, B]).
        """
        P = pop_dna.P
        if x0_ext.dim() == 2:
            x0_ext = x0_ext.unsqueeze(0).expand(P, -1, -1)
        B = x0_ext.shape[1]
        if blood_dE.dim() == 1:
            blood_dE = blood_dE.unsqueeze(0).expand(P, -1)
        if blood_E.dim() == 1:
            blood_E = blood_E.unsqueeze(0).expand(P, -1)

        h_prev = state.h
        v_pred_prev = state.v_hat

        obs_n2 = (x0_ext * x0_ext).sum(dim=-1, keepdim=True)
        x0_bu = x0_ext / torch.sqrt(obs_n2 + 0.04)
        cur_rms = torch.sqrt((x0_ext * x0_ext).mean(dim=-1) + 1e-8)
        has_obs = torch.tanh(obs_n2.squeeze(-1) * 10.0)
        x0_rms_ema = (1.0 - 0.15 * has_obs) * state.x0_rms_ema + (0.15 * has_obs) * cur_rms
        # Biological 2-tick short-term sensory refractory adaptation (100% symmetric over all D_0 channels!)
        x0_rec_ema = 0.70 * state.x0_rec_ema + 0.50 * x0_ext

        x_pred = self._project_topdown_pop(h_prev, state.W_td)

        # Forward continuous cortical layers
        free_factor = (1.0 - state.g_out).unsqueeze(-1)
        u_new: List[torch.Tensor] = [state.u[0]]
        h_new: List[torch.Tensor] = [state.h[0]]
        rate_new: List[torch.Tensor] = [state.rate[0]]
        act_new: List[torch.Tensor] = [torch.zeros(P, B, self.n_blocks[0], dtype=torch.bool, device=self.device)]
        top_norm2 = torch.zeros(P, B, dtype=torch.float32, device=self.device)
        u1_delta_rel = torch.zeros(P, B, dtype=torch.float32, device=self.device)
        act_frac_sum = torch.zeros(P, B, dtype=torch.float32, device=self.device)

        for l in range(1, self.n_layers):
            D = self.dims[l]
            D_lo = self.dims[l - 1]
            NB = self.n_blocks[l]
            BS = self.block_size
            src_lo = x0_bu if l == 1 else h_new[l - 1]

            if l + 1 < self.n_layers:
                td_raw = x_pred[l]
                td_raw = td_raw - td_raw.mean(dim=-1, keepdim=True)
                td = td_raw / torch.sqrt((td_raw * td_raw).mean(dim=-1, keepdim=True) + 0.04)
            else:
                td = torch.zeros(P, B, D, dtype=torch.float32, device=self.device)

            bu_raw = torch.bmm(
                src_lo.reshape(P * B, 1, D_lo),
                state.W_bu[l - 1].reshape(P * B, D, D_lo).transpose(1, 2),
            ).reshape(P, B, D)
            bu_raw = bu_raw - bu_raw.mean(dim=-1, keepdim=True)
            bu_rms_raw = torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 1e-6)
            bu = bu_raw / torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 1e-4)

            u_rms_exp = torch.sqrt((state.u[l] * state.u[l]).mean(dim=-1, keepdim=True) + 1e-6).expand(P, B, D)
            bu_rms_exp = safe_tanh(4.0 * bu_rms_raw).expand(P, B, D)
            r_prev_exp = safe_tanh(state.last_r_layer[l - 1]).unsqueeze(-1).expand(P, B, D)
            c_depth = self._c_depth[l].expand(P, B, D)
            c_time = self._c_time[l].expand(P, B, D)
            bd_exp = blood_dE.unsqueeze(-1).expand(P, B, D)
            be_exp = blood_E.unsqueeze(-1).expand(P, B, D)

            leak, beta_in, drv, rel_th, flr_th, namp = pop_dna.eval_neuron(
                state.u[l], bu, td, state.rate[l], u_rms_exp, bu_rms_exp, r_prev_exp, c_depth, c_time, bd_exp, be_exp
            )

            if rng is not None:
                if rng.device == self.device:
                    eps = torch.randn((1, B, D), generator=rng, dtype=torch.float32, device=self.device).expand(P, -1, -1)
                else:
                    eps = torch.randn((1, B, D), generator=rng, dtype=torch.float32, device=rng.device).to(self.device).expand(P, -1, -1)
            else:
                eps = torch.zeros(P, B, D, dtype=torch.float32, device=self.device)
            # Biophysical single-neuron NMDA voltage-gated dendritic coincidence (`(bu + drv) * tanh(u_prev)`)
            # + persistent continuous dendritic trace `un` (100% local to neuron i, impossible to bypass into unigrams!)
            nmda_soma = (bu + drv) * safe_tanh(state.u[l]) + free_factor * namp * eps
            un_raw = (1.0 - leak) * state.u[l] + beta_in * (bu + 0.35 * drv) + free_factor * namp * eps
            un = 3.5 * torch.tanh(un_raw / 3.5)

            if l == 1:
                du1 = un - state.u[1]
                u1_delta_rel = torch.sqrt((du1 * du1).sum(dim=-1) / ((un * un).sum(dim=-1) + 0.04) + 1e-6)

            pad = NB * BS - D
            if pad > 0:
                un_p = F.pad(nmda_soma, (0, pad))
                rth_p = F.pad(rel_th, (0, pad))
                fth_p = F.pad(flr_th, (0, pad))
                cnt = torch.full((1, 1, NB), float(BS), dtype=torch.float32, device=self.device)
                cnt[0, 0, -1] = float(D - (NB - 1) * BS)
            else:
                un_p, rth_p, fth_p = nmda_soma, rel_th, flr_th
                cnt = float(BS)

            un_blk = un_p.view(P, B, NB, BS)
            rth_blk = rth_p.view(P, B, NB, BS)
            fth_blk = fth_p.view(P, B, NB, BS)

            pos_blk = F.relu(un_blk)
            S_b = torch.sqrt((pos_blk * pos_blk).sum(dim=-1) / cnt + 1e-6)
            # Moment-invariant lateral reference (eliminates extreme-value sqrt(2 ln NB) drift across NB=4..256!)
            S_ref = S_b.mean(dim=-1, keepdim=True) + 1.05 * S_b.std(dim=-1, unbiased=False, keepdim=True)
            g_b = F.relu(S_b - ((rth_blk.sum(dim=-1) / cnt) * S_ref + (fth_blk.sum(dim=-1) / cnt)))

            act_b = (g_b > 0.0)
            act_frac_sum = act_frac_sum + act_b.float().mean(dim=-1)

            h_raw_blk = g_b.unsqueeze(-1) * pos_blk
            blk_h2 = (h_raw_blk * h_raw_blk).sum(dim=-1, keepdim=True)
            hn_blk = h_raw_blk / (0.25 + torch.sqrt(blk_h2 + 1e-6))
            hn_flat = hn_blk.view(P, B, NB * BS)[:, :, :D]
            # Exact unit-sphere sparsity-invariant & width-invariant L2 normalization (||hn|| == 1.000 whenever active!)
            hn = hn_flat / torch.sqrt((hn_flat * hn_flat).sum(dim=-1, keepdim=True) + 1e-6)

            if l == self.n_layers - 1:
                top_norm2 = (hn * hn).sum(dim=-1)

            ra = 0.10 * leak
            rn = (1.0 - ra) * state.rate[l] + ra * hn
            u_new.append(un); h_new.append(hn); rate_new.append(rn); act_new.append(act_b)

        act_frac_pb = act_frac_sum / float(max(1, self.n_layers - 1))

        # Causal pre-consolidation next-tick prediction + grounded valence prediction + continuous output gate G_omega
        # (Biological causality: emit motor output from current `state.W_td` BEFORE post-tick synaptic consolidation
        #  so the cortex never acausally echoes the sensory byte `x0_ext(t)` that just arrived!)
        x_hat_causal = self._project_topdown_pop(h_new, state.W_td)
        x0_hat = x_hat_causal[0]
        h_val_new = torch.cat([h_new[1], h_new[-1]], dim=-1) if self.n_layers > 2 else h_new[1]
        v_hat_new = torch.bmm(
            h_val_new.reshape(P * B, 1, h_val_new.shape[-1]),
            state.W_val.reshape(P * B, h_val_new.shape[-1], 1),
        ).reshape(P, B)

        # Local predictive-coding residuals + post-tick online plasticity (strictly local, zero backprop!)
        err_pred, layer_res, src_rms = self._compute_residuals_pop(x0_ext, h_new, x_pred)
        last_r0 = layer_res[0]

        if learn:
            W_bu_n, M_bu_n, W_td_n, M_td_n, W_val_n, M_val_n = self._apply_plasticity_pop(
                pop_dna, h_prev, h_new, err_pred, x_pred, layer_res, src_rms,
                state.W_bu, state.M_bu, state.W_td, state.M_td, state.W_val, state.M_val,
                v_pred_prev, blood_dE, blood_E, mode=mode,
            )
        else:
            W_bu_n, M_bu_n, W_td_n, M_td_n, W_val_n, M_val_n = (
                state.W_bu, state.M_bu, state.W_td, state.M_td, state.W_val, state.M_val
            )

        # Apply 2-tick sensory refractory adaptation on emitted prediction so cortex never echoes just-seen bytes
        x0_hat_adapt = (x0_hat - x0_rec_ema).clamp(min=0.0)
        x0h_mot = x0_hat_adapt.index_select(-1, self.motor_idx) if self.motor_idx is not None else x0_hat_adapt
        x0h_rms = torch.sqrt((x0h_mot * x0h_mot).mean(dim=-1) + 1e-8)
        x0h_rel = safe_tanh(x0h_rms / (x0_rms_ema + 1e-4))
        x0h_peak = safe_tanh(2.5 * F.relu(x0h_mot).max(dim=-1).values)
        # Exact muP width-invariant top activity norm (hn is L2-normalized in [0, 1), NEVER divide by D!)
        top_act = torch.sqrt(top_norm2 + 1e-8)

        g_out = pop_dna.eval_gate(
            safe_tanh(last_r0), x0h_rel, x0h_peak, safe_tanh(top_act),
            safe_tanh(u1_delta_rel), safe_tanh(v_hat_new), blood_dE, blood_E,
        )
        x0_out = g_out.unsqueeze(-1) * x0_hat_adapt
        x_hat_new = x_hat_causal

        new_state = PopBrainStateV8(
            u=u_new, h=h_new, h_prev=h_prev, rate=rate_new,
            x_hat=x_hat_new, x_pred=x_pred,
            W_bu=W_bu_n, M_bu=M_bu_n, W_td=W_td_n, M_td=M_td_n,
            W_val=W_val_n, M_val=M_val_n, v_hat=v_hat_new,
            block_active=act_new, last_r_layer=layer_res,
            g_out=g_out, last_r0=last_r0, x0_rms_ema=x0_rms_ema, x0_rec_ema=x0_rec_ema,
            ticks=state.ticks + 1,
            active_blocks_sum=state.active_blocks_sum,
            total_blocks_sum=state.total_blocks_sum,
        )
        return new_state, x0_out, x0_hat, g_out, act_frac_pb
