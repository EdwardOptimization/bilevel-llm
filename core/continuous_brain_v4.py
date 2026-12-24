"""
Iteration 4 (v4) — First-Principles Zero-Softmax, Zero-NLMS, Zero-Crutch Pure Continuous Bilevel Brain.

Removes the last two Bitter-Lesson crutches from v3 while keeping immutable Digital DNA at ~2.03 KB:
  1. Learned Apical Gain `ap_gain = 2.0 * safe_tanh(od[..., 4])` inside `C_drive` (ZERO hardcoded `* 1.4`!):
       un_raw = (1 - leak) * u + beta_in * (bu + ap_gain * td * bu + bu_pres * drive_res) + eps_n
       u_next = 3.5 * tanh(un_raw / 3.5)
     `C_drive` already observes `(u, bu, td, td*bu, rate, sigma, c_depth, c_time, 1)`, so it learns
     purely from outer meta-gradients to apply strong apical binding at sensory cortex when `sigma == 0`
     and relax apical override during `sigma > 0` iterative diffusion settling or deep plateau holding!
  2. Pure Linear Cortical Depth Coordinate `c_depth = (l - 1) / (n_layers - 2)` (ZERO hardcoded `** 0.20`!):
     `L=2 -> [0]`, `L=3 -> [0, 1]`, `L=4 -> [0, 0.5, 1]`, `L=6 -> [0, 0.25, 0.5, 0.75, 1]`,
     `L=8 -> [0, 1/6, ..., 1]`. Trained strictly on compact `L in {3, 4}` at `D = 64`, then blindly
     zero-retrain extrapolated to unseen `L = 2, 6, 8` and `D = 128..1024`!
  3. Layer-Local Predictive-Coding Surprise `r_prev` fed into `C_gate` (`9 -> 10 -> 2`, bias-free):
     Stores `last_r_layer` (already computed in `_compute_residuals`) in `BrainStateV4` and feeds
     `r_prev = tanh(last_r_layer[l - 1])` into layer `l`'s conductance gate `C_gate`. Gives `C_gate`
     pure local predictive-coding surprise to detect continuous prose topic shifts with ZERO silence tokens!

Immutable Digital DNA v4 = 519 float32 = 2,076 bytes (2.03 KB):
  - C_gate  (9 -> 10 -> 2, bias-free): 110 floats (440 B)
  - C_drive (9 -> 12 -> 5):            173 floats (692 B)
  - L_phi   (8 -> 16 -> 3):            179 floats (716 B)
  - G_omega (6 ->  8 -> 1):             57 floats (228 B)

STRICTLY ZERO Softmax, ZERO token IDs, ZERO embeddings, ZERO NLMS crutches, ZERO hardcoded apical
constants or depth exponents, STRICTLY torch.no_grad() at deployment.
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
# 1. Immutable Digital DNA v4 (519 float32 = 2,076 bytes = 2.03 KB)
# ============================================================================
class DigitalDNAv4(nn.Module):
    """
    Universal Immutable Digital DNA v4:
      - C_gate  (9 -> 10 -> 2, bias-free): 9*10 + 10*2     = 110 floats (440 B)
      - C_drive (9 -> 12 -> 5):            9*12 + 12*5 + 5 = 173 floats (692 B)
      - L_phi   (8 -> 16 -> 3):            8*16 + 16*3 + 3 = 179 floats (716 B)
      - G_omega (6 ->  8 -> 1):            6*8  +  8*1 + 1 =  57 floats (228 B)
    Total = 519 float32 = 2,076 bytes (2.03 KB).
    """

    CG_IN, CG_HID, CG_OUT = 9, 10, 2
    CD_IN, CD_HID, CD_OUT = 9, 12, 5
    L_IN, L_HID, L_OUT = 8, 16, 3
    G_IN, G_HID, G_OUT = 6, 8, 1

    def __init__(self, seed: int = 101):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)

        # C_gate: macroscopic conductance compartment -> (leak, beta_in)
        # Inputs: [c_depth, 1-c_depth, u_rms, bu_pres, 1-bu_pres, r_prev, c_time, rate, sigma]
        self.cg_w1 = nn.Parameter(torch.randn(self.CG_HID, self.CG_IN, generator=gen) * 0.95)
        self.cg_w2 = nn.Parameter(torch.randn(self.CG_OUT, self.CG_HID, generator=gen) * 0.35)

        # C_drive: dendritic drive, apical gain & competition compartment
        # Inputs: [u, bu, td, td*bu, rate, sigma, c_depth, c_time, 1]
        # Outputs: (drive_res, rel_th, flr_th, noise_amp, ap_gain)
        self.cd_w1 = nn.Parameter(torch.randn(self.CD_HID, self.CD_IN, generator=gen) * 0.35)
        self.cd_w2 = nn.Parameter(torch.randn(self.CD_OUT, self.CD_HID, generator=gen) * 0.20)
        self.cd_b2 = nn.Parameter(torch.tensor([0.0, 0.5, -0.5, -0.5, 0.0], dtype=torch.float32))

        # L_phi: [x_pre, err_unit, yp_unit, w_unit, m, r_layer, pre_energy, 1] -> (hebb_gain, decay_logit, dm_logit)
        self.l_w1 = nn.Parameter(torch.randn(self.L_HID, self.L_IN, generator=gen) * 0.25)
        self.l_w2 = nn.Parameter(torch.randn(self.L_OUT, self.L_HID, generator=gen) * 0.15)
        self.l_b2 = nn.Parameter(torch.tensor([0.45, -1.0, 0.4], dtype=torch.float32))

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
        u_rms: torch.Tensor,
        bu_pres: torch.Tensor,
        r_prev: torch.Tensor,
        c_depth: torch.Tensor,
        c_time: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        ones = torch.ones_like(u)
        xg = torch.stack(
            [c_depth, 1.0 - c_depth, u_rms, bu_pres, 1.0 - bu_pres, r_prev, c_time, rate, sigma],
            dim=-1,
        )  # [B, D, 9]
        og = F.linear(F.silu(F.linear(xg, self.cg_w1)), self.cg_w2)
        leak = safe_sigmoid(og[..., 0])
        beta_in = safe_sigmoid(og[..., 1])

        apical = td * bu
        xd = torch.stack([u, bu, td, apical, rate, sigma, c_depth, c_time, ones], dim=-1)  # [B, D, 9]
        od = F.linear(F.silu(F.linear(xd, self.cd_w1)), self.cd_w2, self.cd_b2)
        drive_res = od[..., 0]
        rel_th = 0.90 * safe_sigmoid(od[..., 1])
        floor_th = 0.15 * relu_tanh(od[..., 2])
        noise_amp = relu_tanh(od[..., 3])
        ap_gain = 2.0 * safe_tanh(od[..., 4])
        return leak, beta_in, drive_res, rel_th, floor_th, noise_amp, ap_gain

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
        Universal Local 3-Factor Synaptic Cell L_phi (ZERO NLMS crutch, dimensionless inputs!).
        Enforces ONLY physical conservation laws:
          1. Exact locality:    x_pre == 0 => dw == 0, dm == 0
          2. Exact equilibrium: err_unit == 0 => Hebbian term == 0
          3. Zero forced leak:  decay = relu_tanh(o1) >= 0 (exact 0 when o1 <= 0)
        """
        m_in = torch.zeros_like(m) if ablate_m else m
        ones = torch.ones_like(w_unit)
        x = torch.stack([x_pre, err_unit, yp_unit, w_unit, m_in, r_layer, pre_energy, ones], dim=-1)
        h = F.silu(F.linear(x, self.l_w1))
        o = F.linear(h, self.l_w2, self.l_b2)

        pre_g = safe_tanh(x_pre.abs())
        hebb = safe_tanh(err_unit) * (2.0 * safe_tanh(o[..., 0]))
        decay = relu_tanh(o[..., 1])
        dw_unit = pre_g * (hebb - decay * w_unit)
        if ablate_m:
            dm = torch.zeros_like(m)
        else:
            dm = pre_g * safe_tanh(o[..., 2])
        return dw_unit, dm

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
# 2. Persistent Continuous Brain State v4 (adds layer-local `last_r_layer`)
# ============================================================================
@dataclass
class BrainStateV4:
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
    ticks: int = 0
    active_blocks_sum: int = 0
    total_blocks_sum: int = 0

    def detach(self) -> "BrainStateV4":
        return BrainStateV4(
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
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def clone(self) -> "BrainStateV4":
        return BrainStateV4(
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
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )

    def wipe_activations(self) -> "BrainStateV4":
        return BrainStateV4(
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
            ticks=self.ticks,
            active_blocks_sum=self.active_blocks_sum,
            total_blocks_sum=self.total_blocks_sum,
        )


# ============================================================================
# 3. ContinuousBrainV4: Zero-Crutch Learned Apical Gain + Pure Linear Depth
# ============================================================================
class ContinuousBrainV4:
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
            # Pure linear cortical hierarchy depth coordinate (zero hand-tuned exponents!):
            # L=2 -> [0], L=3 -> [0, 1], L=4 -> [0, 0.5, 1], L=6 -> [0, 0.25..1], L=8 -> [0, 1/6..1]
            cd = float(l - 1) / float(self.n_layers - 2) if (self.n_layers > 2 and l >= 1) else 0.0
            self._c_depth.append(torch.full((1, D), cd, dtype=torch.float32, device=self.device))
            if D > 1:
                ct = torch.linspace(0.0, 1.0, D, dtype=torch.float32, device=self.device).unsqueeze(0)
            else:
                ct = torch.full((1, 1), 0.5, dtype=torch.float32, device=self.device)
            self._c_time.append(ct)

    def init_state(self, batch_size: int, seed: int = 0) -> BrainStateV4:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 94001)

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
            if l == 0:
                W_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))
            else:
                raw_td = torch.randn(batch_size, D_hi, D_lo, generator=gen, dtype=torch.float32)
                raw_td = raw_td / torch.sqrt((raw_td * raw_td).sum(dim=-1, keepdim=True) + 1e-8)
                W_td.append(raw_td.to(self.device))
            M_td.append(torch.zeros(batch_size, D_hi, D_lo, dtype=torch.float32, device=self.device))

        return BrainStateV4(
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
        """Returns (err_pred, layer_res, src_rms) where src_rms is purely physical coordinate RMS."""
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
        dna: DigitalDNAv4,
        x0_bu: torch.Tensor,
        u_in: List[torch.Tensor],
        h_in: List[torch.Tensor],
        rate_in: List[torch.Tensor],
        x_pred: List[torch.Tensor],
        W_bu: List[torch.Tensor],
        block_used: List[torch.Tensor],
        last_r_layer: List[torch.Tensor],
        g_out_prev: torch.Tensor,
        sigma_vec: torch.Tensor,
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
    ]:
        B_sz = x0_bu.shape[0]
        free_factor = (1.0 - g_out_prev).unsqueeze(-1)
        sens_pres = safe_tanh(torch.sqrt((x0_bu * x0_bu).sum(dim=-1, keepdim=True) + 1e-6) * 2.0)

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

            if (l + 1 < self.n_layers) and (not disable_td):
                td_raw = x_pred[l]
                td_raw = td_raw - td_raw.mean(dim=-1, keepdim=True)
                td_rms = torch.sqrt((td_raw * td_raw).mean(dim=-1, keepdim=True) + 1e-4)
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
            bu_rms_val = torch.sqrt((bu_raw * bu_raw).mean(dim=-1, keepdim=True) + 1e-4)
            bu = bu_raw / bu_rms_val

            u_rms_val = torch.sqrt((u_in[l] * u_in[l]).mean(dim=-1, keepdim=True) + 1e-6)
            u_rms_exp = u_rms_val.expand(B_sz, D)
            loc_pres = safe_tanh(torch.sqrt((src_lo * src_lo).sum(dim=-1, keepdim=True) + 1e-6) * 2.0)
            bu_pres_val = loc_pres * sens_pres
            bu_pres_exp = bu_pres_val.expand(B_sz, D)

            # Layer-local predictive-coding surprise from the immediately lower layer
            r_prev_exp = safe_tanh(last_r_layer[l - 1]).unsqueeze(-1).expand(B_sz, D)

            c_depth = self._c_depth[l].expand(B_sz, D)
            c_time = self._c_time[l].expand(B_sz, D)
            sigma_exp = sigma_vec.unsqueeze(-1).expand(B_sz, D)
            # Smooth dimensionless settling-noise presence in [0, 1) (exact symmetry with bu_pres!)
            sigma_pres = safe_tanh(sigma_exp * 20.0)

            leak, beta_in, drive_res, rel_th, flr_th, namp, ap_gain = dna.eval_neuron(
                u_in[l],
                bu,
                td,
                rate_in[l],
                sigma_pres,
                u_rms_exp,
                bu_pres_exp,
                r_prev_exp,
                c_depth,
                c_time,
            )

            if (sigma_vec > 0.0).any():
                if rng is not None:
                    eps = torch.randn((B_sz, D), generator=rng, dtype=torch.float32, device="cpu").to(self.device)
                else:
                    eps = torch.randn((B_sz, D), dtype=torch.float32, device=self.device)
                eps_n = free_factor * sigma_exp * namp * eps
            else:
                eps_n = 0.0

            # 100% learned apical gain (ZERO hardcoded apical weight!) + smooth biophysical ceiling
            un_raw = (1.0 - leak) * u_in[l] + beta_in * (bu + ap_gain * td * bu + bu_pres_val * drive_res) + eps_n
            un = 3.5 * torch.tanh(un_raw / 3.5)
            if used_mask_unit is not None:
                un = un * used_mask_unit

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
            inv_blk = torch.where(
                blk_h2 > 0.0,
                1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8)),
                torch.zeros_like(blk_h2),
            )
            hn_blk = h_raw_blk * inv_blk
            hn_flat = hn_blk.view(B_sz, NB * BS)[:, :D]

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
        dna: DigitalDNAv4,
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
        delta_lr: float = 0.10,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        100% Bitter-Lesson Dimension-Invariant Local Plasticity (ZERO NLMS `||h||^2` crutch!).
        Converts sensory errors/weights into dimensionless O(1) units via `src_rms` (pure
        dimensional analysis so D_0 = 8 bytes and D_0 = 64 concepts share identical physics!).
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
            inv_ep = 1.0 / torch.sqrt(ep_n2 + 1e-2)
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
                dw_td_u, dm_td = dna.eval_synapse(
                    hp_exp, ep_td_u, xp_td_u, w_td_u, M_td[l], rl_exp, hp_en_exp, ablate_m=ablate_m
                )
                dw_bu, dm_bu = dna.eval_synapse(
                    hc_exp, ep_bu_u, xp_bu_u, W_bu[l], M_bu[l], rl_exp, hc_en_exp, ablate_m=ablate_m
                )
                w_td_n = (W_td[l] + rms_l * dw_td_u).clamp(-3.5, 3.5)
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
        dna: DigitalDNAv4,
        state: BrainStateV4,
        x0_ext: torch.Tensor,
        ext_mask: Optional[torch.Tensor] = None,
        sigma: float = 0.0,
        learn: bool = True,
        denoise_learn: bool = False,
        mode: str = "full",
        delta_lr: float = 0.10,
        disable_td: bool = False,
        eval_frozen: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[BrainStateV4, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            last_r_layer=state.last_r_layer,
            g_out_prev=state.g_out,
            sigma_vec=sigma_vec,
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
                    last_r_layer=state.last_r_layer,
                    g_out_prev=state.g_out,
                    sigma_vec=sig_d,
                    eval_frozen=False,
                    disable_td=disable_td,
                    rng=rng,
                )
                x_pred_d = self._project_topdown(h_d, W_td_n)
                err_d, res_d, rms_d = self._compute_residuals(x0_ext, ext_mask, h_d, x_pred_d)
                W_bu_n, M_bu_n, W_td_n, M_td_n, used_n = self._apply_plasticity(
                    dna=dna,
                    h_td_src=h_d,
                    h_bu_src=h_d,
                    err_pred=err_d,
                    x_pred=x_pred_d,
                    layer_res=res_d,
                    src_rms=rms_d,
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

        x0h_rms = torch.sqrt((x_hat_new[0] * x_hat_new[0]).mean(dim=-1) + 1e-8)
        top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + 1e-8)
        top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 1e-6) + 1e-8)
        sigma_gate = torch.tanh(sigma_vec * 40.0)
        g_out = dna.eval_gate(last_r0, x0h_rms, top_rms, top_rdelt, sigma_gate)

        x0_out = g_out.unsqueeze(-1) * x_hat_new[0]

        act_cnt = sum(int(act_new[l].sum().item()) for l in range(1, self.n_layers))
        tot_cnt = sum(B_sz * self.n_blocks[l] for l in range(1, self.n_layers))

        new_state = BrainStateV4(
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
            ticks=state.ticks + 1,
            active_blocks_sum=state.active_blocks_sum + act_cnt,
            total_blocks_sum=state.total_blocks_sum + tot_cnt,
        )
        return new_state, x0_out, x_hat_new[0], g_out, soft_act_frac

    def settle_and_emit(
        self,
        dna: DigitalDNAv4,
        state: BrainStateV4,
        K_denoise: int = 1,
        sigma_max: float = 0.35,
        sensory_rms: Optional[float] = None,
        persistent_settle: bool = True,
        disable_td: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], BrainStateV4]:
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
            sig_k = sigma_max * (1.0 - float(k - 1) / float(K_denoise)) if k < K_denoise else 0.0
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
