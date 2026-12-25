"""
Iteration 8 (v8) — Pure Darwinian Metabolic Text-World Survival Evolution (`experiments/train_v8_metabolic.py`).

STRICT ZERO-CRUTCH & FITNESS PURITY (verified automatically by tests/test_gate0_v8.py):
  - ZERO Cross-Entropy loss, ZERO supervised target vector inside lifetime, ZERO backprop (`torch.no_grad()`),
    ZERO internal-state peeking (`.u[`, `.h[`), ZERO external write-vs-query flags!
  - Evolves `4 KB` (`4,088 B`, 1,022 f32) Immutable Digital DNA ONLY at compact width `D = 64` (`[256, 64]`)
    on compact `K = 24` mutating text streams (`~80%` `wiki_train` background prose + `~20%` rules & encounters).
  - Immutable Pure Physical Outer Fitness:
      Fitness = cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive
  - Also supports `--mode ce_ablation` (separate script / flag for Stage 2 Next-Token-CE-trained local brain ablation!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

from core.continuous_brain_v8 import ContinuousBrainV8, DigitalDNAv8, PopDNAV8
from data.benchmarks_v7 import DeterministicByteBasisV7
from data.metabolic_text_world_v8 import (
    ACT_BYTES,
    CAT_ENC_POST_MUT,
    CAT_ENC_UNKNOWN,
    CAT_PROSE,
    DEFAULT_PHYSICS_V8,
    MetabolicPhysicsV8,
    MetabolicTextWorldGeneratorV8,
)

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def eval_pop_metabolic_fitness_v8(
    pop_dna: PopDNAV8,
    br: ContinuousBrainV8,
    batch: Dict[str, np.ndarray],
    basis: DeterministicByteBasisV7,
    phys: MetabolicPhysicsV8,
    device: torch.device,
    seed: int,
    mode: str = "full",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Fully GPU-vectorized, strictly `torch.no_grad()` metabolic survival rollout across [P, B].
    ZERO CE term, ZERO internal-state peeking — strictly pure physical energy conservation!
    """
    P = pop_dna.P
    u8_np = batch["u8"]
    B, T = u8_np.shape
    u8_t = torch.from_numpy(u8_np).to(device)                  # [B, T]
    x_all = basis.encode_u8(u8_t)                              # [B, T, 256]
    tgt_t = torch.from_numpy(batch["target_act"]).to(device)   # [B, T]
    cat_t = torch.from_numpy(batch["cat"]).to(device)          # [B, T]

    st = br.init_pop_state(P, B, seed=seed)
    E = torch.full((P, B), phys.E_init, dtype=torch.float32, device=device)
    cum_net_E = torch.zeros((P, B), dtype=torch.float32, device=device)
    repro = torch.zeros((P, B), dtype=torch.float32, device=device)
    ticks_alive = torch.zeros((P, B), dtype=torch.float32, device=device)
    alive = torch.ones((P, B), dtype=torch.bool, device=device)
    dE_prev = torch.zeros((P, B), dtype=torch.float32, device=device)

    # Diagnostic counters (purely external observables, NEVER used in Fitness!)
    known_tot = torch.zeros((P, B), dtype=torch.float32, device=device)
    known_ok = torch.zeros((P, B), dtype=torch.float32, device=device)
    unk_tot = torch.zeros((P, B), dtype=torch.float32, device=device)
    unk_sil = torch.zeros((P, B), dtype=torch.float32, device=device)
    mut_tot = torch.zeros((P, B), dtype=torch.float32, device=device)
    mut_ok = torch.zeros((P, B), dtype=torch.float32, device=device)
    prose_tot = torch.zeros((P, B), dtype=torch.float32, device=device)
    prose_sil = torch.zeros((P, B), dtype=torch.float32, device=device)
    prose_atp = torch.zeros((P, B), dtype=torch.float32, device=device)

    act_idx = torch.tensor([int(b) for b in ACT_BYTES], dtype=torch.long, device=device)
    rg = torch.Generator(device=device).manual_seed(seed + 17)
    for t in range(T):
        if (t & 63) == 0 and t > 0 and not bool(alive.any().item()):
            break
        bd = torch.tanh(dE_prev / 10.0)
        be = (E / phys.E_repro - 0.5).clamp(-1.0, 2.0)
        st, x0_out, _, _, act_frac = br.step_pop(pop_dna, st, x_all[:, t], bd, be, learn=True, mode=mode, rng=rg)

        # Physical 8-effector motor port (exact same action channel interface as Transformer / TTT / DeltaNet!)
        x_mot = x0_out.index_select(-1, act_idx)
        peak_val, ai = x_mot.max(dim=-1)
        pred_b = act_idx[ai]
        spoke = (peak_val >= phys.speak_th) & alive
        tgt_b = tgt_t[:, t].unsqueeze(0)          # [1, B]
        cat_b = cat_t[:, t].unsqueeze(0)          # [1, B]
        is_known = tgt_b >= 0
        is_correct = spoke & is_known & (pred_b == tgt_b)
        is_wrong = spoke & (~is_correct)

        R = torch.where(
            is_correct,
            torch.full_like(E, phys.E_food),
            torch.where(is_wrong, torch.full_like(E, -phys.E_toxin), torch.zeros_like(E)),
        )
        dE = R - phys.C_basal - phys.C_brain_ATP * act_frac - phys.C_speak_ATP * spoke.float()
        dE = torch.where(alive, dE, torch.zeros_like(dE))

        E = E + dE
        cum_net_E = cum_net_E + dE
        ticks_alive = ticks_alive + alive.float()
        dE_prev = dE

        # Exact branchless reproduction & death (zero per-tick GPU-CPU sync stalls!)
        can_rep = alive & (E >= phys.E_repro)
        n_rep = torch.where(
            can_rep,
            torch.floor((E - phys.E_repro) / phys.E_repro_cost) + 1.0,
            torch.zeros_like(E),
        )
        E = E - n_rep * phys.E_repro_cost
        repro = repro + n_rep
        alive = alive & (E > 0.0)

        # External diagnostics (read-only)
        al_f = alive.float()
        is_p = (cat_b == CAT_PROSE)
        prose_tot = prose_tot + (is_p & alive).float()
        prose_sil = prose_sil + (is_p & alive & (~spoke)).float()
        prose_atp = prose_atp + torch.where(is_p & alive, act_frac, torch.zeros_like(act_frac))
        known_tot = known_tot + (is_known & alive).float()
        known_ok = known_ok + is_correct.float()
        is_pm = is_known & (cat_b == CAT_ENC_POST_MUT)
        mut_tot = mut_tot + (is_pm & alive).float()
        mut_ok = mut_ok + (is_correct & is_pm).float()
        is_unk_end = (cat_b == CAT_ENC_UNKNOWN) & (
            (t + 1 == T) or (cat_t[:, min(T - 1, t + 1)].unsqueeze(0) != CAT_ENC_UNKNOWN)
        )
        unk_tot = unk_tot + (is_unk_end & alive).float()
        unk_sil = unk_sil + (is_unk_end & alive & (~spoke)).float()

    # IMMUTABLE PURE PHYSICAL OUTER FITNESS (ZERO CE, ZERO PSYCHOLOGICAL PROXY!)
    fit_pb = cum_net_E + 25.0 * repro + 0.005 * ticks_alive
    fit_p = fit_pb.mean(dim=-1)
    fit_p = torch.where(torch.isfinite(fit_p), fit_p, torch.full_like(fit_p, -500.0))

    bi = int(fit_p.argmax().item())
    stats = {
        "fit_mean": float(fit_p.mean().item()),
        "fit_max": float(fit_p[bi].item()),
        "best_repro": float(repro[bi].mean().item()),
        "best_alive": float(ticks_alive[bi].mean().item()),
        "best_known_acc": float((known_ok[bi].sum() / known_tot[bi].sum().clamp(min=1.0)).item()),
        "best_unk_sil": float((unk_sil[bi].sum() / unk_tot[bi].sum().clamp(min=1.0)).item()),
        "best_mut_acc": float((mut_ok[bi].sum() / mut_tot[bi].sum().clamp(min=1.0)).item()),
        "best_prose_sil": float((prose_sil[bi].sum() / prose_tot[bi].sum().clamp(min=1.0)).item()),
        "best_prose_atp": float((prose_atp[bi].sum() / prose_tot[bi].sum().clamp(min=1.0)).item()),
    }
    return fit_p, stats


@torch.no_grad()
def validate_dna_v8(
    dna: DigitalDNAv8,
    gen_env: MetabolicTextWorldGeneratorV8,
    basis: DeterministicByteBasisV7,
    phys: MetabolicPhysicsV8,
    device: torch.device,
    val_seed: int = 8800,
    D: int = 64,
    T: int = 4096,
    K: int = 8,
    tau_mut: int = 550,
    B: int = 8,
) -> Dict[str, float]:
    # Validate strictly on 100% full harsh ecology at BOTH D=64 (K=6) and zero-retrain D=512 (K=24, B=4)!
    br64 = ContinuousBrainV8([256, 64, 32], 8, device, motor_channels=ACT_BYTES)
    batch64 = gen_env.generate_batch("validation", 6, T, 6, tau_mut, np.random.default_rng(val_seed))
    fit64, st64 = eval_pop_metabolic_fitness_v8(dna.to_pop(), br64, batch64, basis, phys, device, seed=val_seed + 5)

    br512 = ContinuousBrainV8([256, 512, 256], 8, device, motor_channels=ACT_BYTES)
    batch512 = gen_env.generate_batch("validation", 4, T, 24, 650, np.random.default_rng(val_seed + 77))
    fit512, st512 = eval_pop_metabolic_fitness_v8(dna.to_pop(), br512, batch512, basis, phys, device, seed=val_seed + 9)
    f64 = float(fit64[0].item())
    f512 = float(fit512[0].item())
    return {
        "val_fit": 0.35 * f64 + 0.65 * f512,
        "val_fit_d64": f64,
        "val_fit_d256": f512,
        "val_repro": st512["best_repro"],
        "val_repro_d64": st64["best_repro"],
        "val_alive": st512["best_alive"],
        "val_known_acc": st512["best_known_acc"],
        "val_unk_sil": st512["best_unk_sil"],
        "val_mut_acc": st512["best_mut_acc"],
        "val_prose_sil": st512["best_prose_sil"],
        "val_atp_savings": (1.0 - st512["best_prose_atp"]) * 100.0,
    }


def evolve_one_seed_v8(
    seed: int,
    scale: str,
    n_gens: int,
    pop_size: int,
    T_train: int,
    K_train: int,
    tau_mut: int,
    batch_size: int,
    lr_mu: float,
    lr_sigma: float,
    sigma_init: float,
    tag_prefix: str,
    device: torch.device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 8100 + 13)
    gen_env = MetabolicTextWorldGeneratorV8()
    basis = DeterministicByteBasisV7(device)
    phys = DEFAULT_PHYSICS_V8

    dna = DigitalDNAv8(seed=seed, scale=scale).to(device)
    dim_g = dna.num_floats()
    # Start from alive 1/sqrt(hid) fan-in prior (NOT dead zero!) so Gen-0 population explores both speaking & silence!
    mu = dna.to_flat_tensor().detach().clone().to(device)
    sigma = torch.full((dim_g,), float(sigma_init), dtype=torch.float32, device=device)
    vel = torch.zeros(dim_g, dtype=torch.float32, device=device)
    alpha_base = lr_mu * math.sqrt(float(dim_g) / 1022.0)
    max_speed_base = 2.0 * alpha_base
    momentum = 0.90
    half = pop_size // 2

    br64 = ContinuousBrainV8([256, 64, 32], 8, device, motor_channels=ACT_BYTES)
    best_val = -1e9
    best_flat = mu.detach().cpu().numpy().copy()
    history = []

    g_pgpe = torch.Generator(device="cpu").manual_seed(seed * 1009 + 7)
    with torch.no_grad():
        vi0 = validate_dna_v8(dna, gen_env, basis, phys, device, val_seed=8800 + seed)
        best_val = vi0["val_fit"]
        history.append({"gen": 0, **vi0})
        print(
            f"[v8 {scale} s={seed}] gen   0/{n_gens} | val_fit={vi0['val_fit']:+7.1f} repro={vi0['val_repro']:.2f} "
            f"alive={vi0['val_alive']:4.0f}/4096 known={vi0['val_known_acc']*100:4.1f}% mut={vi0['val_mut_acc']*100:4.1f}% "
            f"unk_sil={vi0['val_unk_sil']*100:4.1f}% atp_sav={vi0['val_atp_savings']:4.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

        r_ramp = 0.0
        for gen in range(1, n_gens + 1):
            eps = torch.randn((half, dim_g), generator=g_pgpe, dtype=torch.float32, device="cpu").to(device)
            delta = eps * sigma.unsqueeze(0)
            theta_pop = torch.cat([mu.unsqueeze(0) + delta, mu.unsqueeze(0) - delta], dim=0)
            pop_dna = PopDNAV8.from_flat(theta_pop, scale=scale)

            # Adaptive monotonic ecological ratchet (advances smoothly only when species thrives at current toxin
            # level, zero extinction cliffs! Validation & Test ALWAYS run on 100% full harsh E_toxin=26 ecology!)
            k_cur = int(round(4 + (K_train - 4) * r_ramp))
            t_cur = int(round(1024 + (T_train - 1024) * r_ramp))
            ef_cur = 26.0 + (phys.E_food - 26.0) * r_ramp
            tox_cur = 2.0 * ((phys.E_toxin / 2.0) ** r_ramp)
            atp_cur = 0.05 + (phys.C_brain_ATP - 0.05) * r_ramp
            spk_cur = 0.20 + (phys.C_speak_ATP - 0.20) * r_ramp
            pf_cur = 0.65 + (0.785 - 0.65) * r_ramp
            tm_cur = int(round(220 + (tau_mut - 220) * r_ramp))
            phys_cur = MetabolicPhysicsV8(
                E_init=phys.E_init, E_repro=phys.E_repro, E_repro_cost=phys.E_repro_cost,
                E_food=ef_cur, E_toxin=tox_cur, C_basal=phys.C_basal,
                C_brain_ATP=atp_cur, C_speak_ATP=spk_cur, speak_th=phys.speak_th,
            )
            # High mutation pressure (mut_frac=0.50 every ~240 ticks) ensures L_phi never freezes stale rules!
            batch = gen_env.generate_batch(
                "train", batch_size, t_cur, k_cur, tm_cur, rng, mut_frac=0.50, target_prose_frac=pf_cur
            )
            fits, st_g = eval_pop_metabolic_fitness_v8(pop_dna, br64, batch, basis, phys_cur, device, seed=gen * 37 + seed)
            # Advance ecological ratchet ONLY when the SPECIES median is thriving (never kills a recovering pop!)
            f_med_val = float(fits.median().item())
            f_top25 = float(torch.quantile(fits, 0.75).item())
            if f_med_val > 120.0:
                r_ramp = min(1.0, r_ramp + 0.06)
            elif f_med_val > 0.0:
                r_ramp = min(1.0, r_ramp + 0.03)
            elif f_top25 > 40.0:
                r_ramp = min(1.0, r_ramp + 0.015)

            # Median-centered clipped Z-score weighting (preserves right-tail foraging breakthroughs
            # instead of letting 50 median always-silent genomes outvote foraging superstars!)
            f_med = fits.median()
            f_std = fits.std().clamp(min=1.0)
            u = ((fits - f_med) / f_std).clamp(-1.5, 4.0)
            u_plus, u_minus = u[:half], u[half:]

            g_mu = ((u_plus - u_minus).unsqueeze(-1) * eps).mean(dim=0)
            g_norm = g_mu.norm() + 1e-8
            prog = float(gen - 1) / float(max(1, n_gens - 1))
            cool = 1.0 if prog < 0.65 else 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.65) / 0.35))
            alpha = alpha_base * cool
            max_speed = max_speed_base * cool

            vel = momentum * vel + alpha * (g_mu / g_norm)
            v_norm = vel.norm()
            if v_norm > max_speed:
                vel = vel * (max_speed / (v_norm + 1e-8))
            mu = (mu + vel).clamp(-6.0, 6.0)

            r_pair = 0.5 * (u_plus + u_minus)
            g_sig = (r_pair.unsqueeze(-1) * (eps * eps - 1.0)).mean(dim=0)
            sigma = (sigma * torch.exp((lr_sigma * g_sig).clamp(-0.15, 0.15))).clamp(0.04, 0.55)

            # Track best PGPE center `mu` ONLY (never noisy single-stream outliers!) on full harsh validation
            if gen == 1 or gen % 15 == 0 or gen == n_gens:
                dna.load_flat_numpy(mu.detach().cpu().numpy())
                vi = validate_dna_v8(dna, gen_env, basis, phys, device, val_seed=8800 + seed)
                if vi["val_fit"] > best_val:
                    best_val = vi["val_fit"]
                    best_flat = mu.detach().cpu().numpy().copy()
                history.append({"gen": gen, "r_ramp": r_ramp, "sigma_mean": float(sigma.mean().item()), **st_g, **vi})
                print(
                    f"[v8 {scale} s={seed}] gen {gen:3d}/{n_gens} (ramp={r_ramp:.2f},tox={tox_cur:4.1f}) "
                    f"pop={st_g['fit_mean']:+6.1f}/{st_g['fit_max']:+6.1f} (b_rep={st_g['best_repro']:.1f},b_kn={st_g['best_known_acc']*100:4.0f}%,b_mut={st_g['best_mut_acc']*100:3.0f}%) | "
                    f"VAL(64/512)={vi['val_fit_d64']:+6.1f}/{vi['val_fit_d256']:+6.1f} bestV={best_val:+6.1f} rep={vi['val_repro']:.2f} alive={vi['val_alive']:4.0f} "
                    f"kn={vi['val_known_acc']*100:4.1f}% mut={vi['val_mut_acc']*100:4.1f}% "
                    f"unkS={vi['val_unk_sil']*100:4.1f}% prS={vi['val_prose_sil']*100:4.1f}% atpS={vi['val_atp_savings']:4.1f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    dna.load_flat_numpy(best_flat)
    tag = f"{tag_prefix}v8_{scale}_metabolic_seed{seed}"
    bin_path = CKPT_DIR / f"{tag}.bin"
    n_bytes = dna.save_bin(bin_path)
    return {
        "seed": seed, "scale": scale, "n_gens": n_gens, "pop_size": pop_size,
        "T_train": T_train, "K_train": K_train, "tau_mut": tau_mut,
        "bin_path": str(bin_path), "dna_bytes": n_bytes,
        "best_val_fit": best_val, "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=str, default="4kb", choices=["2kb", "4kb"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=140)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--T-train", type=int, default=1536)
    ap.add_argument("--K-train", type=int, default=8)
    ap.add_argument("--tau-mut", type=int, default=260)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr-mu", type=float, default=0.14)
    ap.add_argument("--lr-sigma", type=float, default=0.25)
    ap.add_argument("--sigma-init", type=float, default=0.18)
    ap.add_argument("--tag-prefix", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for sd in args.seeds:
        info = evolve_one_seed_v8(
            seed=sd, scale=args.scale, n_gens=args.gens, pop_size=args.pop,
            T_train=args.T_train, K_train=args.K_train, tau_mut=args.tau_mut,
            batch_size=args.batch, lr_mu=args.lr_mu, lr_sigma=args.lr_sigma,
            sigma_init=args.sigma_init, tag_prefix=args.tag_prefix, device=device,
        )
        (RES_DIR / f"{args.tag_prefix}v8_{args.scale}_train_seed{sd}.json").write_text(json.dumps(info, indent=2))
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"[PASS] v8 evolution complete. Peak GPU VRAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
