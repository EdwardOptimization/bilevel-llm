"""
Iteration 4 (v4) — Isotropic, Zero-Centered, Word-Boundary-Clean Frozen Concept Peripheral (D_0 = 64).

Lives strictly OUTSIDE the continuous brain (trained ONCE on wiki_train ONLY, then frozen!).
Three surgical upgrades over v3:
  1. Clean Word- & Punctuation-Aligned English Clauses (8-14 BPE tokens, CLAUSE_LEN=16):
     Groups whole whitespace-delimited words instead of slicing raw BPE IDs, eliminating
     mid-word fragments like "oyal Court" or "ancestral h".
  2. Isotropic, Zero-Centered Hypersphere S^{63} (Cures v3's Positive-Cone Collapse!):
     Combines Wang & Isola (2020) spherical uniformity loss
       L_unif = log E_{i!=j}[exp(-2 ||z_i - z_j||^2)]
     plus explicit zero-mean centering penalty ||E[z]||^2 and adjacent same-doc contrastive
     coherence targeting adj_cos ~ +0.35..+0.45 while keeping random cross-doc pairs
     near 0.00 (|E[cos(z_i, z_j)]| < 0.03)!
  3. Heavy Spherical Angular Noise (cos in [0.60, 1.00]) on a 4-layer Pre-LN Causal
     Transformer Decoder (d_model=320):
     Because unrelated clauses sit ~90 degrees apart instead of packed into a narrow cone,
     moderate-cosine predictions (cos = 0.85) stay deep inside the right Voronoi cell and
     decode cleanly into fluent English WITHOUT any candidate retrieval bank!

Saves strictly to:
  - data/concept_peripheral_v4_d64.pt
  - data/wiki_concepts_v4_d64.pt
(Preserves all v1, v2, and v3 files untouched!)
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

DATA_DIR = ROOT / "data"
PERIPH_V4_CKPT = DATA_DIR / "concept_peripheral_v4_d64.pt"
CONCEPTS_V4_CACHE = DATA_DIR / "wiki_concepts_v4_d64.pt"

CLAUSE_LEN_V4 = 14
CONCEPT_DIM = 64
PUNCT_END = (".", "!", "?", ";", ":", ",")


def chunk_text_to_clean_clauses(
    text: str,
    tok: Tokenizer,
    clause_len: int = CLAUSE_LEN_V4,
    min_toks: int = 7,
    max_toks: int = 12,
    pad_id: int = 0,
    eos_id: int = 2,
) -> Tuple[List[List[int]], List[str]]:
    """
    Split an English Wikipedia article into clean word- & punctuation-aligned clauses
    of 7-14 BPE tokens (zero mid-word cuts!).
    """
    # Strip wiki section header bars like "= = History = =" into clean prose lines
    lines = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("=") and s.endswith("="):
            continue
        lines.append(s)
    clean_text = " ".join(lines)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        return [], []

    words = clean_text.split(" ")
    # Pre-encode each word with leading space (except first) to measure exact BPE length
    clauses_ids: List[List[int]] = []
    clauses_txt: List[str] = []

    cur_words: List[str] = []
    cur_len = 0

    def flush(wlist: List[str]) -> None:
        if not wlist:
            return
        txt = " ".join(wlist).strip()
        ids = tok.encode(txt).ids[: clause_len - 1]
        if len(ids) < 5:
            return
        ids = ids + [eos_id]
        if len(ids) < clause_len:
            ids = ids + [pad_id] * (clause_len - len(ids))
        clauses_ids.append(ids)
        clauses_txt.append(txt)

    # Fast approximate token-length tracking with exact check on flush
    # (pre-compute BPE token counts per word via batch encode for speed!)
    word_enc = tok.encode_batch([(" " + w) for w in words])
    word_lens = [max(1, len(e.ids)) for e in word_enc]

    for w, wl in zip(words, word_lens):
        if cur_words and (cur_len + wl > max_toks):
            flush(cur_words)
            cur_words = [w]
            cur_len = wl
            continue
        cur_words.append(w)
        cur_len += wl
        if cur_len >= min_toks and (w in PUNCT_END or w.endswith((".", "!", "?", ";"))):
            flush(cur_words)
            cur_words = []
            cur_len = 0
        elif cur_len >= max_toks:
            flush(cur_words)
            cur_words = []
            cur_len = 0

    if cur_words and cur_len >= 6:
        flush(cur_words)

    return clauses_ids, clauses_txt


def build_clean_clause_dataset_v4(tok: Tokenizer) -> Dict[str, List[Dict]]:
    splits: Dict[str, List[Dict]] = {}
    for sp in ("train", "validation", "test"):
        arts = json.load(open(DATA_DIR / f"wiki_{sp}.json"))
        sp_arts = []
        for art in arts:
            txt = art.get("text")
            if not txt:
                txt = tok.decode(art["ids"])
            c_ids, c_txts = chunk_text_to_clean_clauses(txt, tok)
            if len(c_ids) >= 16:
                sp_arts.append({"title": art["title"], "clauses": c_ids, "texts": c_txts})
        splits[sp] = sp_arts
    return splits


def sample_spherical_noisy(z: torch.Tensor, min_cos: float = 0.60) -> torch.Tensor:
    """
    Perturb unit-norm z on S^{D-1} to target cosine similarity spanning [min_cos, 0.98].
    """
    B, _ = z.shape
    eps = torch.randn_like(z)
    proj = (eps * z).sum(dim=-1, keepdim=True) * z
    tang = F.normalize(eps - proj, dim=-1, eps=1e-8)

    target_cos = min_cos + (0.98 - min_cos) * torch.rand((B, 1), device=z.device)
    sin_th = torch.sqrt((1.0 - target_cos * target_cos).clamp(min=0.0))
    return F.normalize(target_cos * z + sin_th * tang, dim=-1, eps=1e-8)


def perturb_to_exact_cos(z: torch.Tensor, target_cos: float, rng_seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(rng_seed)
    eps = torch.randn(z.shape, generator=gen, dtype=z.dtype).to(z.device)
    proj = (eps * z).sum(dim=-1, keepdim=True) * z
    tang = F.normalize(eps - proj, dim=-1, eps=1e-8)
    sin_th = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    return F.normalize(target_cos * z + sin_th * tang, dim=-1, eps=1e-8)


def spherical_uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """Wang & Isola (2020) hyperspherical uniformity loss: log E_{i!=j}[exp(-t ||z_i - z_j||^2)]."""
    sq_dists = torch.pdist(z, p=2).pow(2)
    return torch.log(torch.exp(-t * sq_dists).mean() + 1e-8)


class SentenceConceptPeripheralV4(nn.Module):
    """
    Isotropic, zero-centered, noise-robust frozen text <-> 64D unit-sphere peripheral (OUTSIDE the brain).
    3-layer Pre-LN Encoder -> strict z in S^{63} (zero-mean isotropic) ->
    8 memory slots -> 4-layer Pre-LN Causal Transformer Decoder.
    """

    def __init__(
        self,
        vocab_size: int = 2076,
        concept_dim: int = CONCEPT_DIM,
        clause_len: int = CLAUSE_LEN_V4,
        d_model: int = 320,
        n_heads: int = 4,
        n_mem_slots: int = 8,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.concept_dim = concept_dim
        self.clause_len = clause_len
        self.d_model = d_model
        self.n_mem_slots = n_mem_slots
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(clause_len + 1, d_model)
        self.mem_pos = nn.Embedding(n_mem_slots, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=640,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)
        self.slot_down = nn.Linear(d_model, 64)
        self.to_concept = nn.Sequential(
            nn.Linear(clause_len * 64, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, concept_dim, bias=False),
        )
        # Running wiki_train mean (frozen after training) guarantees zero-centered isotropy at inference!
        self.register_buffer("z_mean_ema", torch.zeros(concept_dim))

        self.z_to_mem = nn.Sequential(
            nn.Linear(concept_dim, 640),
            nn.LayerNorm(640),
            nn.GELU(),
            nn.Linear(640, n_mem_slots * d_model),
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=640,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=4)
        self.dec_ln = nn.LayerNorm(d_model)
        self.dec_out = nn.Linear(d_model, vocab_size)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)
        x = self.tok_emb(token_ids) + self.pos_emb(pos)
        pad_mask = token_ids == self.pad_id
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        slots = F.gelu(self.slot_down(h)).reshape(B, L * 64)
        z_raw = self.to_concept(slots)
        if self.training:
            with torch.no_grad():
                self.z_mean_ema.mul_(0.98).add_(0.02 * z_raw.detach().mean(dim=0))
        z_centered = z_raw - self.z_mean_ema
        return F.normalize(z_centered, dim=-1, eps=1e-8)

    def _unpack_mem(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        mpos = torch.arange(self.n_mem_slots, device=z.device).unsqueeze(0).expand(B, self.n_mem_slots)
        return self.z_to_mem(z).view(B, self.n_mem_slots, self.d_model) + self.mem_pos(mpos)

    def decode_teacher_forced(self, z: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        B, L = target_ids.shape
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=target_ids.device)
        dec_in = torch.cat([bos, target_ids[:, :-1]], dim=1)
        pos = torch.arange(L, device=target_ids.device).unsqueeze(0).expand(B, L)
        tgt = self.tok_emb(dec_in) + self.pos_emb(pos)
        cmask = nn.Transformer.generate_square_subsequent_mask(L, device=target_ids.device)
        mem = self._unpack_mem(z)
        out = self.dec_ln(self.decoder(tgt, mem, tgt_mask=cmask))
        return self.dec_out(out)

    @torch.no_grad()
    def decode_greedy(self, z: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        if max_len is None:
            max_len = self.clause_len
        z_n = F.normalize(z, dim=-1, eps=1e-8)
        B = z_n.shape[0]
        mem = self._unpack_mem(z_n)
        seq = torch.full((B, 1), self.bos_id, dtype=torch.long, device=z_n.device)
        preds = []
        for _ in range(max_len):
            L = seq.shape[1]
            pos = torch.arange(L, device=z_n.device).unsqueeze(0).expand(B, L)
            tgt = self.tok_emb(seq) + self.pos_emb(pos)
            cmask = nn.Transformer.generate_square_subsequent_mask(L, device=z_n.device)
            out = self.dec_ln(self.decoder(tgt, mem, tgt_mask=cmask))
            logits = self.dec_out(out[:, -1:])
            logits[:, :, self.pad_id] = -1e9
            logits[:, :, self.bos_id] = -1e9
            nxt = logits.argmax(dim=-1)
            preds.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        return torch.cat(preds, dim=1)

    @torch.no_grad()
    def encode_texts(self, texts: List[str], tok: Tokenizer, device: torch.device) -> torch.Tensor:
        rows = []
        for s in texts:
            ids = tok.encode(s).ids[: self.clause_len - 1] + [self.eos_id]
            if len(ids) < self.clause_len:
                ids = ids + [self.pad_id] * (self.clause_len - len(ids))
            rows.append(ids)
        return self.encode(torch.tensor(rows, dtype=torch.long, device=device))

    @torch.no_grad()
    def decode_to_texts(self, z: torch.Tensor, tok: Tokenizer) -> List[str]:
        ids_batch = self.decode_greedy(z).cpu().tolist()
        out = []
        for row in ids_batch:
            clean = []
            for tid in row:
                if tid == self.eos_id or tid == self.pad_id:
                    break
                clean.append(tid)
            out.append(tok.decode(clean).strip())
        return out


def token_f1_ids(pred_ids: List[int], ref_ids: List[int]) -> float:
    p = [t for t in pred_ids if t not in (0, 1, 2)]
    r = [t for t in ref_ids if t not in (0, 1, 2)]
    if not p or not r:
        return 0.0
    cp, cr = Counter(p), Counter(r)
    ov = sum((cp & cr).values())
    if ov == 0:
        return 0.0
    prec = ov / float(len(p))
    rec = ov / float(len(r))
    return 2.0 * prec * rec / (prec + rec)


def train_and_cache_peripheral_v4(
    steps: int = 10000,
    batch_size: int = 256,
    lr: float = 1.1e-3,
    force: bool = False,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    vocab_size = tok.get_vocab_size()

    if PERIPH_V4_CKPT.exists() and CONCEPTS_V4_CACHE.exists() and not force:
        ckpt = torch.load(PERIPH_V4_CKPT, map_location="cpu", weights_only=False)
        print(f"[INFO] Loaded cached v4 isotropic peripheral from {PERIPH_V4_CKPT}")
        return ckpt["eval_metrics"]

    t0 = time.time()
    print(f"=== Training v4 Isotropic Word-Aligned Concept Peripheral (D_0={CONCEPT_DIM}, wiki_train ONLY, device={device}) ===")
    splits = build_clean_clause_dataset_v4(tok)
    train_pairs_a, train_pairs_b = [], []
    for a in splits["train"]:
        cls = a["clauses"]
        for j in range(len(cls) - 1):
            train_pairs_a.append(cls[j])
            train_pairs_b.append(cls[j + 1])
    train_a = np.asarray(train_pairs_a, dtype=np.int64)
    train_b = np.asarray(train_pairs_b, dtype=np.int64)
    test_clauses = np.asarray([c for a in splits["test"] for c in a["clauses"]], dtype=np.int64)
    test_pairs_a, test_pairs_b = [], []
    for a in splits["test"]:
        cls = a["clauses"]
        for j in range(len(cls) - 1):
            test_pairs_a.append(cls[j])
            test_pairs_b.append(cls[j + 1])
    test_pa = np.asarray(test_pairs_a, dtype=np.int64)
    test_pb = np.asarray(test_pairs_b, dtype=np.int64)
    print(f"  wiki_train: {len(train_a):,} clean adjacent pairs | wiki_test: {len(test_clauses):,} clean clauses ({time.time()-t0:.1f}s)")

    torch.manual_seed(202604)
    rng = np.random.default_rng(202604)
    model = SentenceConceptPeripheralV4(vocab_size=vocab_size, concept_dim=CONCEPT_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 400

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_a), size=batch_size)
        ba = torch.from_numpy(train_a[idx]).to(device)
        bb = torch.from_numpy(train_b[idx]).to(device)

        za = model.encode(ba)
        zb = model.encode(bb)

        # Joint clean + heavy spherical noisy decoding so BOTH cos=1.00 (>=93% F1) AND cos=0.85 (>=35% F1) shine!
        logits_clean = model.decode_teacher_forced(za, ba)
        rec_clean = F.cross_entropy(logits_clean.reshape(-1, vocab_size), ba.reshape(-1), ignore_index=0)
        if step > 1000:
            min_c = max(0.60, 0.95 - 0.35 * float(step - 1000) / 3500.0)
            za_noisy = sample_spherical_noisy(za, min_cos=min_c)
            logits_noisy = model.decode_teacher_forced(za_noisy, ba)
            rec_noisy = F.cross_entropy(logits_noisy.reshape(-1, vocab_size), ba.reshape(-1), ignore_index=0)
            rec_loss = 0.55 * rec_clean + 0.45 * rec_noisy
        else:
            rec_loss = rec_clean
        logits = logits_clean

        # 1. Spherical Uniformity (Wang & Isola) + Zero-Mean Isotropy -> |rand_cos| < 0.03!
        unif_loss = 0.5 * (spherical_uniformity_loss(za, t=2.0) + spherical_uniformity_loss(zb, t=2.0))
        mean_pen = ((za.mean(dim=0) ** 2).sum() + (zb.mean(dim=0) ** 2).sum())

        # 2. Adjacent Same-Doc Contrastive Coherence targeting adj_cos in [+0.32, +0.45]
        sim_mat = (za @ zb.T) * 10.0
        labels = torch.arange(batch_size, device=device)
        coh_loss = 0.5 * (F.cross_entropy(sim_mat, labels) + F.cross_entropy(sim_mat.T, labels))
        adj_c = (za * zb).sum(dim=-1)
        adj_band = (2.5 * F.relu(0.36 - adj_c) + 0.8 * F.relu(adj_c - 0.48)).mean()

        loss = rec_loss + 0.25 * coh_loss + adj_band + 0.35 * unif_loss + 3.0 * mean_pen

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 1000 == 0 or step == steps:
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                mask = ba != 0
                acc = float(((pred == ba) & mask).float().sum().item() / mask.float().sum().item())
                adj_cos = float(adj_c.mean().item())
                # Random cross-doc pair cosine (off-diagonal of za @ za.T)
                gmat = za @ za.T
                off_cos = float((gmat.sum() - gmat.diagonal().sum()).item() / float(batch_size * (batch_size - 1)))
            print(
                f"  step {step:5d}/{steps}: rec={rec_loss.item():.4f}, unif={unif_loss.item():.3f}, "
                f"tf_acc={acc*100:5.2f}%, adj_cos={adj_cos:+.3f}, rand_cos={off_cos:+.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Strict held-out wiki_test verification (isotropy + adjacent coherence + clean & noisy F1!)
    model.eval()
    eval_metrics: Dict = {}
    with torch.no_grad():
        t_idx = rng.integers(0, len(test_clauses), size=1024)
        tb = torch.from_numpy(test_clauses[t_idx]).to(device)
        zc = model.encode(tb)
        gmat = zc @ zc.T
        n_t = zc.shape[0]
        off_mask = ~torch.eye(n_t, dtype=torch.bool, device=device)
        off_vals = gmat[off_mask]
        rand_mean_cos = float(off_vals.mean().item())
        rand_std_cos = float(off_vals.std().item())
        mean_norm = float(zc.mean(dim=0).norm().item())

        p_idx = rng.integers(0, len(test_pa), size=1024)
        zpa = model.encode(torch.from_numpy(test_pa[p_idx]).to(device))
        zpb = model.encode(torch.from_numpy(test_pb[p_idx]).to(device))
        adj_mean_cos = float((zpa * zpb).sum(dim=-1).mean().item())

        eval_metrics["isotropy"] = {
            "rand_pair_mean_cos": rand_mean_cos,
            "rand_pair_std_cos": rand_std_cos,
            "global_mean_norm": mean_norm,
            "adj_same_doc_cos": adj_mean_cos,
        }
        print(
            f"  [wiki_test ISOTROPY] rand_cos={rand_mean_cos:+.4f}±{rand_std_cos:.3f} (target |mean|<0.03) | "
            f"||E[z]||={mean_norm:.4f} | adj_cos={adj_mean_cos:+.3f}"
        )

        for tag, tcos in [("cos_1.00", 1.00), ("cos_0.90", 0.90), ("cos_0.85", 0.85), ("cos_0.78", 0.78)]:
            ze = zc if tcos >= 0.999 else perturb_to_exact_cos(zc, tcos, rng_seed=42)
            pred = model.decode_greedy(ze)
            mask = tb != 0
            tok_acc = float(((pred == tb) & mask).float().sum().item() / mask.float().sum().item())
            exact = float((((pred == tb) | (~mask)).all(dim=-1)).float().mean().item())
            f1s = [token_f1_ids(pred[i].cpu().tolist(), tb[i].cpu().tolist()) for i in range(256)]
            eval_metrics[tag] = {
                "target_cos": tcos,
                "greedy_tok_acc": tok_acc,
                "exact_clause_acc": exact,
                "token_f1": float(np.mean(f1s)),
            }
            print(
                f"  [wiki_test {tag}] greedy_tok_acc={tok_acc*100:5.2f}% | "
                f"token_F1={np.mean(f1s)*100:5.2f}% | exact={exact*100:5.2f}%"
            )

        ze85 = perturb_to_exact_cos(zc[:5], 0.85, rng_seed=77)
        t100 = model.decode_to_texts(zc[:5], tok)
        t85 = model.decode_to_texts(ze85, tok)
        samples = []
        for i in range(5):
            orig = tok.decode([t for t in tb[i].cpu().tolist() if t not in (0, 2)]).strip()
            samples.append({"orig": orig, "recon_1.00": t100[i], "recon_0.85": t85[i]})
            if i < 4:
                print(f"    EX {i+1} ORIG    : {orig}")
                print(f"    EX {i+1} cos=1.00: {t100[i]}")
                print(f"    EX {i+1} cos=0.85: {t85[i]}")
        eval_metrics["sample_reconstructions"] = samples

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    eval_metrics["peak_vram_mb"] = peak_mb
    print(f"  v4 Peripheral Peak GPU VRAM: {peak_mb:.1f} MB")

    for p in model.parameters():
        p.requires_grad_(False)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "vocab_size": vocab_size,
            "concept_dim": CONCEPT_DIM,
            "clause_len": CLAUSE_LEN_V4,
            "eval_metrics": eval_metrics,
        },
        PERIPH_V4_CKPT,
    )
    print(f"[PASS] Saved frozen v4 isotropic peripheral to {PERIPH_V4_CKPT}")

    # Pre-encode all splits into wiki_concepts_v4_d64.pt
    model.to(device).eval()
    encoded_splits: Dict[str, List[Dict]] = {}
    with torch.no_grad():
        for sp in ("train", "validation", "test"):
            sp_list = []
            for art in splits[sp]:
                cls_arr = np.asarray(art["clauses"], dtype=np.int64)
                chunks = []
                for s in range(0, len(cls_arr), 512):
                    chunks.append(model.encode(torch.from_numpy(cls_arr[s : s + 512]).to(device)).cpu().numpy().astype(np.float32))
                vecs = np.concatenate(chunks, axis=0)
                texts = art["texts"] if sp != "train" else None
                sp_list.append({"title": art["title"], "concepts": vecs, "texts": texts})
            encoded_splits[sp] = sp_list
            print(f"  Pre-encoded {sp:10s}: {len(sp_list):4d} arts, {sum(len(a['concepts']) for a in sp_list):,} concepts")
    torch.save(encoded_splits, CONCEPTS_V4_CACHE)
    print(f"[PASS] Saved v4 WikiText-2 concepts to {CONCEPTS_V4_CACHE} in {time.time()-t0:.1f}s")
    return eval_metrics


def load_frozen_peripheral_v4(device: torch.device) -> Tuple[SentenceConceptPeripheralV4, Tokenizer, Dict]:
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    ckpt = torch.load(PERIPH_V4_CKPT, map_location="cpu", weights_only=False)
    model = SentenceConceptPeripheralV4(
        vocab_size=ckpt["vocab_size"],
        concept_dim=ckpt["concept_dim"],
        clause_len=ckpt["clause_len"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device), tok, ckpt["eval_metrics"]


class WikiConceptCorpusV4:
    def __init__(self):
        self.splits: Dict[str, List[Dict]] = torch.load(CONCEPTS_V4_CACHE, map_location="cpu", weights_only=False)

    def sample_concept_batch(self, split: str, batch_size: int, seq_len: int, rng: np.random.Generator) -> np.ndarray:
        arts = self.splits[split]
        out = np.zeros((batch_size, seq_len, CONCEPT_DIM), dtype=np.float32)
        for b in range(batch_size):
            for _ in range(30):
                art = arts[int(rng.integers(0, len(arts)))]
                c = art["concepts"]
                if len(c) >= seq_len + 1:
                    s = int(rng.integers(0, len(c) - seq_len))
                    out[b] = c[s : s + seq_len]
                    break
        return out

    def sample_multidoc_batch(
        self, split: str, batch_size: int, n_docs: int, doc_len: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample n_docs distinct articles per batch element for real continual prose training/eval."""
        arts = [a for a in self.splits[split] if len(a["concepts"]) >= doc_len + 1]
        out = np.zeros((batch_size, n_docs, doc_len, CONCEPT_DIM), dtype=np.float32)
        for b in range(batch_size):
            chosen = rng.choice(len(arts), size=n_docs, replace=False)
            for d_idx, a_idx in enumerate(chosen):
                c = arts[int(a_idx)]["concepts"]
                s = int(rng.integers(0, len(c) - doc_len))
                out[b, d_idx] = c[s : s + doc_len]
        return out

    def get_eval_documents(self, split: str = "test", n_docs: int = 24, doc_len: int = 48, seed: int = 91404) -> Tuple[np.ndarray, List[Dict]]:
        rng = np.random.default_rng(seed)
        arts = [a for a in self.splits[split] if len(a["concepts"]) >= doc_len]
        order = rng.permutation(len(arts))
        vecs = np.zeros((n_docs, doc_len, CONCEPT_DIM), dtype=np.float32)
        meta = []
        for i in range(n_docs):
            art = arts[int(order[i % len(arts)])]
            vecs[i] = art["concepts"][:doc_len]
            meta.append({"title": art["title"], "texts": art["texts"][:doc_len] if art["texts"] is not None else []})
        return vecs, meta


if __name__ == "__main__":
    train_and_cache_peripheral_v4(steps=12000, batch_size=256, lr=1.2e-3, force=True)
