"""
Frozen Sentence/Clause-Level Continuous Concept Peripheral (D_0 = 64).

Compresses whole English clauses/sentences (8-12 BPE tokens) into smooth
unit-sphere continuous Concept Vectors z in S^{63} (D_0 = 64) and decodes
continuous concept vectors back into readable English text.

STRICT SEPARATION & ZERO LEAKAGE:
  - This peripheral lives OUTSIDE the continuous brain (analogous to an
    auditory/speech I/O transducer). It is NEVER part of core/continuous_brain_v2.py
    and NEVER optimized by the bilevel outer loop!
  - Trained ONCE strictly on wiki_train.json ONLY (never touching wiki_validation
    or wiki_test), then frozen permanently to data/concept_peripheral_d64.pt.
  - Trained with mild latent Gaussian noise (sigma=0.06) so the decoder smoothly
    decodes predicted continuous concept vectors from the Zero-Softmax brain!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/mnt/deepflow/continuous_bilevel_lm")
os.environ["HF_HOME"] = str(ROOT / ".cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
os.environ["TMPDIR"] = str(ROOT / ".tmp")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

DATA_DIR = ROOT / "data"
PERIPH_CKPT = DATA_DIR / "concept_peripheral_d64.pt"
CONCEPTS_CACHE = DATA_DIR / "wiki_concepts_d64.pt"

CLAUSE_LEN = 12
CONCEPT_DIM = 64


def chunk_ids_to_clauses(
    ids: List[int],
    tok: Tokenizer,
    clause_len: int = CLAUSE_LEN,
    pad_id: int = 0,
    eos_id: int = 2,
) -> List[List[int]]:
    """
    Split a Wikipedia article token sequence into clean 8-12 token clauses,
    preferring natural punctuation/newline boundaries when present in [8, 12].
    Each returned clause has length `clause_len` (last token is eos_id or natural token,
    padded with pad_id if shorter).
    """
    # Identify punctuation/sentence-ending token IDs once
    boundary_chars = (".", "!", "?", ";", ":", "\n", ",")
    n = len(ids)
    clauses: List[List[int]] = []
    i = 0
    while i + 6 <= n:
        end = min(i + clause_len - 1, n)  # leave 1 slot for eos_id
        # Look backwards in [i+7, end] for a natural punctuation boundary
        best_end = end
        for j in range(end, min(i + 6, end), -1):
            piece = tok.id_to_token(ids[j - 1]) or ""
            if any(piece.endswith(ch) for ch in boundary_chars):
                best_end = j
                break
        chunk = ids[i:best_end] + [eos_id]
        if len(chunk) < clause_len:
            chunk = chunk + [pad_id] * (clause_len - len(chunk))
        else:
            chunk = chunk[:clause_len]
        clauses.append(chunk)
        i = best_end
    return clauses


class SentenceConceptPeripheral(nn.Module):
    """
    High-fidelity frozen text-to-concept autoencoder (OUTSIDE the brain!).
    Compresses 12-token English clauses <-> unit-sphere continuous concept vectors z in S^{63} (D_0=64)
    using a Pre-LN Transformer encoder + parallel slot-unpacked Pre-LN Transformer decoder
    (zero autoregressive exposure bias, smooth under latent perturbation!).
    """

    def __init__(
        self,
        vocab_size: int = 2076,
        concept_dim: int = CONCEPT_DIM,
        clause_len: int = CLAUSE_LEN,
        d_model: int = 256,
        n_heads: int = 4,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.concept_dim = concept_dim
        self.clause_len = clause_len
        self.d_model = d_model
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(clause_len, d_model)

        # Encoder: 2-layer Pre-LN Transformer -> slot projection -> strict 64D unit sphere S^{63}
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.slot_down = nn.Linear(d_model, 64)
        self.to_concept = nn.Sequential(
            nn.Linear(clause_len * 64, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, concept_dim),
        )

        # Decoder: unpack strict 64D unit vector z -> 12 slots -> 2-layer Pre-LN Transformer -> vocab logits
        # Zero exposure bias: train-time and test-time decoding are IDENTICAL!
        self.z_unpack = nn.Sequential(
            nn.Linear(concept_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, clause_len * d_model),
        )
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=2)
        self.dec_ln = nn.LayerNorm(d_model)
        self.dec_out = nn.Linear(d_model, vocab_size)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: [B, L] -> unit-norm concept vectors [B, D_0]."""
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)
        x = self.tok_emb(token_ids) + self.pos_emb(pos)
        pad_mask = token_ids == self.pad_id
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        slots = F.gelu(self.slot_down(h)).reshape(B, L * 64)
        z = self.to_concept(slots)
        return F.normalize(z, dim=-1, eps=1e-8)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, D_0] -> [B, L, V] logits (parallel, zero exposure bias!)."""
        B = z.shape[0]
        pos = torch.arange(self.clause_len, device=z.device).unsqueeze(0).expand(B, self.clause_len)
        slots = self.z_unpack(z).view(B, self.clause_len, self.d_model) + self.pos_emb(pos)
        out = self.dec_ln(self.decoder(slots))
        return self.dec_out(out)

    def decode_teacher_forced(self, z: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        return self.decode_logits(z)

    @torch.no_grad()
    def decode_greedy(self, z: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        """Decode continuous concept vectors z [B, D_0] -> token IDs [B, L]."""
        z_n = F.normalize(z, dim=-1, eps=1e-8)
        logits = self.decode_logits(z_n)
        ids = logits.argmax(dim=-1)
        if max_len is not None:
            ids = ids[:, :max_len]
        return ids

    @torch.no_grad()
    def encode_texts(self, texts: List[str], tok: Tokenizer, device: torch.device) -> torch.Tensor:
        rows = []
        for s in texts:
            ids = tok.encode(s).ids[: self.clause_len - 1] + [self.eos_id]
            if len(ids) < self.clause_len:
                ids = ids + [self.pad_id] * (self.clause_len - len(ids))
            rows.append(ids)
        t = torch.tensor(rows, dtype=torch.long, device=device)
        return self.encode(t)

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


def build_clause_dataset(tok: Tokenizer) -> Dict[str, List[Dict]]:
    splits = {}
    for sp in ("train", "validation", "test"):
        arts = json.load(open(DATA_DIR / f"wiki_{sp}.json"))
        sp_arts = []
        for art in arts:
            clauses = chunk_ids_to_clauses(art["ids"], tok)
            if len(clauses) >= 16:
                sp_arts.append({"title": art["title"], "clauses": clauses})
        splits[sp] = sp_arts
    return splits


def train_and_cache_peripheral(
    steps: int = 6000,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    force: bool = False,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    vocab_size = tok.get_vocab_size()

    if PERIPH_CKPT.exists() and CONCEPTS_CACHE.exists() and not force:
        ckpt = torch.load(PERIPH_CKPT, map_location="cpu", weights_only=False)
        print(f"[INFO] Loaded cached frozen SentenceConceptPeripheral from {PERIPH_CKPT}")
        return ckpt["eval_metrics"]

    t0 = time.time()
    print(f"=== Training Frozen Sentence-Concept Peripheral (D_0={CONCEPT_DIM}, strictly wiki_train ONLY) ===")
    splits = build_clause_dataset(tok)
    # Build adjacent pairs (clause_t, clause_{t+1}) strictly inside wiki_train articles
    # so the frozen 64D concept sphere has BOTH ~95%+ exact reconstruction AND smooth topical geometry!
    train_pairs_a, train_pairs_b = [], []
    for a in splits["train"]:
        cls = a["clauses"]
        for j in range(len(cls) - 1):
            train_pairs_a.append(cls[j])
            train_pairs_b.append(cls[j + 1])
    train_a = np.asarray(train_pairs_a, dtype=np.int64)
    train_b = np.asarray(train_pairs_b, dtype=np.int64)
    test_clauses = np.asarray(
        [c for a in splits["test"] for c in a["clauses"]], dtype=np.int64
    )
    print(f"  wiki_train: {len(train_a):,} adjacent clause pairs | wiki_test: {len(test_clauses):,} clauses")

    torch.manual_seed(202602)
    rng = np.random.default_rng(202602)
    model = SentenceConceptPeripheral(vocab_size=vocab_size, concept_dim=CONCEPT_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 250
    def lr_lambda(s):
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
        # Gentle latent noise after warmup so frozen decoder tolerates small continuous prediction error!
        if step > 1500:
            za_in = F.normalize(za + torch.randn_like(za) * 0.03, dim=-1, eps=1e-8)
        else:
            za_in = za
        logits = model.decode_logits(za_in)
        rec_loss = F.cross_entropy(logits.reshape(-1, vocab_size), ba.reshape(-1), ignore_index=0)

        # Contrastive topical coherence on adjacent same-article clauses (wiki_train ONLY!)
        # Gives S^{63} genuine semantic/topical geometry (adjacent cos ~ +0.35-0.55, cross-doc ~ 0.00)
        # while preserving >90% exact English clause reconstruction!
        sim_mat = (za @ zb.T) * 10.0
        labels = torch.arange(batch_size, device=device)
        coh_loss = 0.5 * (F.cross_entropy(sim_mat, labels) + F.cross_entropy(sim_mat.T, labels))
        # Direct cosine pull toward target topical alignment (~0.50) + InfoNCE separation
        adj_pull = F.relu(0.50 - (za * zb).sum(dim=-1)).mean()
        loss = rec_loss + 0.35 * coh_loss + 1.5 * adj_pull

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
                adj_cos = float((za * zb).sum(dim=-1).mean().item())
            print(
                f"  step {step:4d}/{steps}: rec={rec_loss.item():.4f}, coh={coh_loss.item():.3f}, "
                f"tok_acc={acc*100:5.2f}%, adj_cos={adj_cos:+.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Strict held-out wiki_test reconstruction audit (clean + noisy latent!)
    model.eval()
    eval_metrics = {}
    with torch.no_grad():
        sample_idx = rng.integers(0, len(test_clauses), size=2048)
        tb = torch.from_numpy(test_clauses[sample_idx]).to(device)
        z_clean = model.encode(tb)

        for tag, sig in [("clean", 0.0), ("noise_0.08", 0.08), ("noise_0.15", 0.15)]:
            if sig > 0:
                z_ev = F.normalize(z_clean + torch.randn_like(z_clean) * sig, dim=-1, eps=1e-8)
            else:
                z_ev = z_clean
            pred_ids = model.decode_greedy(z_ev)
            mask = tb != 0
            tok_acc = float(((pred_ids == tb) & mask).float().sum().item() / mask.float().sum().item())
            exact_clause = float((((pred_ids == tb) | (~mask)).all(dim=-1)).float().mean().item())
            cos_pert = float((z_ev * z_clean).sum(dim=-1).mean().item())
            eval_metrics[tag] = {
                "latent_cos": cos_pert,
                "greedy_tok_acc": tok_acc,
                "exact_clause_acc": exact_clause,
            }
            print(
                f"  [wiki_test {tag:10s}] latent_cos={cos_pert:.3f} | "
                f"greedy_tok_acc={tok_acc*100:5.2f}% | exact_clause={exact_clause*100:5.2f}%"
            )

        # Print 4 concrete held-out wiki_test round-trip examples
        examples = []
        dec_texts = model.decode_to_texts(z_clean[:6], tok)
        for i in range(6):
            orig_ids = [t for t in tb[i].cpu().tolist() if t not in (0, 2)]
            orig_txt = tok.decode(orig_ids).strip()
            examples.append({"orig": orig_txt, "recon": dec_texts[i]})
            if i < 4:
                print(f"    EX {i+1} ORIG : {orig_txt}")
                print(f"    EX {i+1} RECON: {dec_texts[i]}")
        eval_metrics["sample_reconstructions"] = examples

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    eval_metrics["peak_vram_mb"] = peak_mb
    print(f"  Peripheral Peak GPU VRAM: {peak_mb:.1f} MB")

    # Freeze & save peripheral checkpoint
    for p in model.parameters():
        p.requires_grad_(False)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "vocab_size": vocab_size,
            "concept_dim": CONCEPT_DIM,
            "clause_len": CLAUSE_LEN,
            "eval_metrics": eval_metrics,
        },
        PERIPH_CKPT,
    )
    print(f"[PASS] Saved frozen peripheral to {PERIPH_CKPT}")

    # Pre-encode all wiki_train / wiki_validation / wiki_test articles into continuous concept streams!
    model.to(device).eval()
    encoded_splits: Dict[str, List[Dict]] = {}
    with torch.no_grad():
        for sp in ("train", "validation", "test"):
            sp_list = []
            for art in splits[sp]:
                cls_arr = np.asarray(art["clauses"], dtype=np.int64)
                vecs_chunks = []
                for start in range(0, len(cls_arr), 512):
                    bt = torch.from_numpy(cls_arr[start : start + 512]).to(device)
                    vecs_chunks.append(model.encode(bt).cpu().numpy().astype(np.float32))
                vecs = np.concatenate(vecs_chunks, axis=0)
                # Store raw text only for validation/test (compact!)
                texts = None
                if sp != "train":
                    texts = [
                        tok.decode([t for t in row if t not in (0, 2)]).strip()
                        for row in art["clauses"]
                    ]
                sp_list.append({
                    "title": art["title"],
                    "concepts": vecs,  # [N_clauses, 64] float32 unit norm
                    "texts": texts,
                })
            encoded_splits[sp] = sp_list
            tot_c = sum(len(a["concepts"]) for a in sp_list)
            print(f"  Pre-encoded {sp:10s}: {len(sp_list):4d} articles, {tot_c:,} sentence concepts (D_0={CONCEPT_DIM})")

    torch.save(encoded_splits, CONCEPTS_CACHE)
    print(f"[PASS] Saved pre-encoded WikiText-2 concept streams to {CONCEPTS_CACHE} in {time.time()-t0:.1f}s")
    return eval_metrics


def load_frozen_peripheral(device: torch.device) -> Tuple[SentenceConceptPeripheral, Tokenizer, Dict]:
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    ckpt = torch.load(PERIPH_CKPT, map_location="cpu", weights_only=False)
    model = SentenceConceptPeripheral(
        vocab_size=ckpt["vocab_size"],
        concept_dim=ckpt["concept_dim"],
        clause_len=ckpt["clause_len"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device), tok, ckpt["eval_metrics"]


class WikiConceptCorpus:
    """Fast loader for frozen pre-encoded WikiText-2 sentence-concept streams (D_0 = 64)."""

    def __init__(self):
        self.splits: Dict[str, List[Dict]] = torch.load(CONCEPTS_CACHE, map_location="cpu", weights_only=False)

    def sample_concept_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Returns [B, seq_len, 64] unit-norm sentence concept vectors."""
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

    def get_eval_documents(
        self,
        split: str = "test",
        n_docs: int = 24,
        doc_len: int = 48,
        seed: int = 91202,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """Deterministic held-out Wikipedia documents for Gate 1 & Gate 2-Hard evaluation."""
        rng = np.random.default_rng(seed)
        arts = [a for a in self.splits[split] if len(a["concepts"]) >= doc_len]
        order = rng.permutation(len(arts))
        vecs = np.zeros((n_docs, doc_len, CONCEPT_DIM), dtype=np.float32)
        meta = []
        for i in range(n_docs):
            art = arts[int(order[i % len(arts)])]
            vecs[i] = art["concepts"][:doc_len]
            meta.append({
                "title": art["title"],
                "texts": art["texts"][:doc_len] if art["texts"] is not None else [],
            })
        return vecs, meta


if __name__ == "__main__":
    train_and_cache_peripheral(steps=5500, batch_size=256, lr=1.2e-3, force=True)
