"""
Iteration 3 (v3) — Noise-Robust Autoregressive Spherical Concept Peripheral (D_0 = 64).

Lives strictly OUTSIDE the continuous brain (trained ONCE on wiki_train ONLY, then frozen!).
Key upgrade over v2:
  - Replaces the v2 non-autoregressive parallel decoder (which suffered marginal argmax
    gibberish below cos ~ 0.90) with a 3-layer Pre-LN Causal Transformer Decoder
    cross-attending to 8 unpacked concept memory tokens from strict z in S^{63}.
  - Trained with heavy spherical angular noise spanning cos in [0.65, 1.00] so continuous
    concept predictions from the Zero-Softmax brain at cos = 0.75-0.90 decode DIRECTLY
    into fluent, readable, on-topic English sentences WITHOUT any retrieval bank!
  - Preserves smooth adjacent-clause topical coherence (adj_cos ~ +0.45) on S^{63}.

Saves strictly to:
  - data/concept_peripheral_v3_d64.pt
  - data/wiki_concepts_v3_d64.pt
(Preserves all v2 files untouched!)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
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

from data.concept_peripheral import CLAUSE_LEN, CONCEPT_DIM, build_clause_dataset

DATA_DIR = ROOT / "data"
PERIPH_V3_CKPT = DATA_DIR / "concept_peripheral_v3_d64.pt"
CONCEPTS_V3_CACHE = DATA_DIR / "wiki_concepts_v3_d64.pt"


def sample_spherical_noisy(z: torch.Tensor, min_cos: float = 0.65) -> torch.Tensor:
    """
    Perturb unit-norm z on S^{D-1} to achieve exact target cosine similarity
    uniformly distributed in [min_cos, 1.0] (spherical von Mises-Fisher style mixing).
    """
    B, D = z.shape
    # Sample random orthogonal tangent direction perp to z
    eps = torch.randn_like(z)
    proj = (eps * z).sum(dim=-1, keepdim=True) * z
    tang = F.normalize(eps - proj, dim=-1, eps=1e-8)

    # 35% clean (cos=1.0), 65% uniformly spread across [min_cos, 0.99]
    u = torch.rand((B, 1), device=z.device)
    target_cos = torch.where(u < 0.35, torch.ones_like(u), min_cos + (0.99 - min_cos) * torch.rand_like(u))
    sin_th = torch.sqrt((1.0 - target_cos * target_cos).clamp(min=0.0))
    return F.normalize(target_cos * z + sin_th * tang, dim=-1, eps=1e-8)


def perturb_to_exact_cos(z: torch.Tensor, target_cos: float, rng_seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(rng_seed)
    eps = torch.randn(z.shape, generator=gen, dtype=z.dtype).to(z.device)
    proj = (eps * z).sum(dim=-1, keepdim=True) * z
    tang = F.normalize(eps - proj, dim=-1, eps=1e-8)
    sin_th = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    return F.normalize(target_cos * z + sin_th * tang, dim=-1, eps=1e-8)


class SentenceConceptPeripheralV3(nn.Module):
    """
    Noise-robust frozen text <-> 64D unit-sphere concept peripheral (OUTSIDE the brain).
    Pre-LN Transformer Encoder -> strict 64D unit vector z in S^{63} ->
    8 unpacked memory tokens -> 3-layer Pre-LN Causal Transformer Decoder.
    """

    def __init__(
        self,
        vocab_size: int = 2076,
        concept_dim: int = CONCEPT_DIM,
        clause_len: int = CLAUSE_LEN,
        d_model: int = 256,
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
            dim_feedforward=512,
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
            nn.Linear(512, concept_dim),
        )

        # Unpack strict 64D concept vector z -> n_mem_slots cross-attention memory tokens
        self.z_to_mem = nn.Sequential(
            nn.Linear(concept_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, n_mem_slots * d_model),
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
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
        z = self.to_concept(slots)
        return F.normalize(z, dim=-1, eps=1e-8)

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
            # Never emit <pad> or <bos> during open-ended generation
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


def token_f1(pred_ids: List[int], ref_ids: List[int]) -> float:
    p = [t for t in pred_ids if t not in (0, 1, 2)]
    r = [t for t in ref_ids if t not in (0, 1, 2)]
    if not p or not r:
        return 0.0
    from collections import Counter
    cp, cr = Counter(p), Counter(r)
    overlap = sum((cp & cr).values())
    if overlap == 0:
        return 0.0
    prec = overlap / float(len(p))
    rec = overlap / float(len(r))
    return 2.0 * prec * rec / (prec + rec)


def train_and_cache_peripheral_v3(
    steps: int = 8000,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    force: bool = False,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    vocab_size = tok.get_vocab_size()

    if PERIPH_V3_CKPT.exists() and CONCEPTS_V3_CACHE.exists() and not force:
        ckpt = torch.load(PERIPH_V3_CKPT, map_location="cpu", weights_only=False)
        print(f"[INFO] Loaded cached v3 peripheral from {PERIPH_V3_CKPT}")
        return ckpt["eval_metrics"]

    t0 = time.time()
    print(f"=== Training v3 Noise-Robust Autoregressive Concept Peripheral (D_0={CONCEPT_DIM}, wiki_train ONLY) ===")
    splits = build_clause_dataset(tok)
    train_pairs_a, train_pairs_b = [], []
    for a in splits["train"]:
        cls = a["clauses"]
        for j in range(len(cls) - 1):
            train_pairs_a.append(cls[j])
            train_pairs_b.append(cls[j + 1])
    train_a = np.asarray(train_pairs_a, dtype=np.int64)
    train_b = np.asarray(train_pairs_b, dtype=np.int64)
    test_clauses = np.asarray([c for a in splits["test"] for c in a["clauses"]], dtype=np.int64)
    print(f"  wiki_train: {len(train_a):,} adjacent clause pairs | wiki_test: {len(test_clauses):,} clauses")

    torch.manual_seed(202603)
    rng = np.random.default_rng(202603)
    model = SentenceConceptPeripheralV3(vocab_size=vocab_size, concept_dim=CONCEPT_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 300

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

        # Ramp spherical noise curriculum cleanly: clean warmup -> full cos in [0.65, 1.00]
        if step > 1000:
            min_c = max(0.65, 0.95 - 0.30 * float(step - 1000) / 3000.0)
            za_dec = sample_spherical_noisy(za, min_cos=min_c)
        else:
            za_dec = za

        logits = model.decode_teacher_forced(za_dec, ba)
        rec_loss = F.cross_entropy(logits.reshape(-1, vocab_size), ba.reshape(-1), ignore_index=0)

        # Smooth adjacent-clause topical coherence on S^{63}
        sim_mat = (za @ zb.T) * 10.0
        labels = torch.arange(batch_size, device=device)
        coh_loss = 0.5 * (F.cross_entropy(sim_mat, labels) + F.cross_entropy(sim_mat.T, labels))
        adj_pull = F.relu(0.45 - (za * zb).sum(dim=-1)).mean()
        loss = rec_loss + 0.30 * coh_loss + 1.2 * adj_pull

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
                f"tf_acc={acc*100:5.2f}%, adj_cos={adj_cos:+.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Strict held-out wiki_test evaluation across cos = 1.00, 0.90, 0.85, 0.78!
    model.eval()
    eval_metrics: Dict = {}
    with torch.no_grad():
        tb = torch.from_numpy(test_clauses[rng.integers(0, len(test_clauses), size=1024)]).to(device)
        zc = model.encode(tb)
        for tag, tcos in [("cos_1.00", 1.00), ("cos_0.90", 0.90), ("cos_0.85", 0.85), ("cos_0.78", 0.78)]:
            ze = zc if tcos >= 0.999 else perturb_to_exact_cos(zc, tcos, rng_seed=42)
            pred = model.decode_greedy(ze)
            mask = tb != 0
            tok_acc = float(((pred == tb) & mask).float().sum().item() / mask.float().sum().item())
            exact = float((((pred == tb) | (~mask)).all(dim=-1)).float().mean().item())
            f1s = [token_f1(pred[i].cpu().tolist(), tb[i].cpu().tolist()) for i in range(256)]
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

        # Print concrete open-ended greedy decodings at cos=1.00 and cos=0.85!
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
    print(f"  v3 Peripheral Peak GPU VRAM: {peak_mb:.1f} MB")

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
        PERIPH_V3_CKPT,
    )
    print(f"[PASS] Saved frozen v3 peripheral to {PERIPH_V3_CKPT}")

    # Pre-encode all splits into wiki_concepts_v3_d64.pt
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
                texts = None
                if sp != "train":
                    texts = [tok.decode([t for t in row if t not in (0, 2)]).strip() for row in art["clauses"]]
                sp_list.append({"title": art["title"], "concepts": vecs, "texts": texts})
            encoded_splits[sp] = sp_list
            print(f"  Pre-encoded {sp:10s}: {len(sp_list):4d} arts, {sum(len(a['concepts']) for a in sp_list):,} concepts")
    torch.save(encoded_splits, CONCEPTS_V3_CACHE)
    print(f"[PASS] Saved v3 WikiText-2 concepts to {CONCEPTS_V3_CACHE} in {time.time()-t0:.1f}s")
    return eval_metrics


def load_frozen_peripheral_v3(device: torch.device) -> Tuple[SentenceConceptPeripheralV3, Tokenizer, Dict]:
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe_tokenizer.json"))
    ckpt = torch.load(PERIPH_V3_CKPT, map_location="cpu", weights_only=False)
    model = SentenceConceptPeripheralV3(
        vocab_size=ckpt["vocab_size"],
        concept_dim=ckpt["concept_dim"],
        clause_len=ckpt["clause_len"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device), tok, ckpt["eval_metrics"]


class WikiConceptCorpusV3:
    def __init__(self):
        self.splits: Dict[str, List[Dict]] = torch.load(CONCEPTS_V3_CACHE, map_location="cpu", weights_only=False)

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

    def get_eval_documents(self, split: str = "test", n_docs: int = 24, doc_len: int = 48, seed: int = 91303) -> Tuple[np.ndarray, List[Dict]]:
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
    train_and_cache_peripheral_v3(steps=8000, batch_size=256, lr=1.2e-3, force=True)
