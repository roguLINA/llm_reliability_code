"""
Minimal encoder–decoder Transformer for Brainfuck program synthesis.

All core constants and default hyperparameters are imported from bf_config,
providing a single source of truth to tweak limits and model size.

Expected training pairs format (new format):

====
CODE: <BF code...>
OUTPUT: n1 n2 n3 ...
"""

import os, re, sys, random, subprocess, tempfile, math
from pathlib import Path
from typing import List, Tuple

import torch
torch.backends.cuda.enable_flash_sdp(True)
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

# ------------------------------------------------------------------ vocab & config
from bf_config import (
    PAD, BOS, EOS,
    SRC_OFFSET, SRC_VOCAB,
    BF_TOKENS, BF_TO_ID, ID_TO_BF,
    TGT_VOCAB,
    SRC_MAX_LEN, TGT_MAX_LEN,
    D_MODEL, N_HEAD, ENC_LAYERS, DEC_LAYERS, FF_DIM, DROPOUT, TIE_EMBED,
)

# ------------------------------------------------------------------ data

arrow_re = re.compile(r'^->(?:\s+\d+)+\s*$')   # e.g. "-> 255 1 3"

def ascii_ids(nums):      # src
    return torch.tensor([BOS] + [n + SRC_OFFSET for n in nums] + [EOS])

def bf_ids(code):         # tgt
    return torch.tensor([BOS] + [BF_TO_ID[c] for c in code if c in BF_TO_ID] + [EOS])

class PairDS(Dataset):
    def __init__(self, pairs):
        self.src = [ascii_ids(a) for a, _ in pairs]
        self.tgt = [bf_ids(b) for _, b in pairs]
    def __len__(self): return len(self.src)
    def __getitem__(self, i): return self.src[i], self.tgt[i]

def collate(batch):
    s, t = zip(*batch)
    s = pad_sequence(s, True, PAD)
    t = pad_sequence(t, True, PAD)
    return s, t[:, :-1], t[:, 1:]

# ------------------------------------------------------------------ model
from torch import Tensor

class SinusoidalPositionalEncoding(nn.Module):
    """Additive sinusoidal PE, separate module so src/tgt can have different max_len."""
    def __init__(self, d: int, max_len: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d, 2, dtype=torch.float) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: Tensor) -> Tensor:  # x: (B,T,D)
        T = x.size(1)
        if T > self.pe.size(0):
            raise RuntimeError(f"Sequence length {T} exceeds max_len {self.pe.size(0)}; "
                               f"increase L_src/L_tgt when constructing the model.")
        pe = self.pe[:T].to(dtype=x.dtype, device=x.device).unsqueeze(0)
        return self.dropout(x + pe)

class DeepBF(nn.Module):
    """
    Encoder-decoder Transformer with separate positional limits:
      - L_src: max source length (ASCII list)
      - L_tgt: max target length (BF program)
    """
    def __init__(self,
                 d: int = D_MODEL,
                 h: int = N_HEAD,
                 enc_layers: int = ENC_LAYERS,
                 dec_layers: int = DEC_LAYERS,
                 ff: int = FF_DIM,
                 L_src: int = SRC_MAX_LEN,
                 L_tgt: int = TGT_MAX_LEN,
                 dropout: float = DROPOUT,
                 tie_embed: bool = TIE_EMBED):

        super().__init__()
        self.se = nn.Embedding(SRC_VOCAB, d, padding_idx=PAD)
        self.te = nn.Embedding(TGT_VOCAB, d, padding_idx=PAD)

        self.pos_src = SinusoidalPositionalEncoding(d, L_src, dropout)
        self.pos_tgt = SinusoidalPositionalEncoding(d, L_tgt, dropout)

        enc_block = nn.TransformerEncoderLayer(
            d_model=d, nhead=h, dim_feedforward=ff,
            dropout=dropout, batch_first=True, activation="gelu")
        dec_block = nn.TransformerDecoderLayer(
            d_model=d, nhead=h, dim_feedforward=ff,
            dropout=dropout, batch_first=True, activation="gelu")

        self.encoder = nn.TransformerEncoder(enc_block, num_layers=enc_layers)
        self.decoder = nn.TransformerDecoder(dec_block, num_layers=dec_layers)

        self.head = nn.Linear(d, TGT_VOCAB, bias=False)
        if tie_embed:
            self.head.weight = self.te.weight  # weight tying

    def forward(self,
                src: Tensor,
                tgt_inp: Tensor,
                smask: Tensor | None = None,
                tmask: Tensor | None = None,
                return_features: bool = False) -> Tensor:
        src = self.pos_src(self.se(src))       # (B, S, D)
        tgt = self.pos_tgt(self.te(tgt_inp))   # (B, T, D)

        T = tgt.size(1)
        causal = torch.triu(torch.ones(T, T, device=tgt.device, dtype=torch.bool), 1)

        mem = self.encoder(src, src_key_padding_mask=smask)
        dec = self.decoder(
            tgt, mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tmask,
            memory_key_padding_mask=smask,
        )
        if return_features:
            return self.head(dec), dec
        return self.head(dec)

# ---------------------------------------------------------------- utils & losses
def ids_to_bf(seq):
    return "".join(ID_TO_BF.get(i, "") for i in seq
                   if i not in (PAD, BOS, EOS))

def _seq_nll(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    ce = nn.functional.cross_entropy(
        logits.view(-1, TGT_VOCAB),
        tgt.view(-1),
        ignore_index=PAD,
        reduction="none")
    return ce.view(tgt.size()).sum(1)           # (B,)

def set_loss_full(logits: torch.Tensor,
                  tgt   : torch.Tensor,
                  src   : torch.Tensor) -> torch.Tensor:
    """
    L = −log Σ p(prog_i | ascii)   (duplicates kept)
    """
    nll  = _seq_nll(logits, tgt)                # (B,)
    logp = -nll
    keys = [tuple(s.tolist()) for s in src]     # hashable src
    buckets: dict[list[int]] = {}
    for i, k in enumerate(keys):
        buckets.setdefault(k, []).append(i)

    losses = []
    for idx in buckets.values():
        losses.append(-torch.logsumexp(logp[idx], dim=0))
    return torch.stack(losses).mean()

def token_ce_loss(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits.view(-1, TGT_VOCAB),
        tgt.view(-1),
        ignore_index=PAD,
        reduction="mean")

CE_WEIGHT  = 0.50
SET_WEIGHT = 1.0 - CE_WEIGHT

def mixed_loss(logits: torch.Tensor, tgt: torch.Tensor, src: torch.Tensor):
    return (CE_WEIGHT * token_ce_loss(logits, tgt) +
            SET_WEIGHT * set_loss_full(logits, tgt, src))

# ---------------------------------------------------------------- training
def save_ckpt(obj: dict, ckpt_dir: str, tag: str):
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    torch.save(obj, Path(ckpt_dir) / f"{tag}.pt")

def freeze_backbone(model: DeepBF, freeze: bool):
    """
    If you ever choose to freeze, keep the SOURCE pathway trainable
    (encoder + source embedding) so conditioning can learn.
    """
    # Always train source side
    for p in model.se.parameters():       p.requires_grad = True
    for p in model.encoder.parameters():  p.requires_grad = True

    # Optionally (un)freeze target embedding and decoder
    for p in model.te.parameters():       p.requires_grad = not freeze
    for layer in model.decoder.layers:
        for p in layer.parameters():
            p.requires_grad = not freeze

def train_cond(model, dl, opt, device, epochs=40,
               save_every=5, ckpt_dir="cond_ckpts",
               freeze_epochs=0, accum=2, max_norm=1.0):
    scaler = GradScaler(); step = 0
    steps_per_epoch = math.ceil(len(dl) / accum)
    tot_steps = epochs * steps_per_epoch
    warm_steps = int(0.10 * tot_steps)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1,
                                           total_iters=warm_steps),
         torch.optim.lr_scheduler.CosineAnnealingLR(
             opt, T_max=tot_steps - warm_steps, eta_min=1e-5)],
        [warm_steps])

    # Respect freeze_epochs, but default is 0 (disabled).
    if freeze_epochs > 0:
        freeze_backbone(model, True)

    for ep in range(1, epochs + 1):
        if freeze_epochs > 0 and ep == freeze_epochs + 1:
            print("⇢ unfreezing target embedding + decoder")
            freeze_backbone(model, False)

        model.train(); tot, tok = 0., 0
        for i, (src, y_in, y_out) in enumerate(dl, 1):
            src, y_in, y_out = src.to(device), y_in.to(device), y_out.to(device)
            with autocast():
                lg = model(src, y_in, src == PAD, y_in == PAD)
                loss = mixed_loss(lg, y_out, src) / accum
            scaler.scale(loss).backward()
            if i % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                sched.step(); step += 1
            tot += loss.item() * y_out.size(0); tok += y_out.size(0)
        print(f"[COND] epoch {ep}: {tot/tok:.4f} | lr {sched.get_last_lr()[0]:.2e}")

        if save_every and ep % save_every == 0:
            save_ckpt({"epoch": ep,
                       "model_state_dict": model.state_dict(),
                       "optimizer_state_dict": opt.state_dict(),
                       "scaler_state_dict": scaler.state_dict()},
                      ckpt_dir, f"cond_ep{ep:03d}")

# Dataset wrapper for pre-tokenized pairs
class PairTensorDS(torch.utils.data.Dataset):
    """Wrapper for list[(src,tgt)] coming from load_conditional()."""
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i): return self.pairs[i]

# ------------------------------- main ---------------------------------------
if __name__ == "__main__":
    print("Start!")
    # Only the conditional pairs file is required now.
    pairs_file = Path("./BF_programs.txt") # Path(sys.argv[1])

    # Loader (expects pre-tokenized tensors with BOS/EOS)
    from loader_utils import load_conditional
    cond, stat_cond = load_conditional(pairs_file, keep_all=True)
    print("conditional:", stat_cond)

    ds_cond = PairTensorDS(cond)
    dl_cond = DataLoader(ds_cond, 512, shuffle=True, collate_fn=collate)

    # Model & optimiser
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = DeepBF().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-4, weight_decay=1e-2)
    print("device", dev)

    # Pure conditional training. Freezing disabled here (freeze_epochs=0).
    train_cond(model, dl_cond, opt, dev,
               epochs=300, save_every=10, ckpt_dir="cond_ckpts",
               freeze_epochs=0)
    print("Done!")

