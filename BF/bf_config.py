"""
bf_config.py – single source of truth for core constants and default hyperparameters.

Centralises:
  - Token IDs and BF vocabulary
  - Source/target positional limits
  - Default model hyperparameters
"""

# ─── token and vocabulary -----------------------------------------------------------------
PAD, BOS, EOS = 0, 1, 2

# Source (ASCII outputs) are encoded as: [BOS] + (n + SRC_OFFSET) + [EOS]
SRC_OFFSET = 2
SRC_VOCAB = 2 + 256  # 0 pad, 1 bos, 2..257 = ascii 0..255

# Brainfuck tokens → target vocabulary
BF_TOKENS = "><+-.,[]"
BF_TO_ID = {c: i + 3 for i, c in enumerate(BF_TOKENS)}
ID_TO_BF = {v: k for k, v in BF_TO_ID.items()}
TGT_VOCAB = len(BF_TO_ID) + 3  # 0 pad, 1 bos, 2 eos, 3.. = bf tokens


# ─── positional limits --------------------------------------------------------------------
# Maximum lengths for positional encodings (and input validation)
# Include the BOS/EOS tokens in these budgets when checking tensor shapes.
SRC_MAX_LEN = 256    # source: [BOS] + ascii + [EOS]
TGT_MAX_LEN = 18     # target: [BOS] + bf_tokens + [EOS]


# ─── default model hyperparameters ---------------------------------------------------------
D_MODEL     = 256
N_HEAD      = 8
ENC_LAYERS  = 12
DEC_LAYERS  = 12
FF_DIM      = 1024
DROPOUT     = 0.02
TIE_EMBED   = True

