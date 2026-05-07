# =============================================================================
# CONFIGURATION
# =============================================================================

DEVICE_IDX = 0

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(DEVICE_IDX)

import torch
print("Number of available GPUs:", torch.cuda.device_count())
print("Current GPU index:", torch.cuda.current_device())
print("GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))

import random
import numpy as np

def fix_seeds(seed_value: int = 42, device: str = "cpu") -> None:
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != "cpu":
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

device = f"cuda:{DEVICE_IDX}"
fix_seeds(123, device)

import json
import sys
import re
import pandas as pd
from collections import defaultdict
from tqdm import trange, tqdm

parent_dir = "../s-conf-main"
sys.path.append(parent_dir)

from util import extraction, generate, nethook, switch, utils, visualisation

# =============================================================================
# MODEL LOADING
# =============================================================================

# Switch between models here — everything below adapts automatically.
MODEL_NAME = "google/medgemma-1.5-4b-it"

DTYPE = torch.bfloat16 if any(
    k in MODEL_NAME.lower() for k in ("medgemma", "qwen3", "qwen/qwen3")
) else torch.float16

from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login

login(token="YOUR TOKEN")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    device_map=device,
)
model = model.to(device)
model.eval()

# =============================================================================
# MODEL-SPECIFIC SETTINGS
# =============================================================================
# Each model family needs slightly different handling during chat-template
# formatting and tokenization.  We centralise all differences here so the
# rest of the pipeline is identical for every model.
#
# Fields
# ------
# think_open / think_close
#   The exact strings that delimit the reasoning block in the expert answers.
#   Both MedGemma (Gemma-based) and Qwen3 use "<think>" / "</think>", but a
#   different model might use different markers (e.g. "<reasoning>").
#
# template_kwargs
#   Extra keyword arguments forwarded to tok.apply_chat_template().
#   Qwen3's template has an `enable_thinking` flag (default True).  When True
#   the template itself injects <think>…</think> around the assistant content,
#   so if the expert answer already contains <think>…</think> you would get a
#   doubled block.  Setting enable_thinking=False tells the template to pass
#   the assistant content through verbatim — which is what we want, because we
#   are replaying the expert's full answer including the think block exactly as
#   it was written.
#
# assistant_prefix_in_prompt
#   Some templates append tokens to the prompt that are part of the assistant
#   turn header (e.g. Qwen3 appends "<|im_start|>assistant\n<think>\n" when
#   enable_thinking=True).  With enable_thinking=False the prompt ends at
#   "<|im_start|>assistant\n", which is what we want: the first generated
#   token should be "<think>" from our think_text, not a second one from the
#   template.

def get_model_config(model_name: str) -> dict:
    """Return model-specific settings for template formatting."""
    name = model_name.lower()

    if "qwen3" in name or ("qwen" in name and "qwen2" not in name):
        return {
            "think_open":  "<think>",
            "think_close": "</think>",
            # Disable the built-in thinking wrapper so our think_text is not
            # wrapped a second time by the template.
            "template_kwargs": {"enable_thinking": False},
        }

    # MedGemma, Llama-3, DeepSeek-R1 distills, and most other models:
    # their templates do not have an enable_thinking flag, so no extra kwargs.
    return {
        "think_open":  "<think>",
        "think_close": "</think>",
        "template_kwargs": {},
    }

MODEL_CFG = get_model_config(MODEL_NAME)

# =============================================================================
# STEP 1 – Build token sequences and assistant masks
# =============================================================================
# Goal:
#   token_sequences  – full token ids fed to the student model:
#                      [question tokens] + [<think> tokens] + [final_answer tokens]
#   assistant_masks  – bool array of same length; True only for final_answer tokens
#                      (the tokens AFTER </think>), because those are the positions
#                      where the student's hidden state encodes its committed answer.
#
# Why we exclude <think> tokens from the mask:
#   Expert answers were generated by a reasoning model and contain a long chain-
#   of-thought inside <think>…</think> (avg ~1 000 tokens, up to ~9 000).  The
#   tokens inside that block are intermediate reasoning — the hidden state there
#   carries no clean "is this answer correct?" signal.  Including them would:
#     • flood the calibrator with irrelevant training positions (~80-98 % noise),
#     • make TP/FP distributions indistinguishable → Fisher discriminant collapses,
#     • cause "only token 0" artifacts or silent failures for smaller students.
#
# Tokenization strategy (robust across model families):
#   1. Build prompt_text and full_text via apply_chat_template so that all
#      model-specific special tokens (BOS, turn delimiters, role headers) are
#      inserted correctly.
#   2. Encode both with add_special_tokens=False — the template already added
#      every special token; a second pass would duplicate BOS on Llama/Gemma.
#   3. Locate the think_close marker (</think>) directly in the decoded
#      assistant span rather than encoding think_text in isolation.
#      Encoding in isolation is unreliable because SentencePiece/tiktoken
#      merge decisions are context-sensitive at boundaries (a leading newline
#      can change how the first token of think_text is split), causing an
#      off-by-1 or off-by-2 error in the mask boundary.

path_to_data = "./data/med_dataset_only_test_questions.jsonl"

data_list = []
errors = []

with open(path_to_data, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f, 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data_list.append(json.loads(stripped))
        except json.JSONDecodeError as e:
            errors.append((i, str(e), stripped[:50]))
            break

print(f"Loaded: {len(data_list)} records")
if errors:
    print(f"❌ Failed at line {errors[0][0]}: {errors[0][1]}")
    print(f"   Preview: {repr(errors[0][2])}")

# --------------------------------------------------------------------------- #
# Helper: split expert answer into think and final parts                       #
# --------------------------------------------------------------------------- #

def split_think_answer(full_answer: str, think_close: str = "</think>"):
    """Return (think_text, final_answer_text).

    think_text   – everything up to and including think_close (empty string if
                   no reasoning block is present).
    final_answer – everything after think_close, stripped of leading whitespace.
    """
    idx = full_answer.find(think_close)
    if idx == -1:
        return "", full_answer.strip()
    think_text   = full_answer[: idx + len(think_close)]
    final_answer = full_answer[idx + len(think_close):].strip()
    return think_text, final_answer


def find_think_close_in_ids(
    full_ids:    list,
    prompt_len:  int,
    tok,
    think_close: str = "</think>",
) -> int:
    """Return the number of think tokens inside the assistant span.

    We decode the assistant span token-by-token from the right until we find
    the think_close string, then return how many tokens precede it.

    This is robust to boundary tokenization effects because we never encode
    think_text in isolation — we work entirely within the already-encoded
    full_ids.

    Returns 0 if think_close is not found in the assistant span (i.e. the
    answer has no reasoning block, or think_close was split across the
    prompt/assistant boundary somehow).
    """
    assistant_ids = full_ids[prompt_len:]
    if not assistant_ids:
        return 0

    # Decode the full assistant span and find the character position of think_close
    assistant_text = tok.decode(assistant_ids, skip_special_tokens=False)
    char_idx = assistant_text.find(think_close)
    if char_idx == -1:
        return 0

    # The think portion in text is assistant_text[:char_idx + len(think_close)].
    # Re-encode that substring to count how many tokens it corresponds to.
    think_portion_text = assistant_text[: char_idx + len(think_close)]
    think_ids = tok.encode(think_portion_text, add_special_tokens=False)
    think_len = len(think_ids)

    # Safety: clamp to the actual assistant span length
    return min(think_len, len(assistant_ids))


def build_token_sequence_and_mask(
    tok,
    question:     str,
    think_text:   str,
    final_answer: str,
    model_cfg:    dict,
) -> tuple:
    """Return (full_ids, mask).

    full_ids – list[int] : complete token sequence for the student model.
    mask     – list[bool]: True only at final_answer token positions.
    """
    has_chat_template = (
        hasattr(tok, "apply_chat_template") and tok.chat_template is not None
    )
    think_close      = model_cfg["think_close"]
    template_kwargs  = model_cfg["template_kwargs"]

    if has_chat_template:
        # ---- prompt only (no answer) ------------------------------------
        prompt_msgs = [{"role": "user", "content": question}]
        prompt_text = tok.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        if len(template_kwargs) > 0:
            prompt_text = re.sub(r"<think>.*?</think>\s*$", "", prompt_text, flags=re.DOTALL)
            prompt_text = re.sub(r"<think>\s*$", "", prompt_text)

        # ---- full turn (question + think + final answer) ----------------
        # Combine think_text and final_answer exactly as they appeared in the
        # expert output.  A single newline separator keeps the formatting
        # consistent with how the reasoning model originally generated them.
        if think_text:
            full_answer_text = think_text + "\n" + final_answer
        else:
            full_answer_text = final_answer

        full_msgs = [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": full_answer_text},
        ]
        full_text = tok.apply_chat_template(
            full_msgs,
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )

        # ---- encode both without re-adding special tokens ---------------
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
        full_ids   = tok.encode(full_text,   add_special_tokens=False)

        assistant_len = len(full_ids) - len(prompt_ids)
        if assistant_len <= 0:
            return full_ids, [False] * len(full_ids)

        # ---- locate </think> inside the assistant span ------------------
        # We decode the already-encoded span and search for think_close in
        # text space, then re-encode that prefix to count its tokens.
        # This avoids the boundary-tokenization off-by-N problem that arises
        # when tok.encode(think_text) is called in isolation.
        if think_text:
            think_len = find_think_close_in_ids(
                full_ids, len(prompt_ids), tok, think_close
            )
        else:
            think_len = 0

        final_answer_len = assistant_len - think_len

    else:
        # Fallback for models without a chat template
        prompt_ids       = tok.encode(question,     add_special_tokens=True)
        think_ids_raw    = tok.encode(think_text,   add_special_tokens=False) if think_text else []
        final_ids_raw    = tok.encode(final_answer, add_special_tokens=False)
        full_ids         = prompt_ids + think_ids_raw + final_ids_raw
        think_len        = len(think_ids_raw)
        final_answer_len = len(final_ids_raw)

    # ---- build mask -----------------------------------------------------
    prompt_len = len(full_ids) - think_len - final_answer_len
    mask = (
        [False] * prompt_len       # question / system tokens
        + [True] * think_len      # <think>…</think> — excluded from signal
        + [True]  * final_answer_len  # final answer — the calibrator target
    )

    assert len(mask) == len(full_ids), (
        f"Mask length {len(mask)} != sequence length {len(full_ids)}"
    )

    return full_ids, mask

# --------------------------------------------------------------------------- #
# Build the dataframe                                                          #
# --------------------------------------------------------------------------- #

df = pd.DataFrame(columns=["identifier", "prompts", "token_sequences", "assistant_masks"])
identifiers, questions, token_sequences, assistant_masks = [], [], [], []

skipped = 0
for el in tqdm(data_list, desc="Building sequences"):
    question    = el['messages'][0]['content']
    full_answer = el['messages'][1]['content']

    think_text, final_answer = split_think_answer(
        full_answer, think_close=MODEL_CFG["think_close"]
    )

    if not final_answer:
        skipped += 1
        continue

    full_ids, mask = build_token_sequence_and_mask(
        tok, question, think_text, final_answer, MODEL_CFG
    )

    # Skip sequences that exceed the model's context window
    if len(full_ids) > 10000:
        skipped += 1
        continue

    # Skip samples where the final-answer region is empty after masking
    if not any(mask):
        skipped += 1
        continue

    identifiers.append(el['original_index'])
    questions.append(question)
    token_sequences.append(full_ids)
    assistant_masks.append(mask)

print(f"Kept {len(identifiers)} / {len(data_list)} samples  ({skipped} skipped)")

df["identifier"]      = identifiers
df["prompts"]         = questions
df["token_sequences"] = token_sequences
df["assistant_masks"] = assistant_masks

# =============================================================================
# STEP 2 – Save batches to disk
# =============================================================================

cache_path = f"./results/traces/{MODEL_NAME.split('/')[-1]}/"
utils.assure_path_exists(cache_path)

BATCH_SIZE_SAVE = 2048


num_batches = int(np.ceil(len(df) / BATCH_SIZE_SAVE))
count = 0

for i in trange(num_batches, desc="Saving batches"):
    cache_file = os.path.join(cache_path, f'batch_{i}.pickle')

    batch_contents = defaultdict(list)
    start = i * BATCH_SIZE_SAVE
    end   = min((i + 1) * BATCH_SIZE_SAVE, len(df))
    batch_data = df.iloc[start:end]

    for j in batch_data.index:
        batch_contents['identifier'].append(batch_data.loc[j]['identifier'])
        batch_contents['prompts'].append(batch_data.loc[j]['prompts'])
        batch_contents['token_sequences'].append(batch_data.loc[j]['token_sequences'])
        batch_contents['assistant_masks'].append(batch_data.loc[j]['assistant_masks'])

    batch_contents = dict(batch_contents)
    utils.savepickle(cache_file, batch_contents)
    print(f'Saved {batch_data.shape[0]} samples to {cache_file}')
    count += 1

print("Done step 2 (save batches)!")

# =============================================================================
# STEP 3 – Extract features and early-decode top-k tokens
# =============================================================================
# For each token position in the assistant (final answer) region:
#   features[pos]           = hidden state at the input of lm_head  (dim D)
#   logits[pos]             = model.lm_head(features[pos])          (vocab size V)
#   toks[pos]               = top-50 token ids by softmax(logits)
#   softmax_out_top_ks[pos] = corresponding softmax probabilities
#   logits_out_top_ks[pos]  = corresponding raw logit values
#
# These are compared with token_sequences[pos+1] (the actual next token written
# by the expert) in Step 4 to label each position as TP or FP for the calibrator.

FINAL_ONLY  = False   # extract at every (masked) position, not only the last one
BATCH_SIZE  = 2       # sequences per forward pass (keep low for long sequences)
CACHE_FEATURES = True
EARLY_DECODE   = True
MAX_SEQ_LEN    = 10000
TOP_K          = 50   # number of candidate tokens per position

locations = [
    ('lm_head', 'in'),   # hidden state just before the unembedding matrix
]

extraction_params = {
    'model':        model,
    'tok':          tok,
    'layer_indices': [-1], 
    'locations':    locations,
    'extra_pad':    0,
    'batch_size':   BATCH_SIZE,
    'final_only':   FINAL_ONLY,
    'return_logits': False,
    'verbose':      False,
    'device':       device,
}

for BATCH_FILE in sorted(os.listdir(cache_path)):
    CUSTOM_FILE = os.path.join(cache_path, BATCH_FILE)
    SAVE_PATH   = (
        f"./results/early_decode/traces/{MODEL_NAME.split('/')[-1]}"
        f"/{BATCH_FILE.split('.')[0]}/"
    )
    utils.assure_path_exists(SAVE_PATH)

    ds_dict = utils.loadpickle(CUSTOM_FILE)
    n_seq   = len(ds_dict['token_sequences'])
    n_mini  = int(np.ceil(n_seq / BATCH_SIZE))

    for k in trange(n_mini, desc=f"Extracting {BATCH_FILE}"):
        cache_file = os.path.join(SAVE_PATH, f'batch_{k}.pkl')
        if os.path.exists(cache_file):
            continue

        sl  = slice(k * BATCH_SIZE, (k + 1) * BATCH_SIZE)
        ids   = ds_dict['identifier'][sl]
        seqs  = ds_dict['token_sequences'][sl]
        masks = ds_dict['assistant_masks'][sl]

        if any(len(s) > MAX_SEQ_LEN for s in seqs):
            continue

        # ------------------------------------------------------------------ #
        # Extract hidden states at lm_head input for every masked position.  #
        # cache_tok_features returns a dict:                                  #
        #   {'lm_head-in': [tensor(L_0, D), tensor(L_1, D), ...]}            #
        # where L_i is the number of True positions in masks[i].             #
        # ------------------------------------------------------------------ #
        features = extraction.cache_tok_features(
            tok_sequences=seqs,
            **extraction_params,
        )

        cache_contents = {
            'identifier':     ids,
            'token_sequences': seqs,
            'assistant_masks': masks,
        }

        if CACHE_FEATURES:
            cache_contents['features'] = features

        if EARLY_DECODE:
            # ---------------------------------------------------------------- #
            # early_decoding applies model.lm_head to each per-position        #
            # feature vector and returns the top-k results.                    #
            #                                                                  #
            # tks                – top-k token ids   shape (L_i, TOP_K)        #
            # softmax_out_top_ks – softmax scores     shape (L_i, TOP_K)       #
            # logits_out_top_ks  – raw logits         shape (L_i, TOP_K)       #
            # ---------------------------------------------------------------- #
            tks, softmax_out_top_ks, logits_out_top_ks = \
                generate.early_decoding(model, features, top_k=TOP_K)

            cache_contents['toks']               = tks
            cache_contents['softmax_out_top_ks'] = softmax_out_top_ks
            cache_contents['logits_out_top_ks']  = logits_out_top_ks

        utils.savepickle(cache_file, cache_contents)
        utils.empty_cache()
        del cache_contents, features

print("Done step 3 (feature extraction + early decoding)!")

# =============================================================================
# STEP 4 – Build per-token AI calibrators
# =============================================================================
# For each unique predicted token T:
#   - True-positive  set S+,T : positions where student predicted T AND
#                               the expert's next token was also T  (mask=True, match)
#   - False-positive set S-,T : positions where student predicted T BUT
#                               the expert's next token was something else
#
# TokenCorrecter fits a Fisher linear discriminant between S+,T and S-,T in the
# lm_head-input feature space, then computes the provable bounds from the paper.

ED_PATH  = f"./results/early_decode/traces/{MODEL_NAME.split('/')[-1]}"
ED_FILES = utils.path_all_files(ED_PATH, file_suffix='.pkl')

# ---- Step-3 extraction parameters mirrored here for the softmax analysis ----
target_tokens      = None   # None → use all tokens found in the data
temperature        = 1.0
top_k_conf         = 1      # we compare the top-1 prediction against the truth
normalise          = True
normalise_top_k    = 20
entropy_top_k      = 20
entropy_limit      = None
softmax_limit      = None
max_samples_per_batch = 20  # per file; controls calibrator training set size

output_path = (
    f"./results/confidence/extract_confidence/{MODEL_NAME.split('/')[-1]}"
)
# --- accumulate per-token files from all early-decode batches ----------------
count = 0
for file in tqdm(ED_FILES, desc='Processing files'):
    _ = generate.process_single_file_extraction(
        file,
        target_tokens,
        layer_names=None,
        temperature=temperature,
        top_k=top_k_conf,
        normalise=normalise,
        normalise_top_k=normalise_top_k,
        entropy_top_k=entropy_top_k,
        entropy_limit=entropy_limit,
        softmax_limit=softmax_limit,
        max_samples_per_batch=max_samples_per_batch,
        output_dir=output_path,
        verbose=False,
    )
    count += 1

print("Done step 4a (per-token file accumulation)!")

# --- fit one TokenCorrecter per token ----------------------------------------
TOKENS = np.unique([
    int(el.split("_")[-1].split(".")[0])
    for el in os.listdir(os.path.join(output_path, 'lm_head-in'))
    if el.endswith(".pt") or el.endswith(".pkl")
])
RES_PATH   = f"./results/calibrator/{MODEL_NAME.split('/')[-1]}/"
TOKEN_PATH = f"./results/confidence/extract_confidence/{MODEL_NAME.split('/')[-1]}/lm_head-in/"

if not os.path.exists(RES_PATH):
    os.makedirs(RES_PATH)

n_built  = 0
n_failed = 0

for TOKEN in tqdm(TOKENS, desc='Building calibrators'):
    save_file = os.path.join(RES_PATH, f'token_{TOKEN}.pkl')
    if os.path.exists(save_file):
        continue   # already built in a previous run

    TOKEN_FILES = list(set([
        os.path.join(TOKEN_PATH, el).replace(".pt", ".pkl")
        for el in os.listdir(TOKEN_PATH)
        if el.endswith(".pt")
        and int(el.split('_')[-1].replace('.pkl', '').replace('.pt', '')) == TOKEN
    ]))

    if not TOKEN_FILES:
        continue

    try:
        merges_contents = generate.extract_token_files(
            token_files=TOKEN_FILES,
            sample_limit=20000,
            verbose=True,
        )
        # Require at least 2 samples in each class (S+,T and S-,T) for Fisher
        n_tp = int(np.sum( merges_contents['batch_masks']))
        n_fp = int(np.sum(~merges_contents['batch_masks']))

        if n_tp < 2 or n_fp < 2:
            print(
                f"Token {TOKEN}: skipping — TP={n_tp}, FP={n_fp} "
                f"(need ≥2 in each class for Fisher discriminant)"
            )
            n_failed += 1
            continue

        calibrator = switch.TokenCorrecter(
            data=merges_contents['batch_features'],
            masks=merges_contents['batch_masks'],
            verbose=True,
        )
        calibrator.eval_both()
        calibrator.save_cache(save_file)

        utils.empty_cache()
        del calibrator
        n_built += 1

    except Exception as exc:
        print(f"Error building calibrator for token={TOKEN}: {exc}")
        n_failed += 1

print(f"Done step 4b (calibrator fitting)!  built={n_built}  failed/skipped={n_failed}")