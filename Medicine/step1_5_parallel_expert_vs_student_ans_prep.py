# %%
#### =============================================================================
#### EVALUATION DATA PREPARATION
#### =============================================================================
####
#### What this file does
#### -------------------
#### Stage A  Generate student answers
####          The student model (already loaded from main.py) is given each question
####          and produces a free-form answer.  These texts form the student_text
####          column and are the target of evaluation.
####
#### Stage B  Build [prompt, expert_text, student_text, batch, taskNum]
####          Joins generated answers with the original dataset.
####          `batch`   – index of the Step-2 trace batch that contains this sample
####                      (links eval rows back to cached hidden states / calibrators)
####          `taskNum` – original_index from the JSONL (stable across all runs)
####
#### =============================================================================

import os
import re
import sys
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

parent_dir = "../s-conf-main"
sys.path.append(parent_dir)

from util import generate, utils, switch

DEVICE_IDX = 0

"""Code reproducibility."""

import random
import numpy as np
import torch


def fix_seeds(seed_value: int = 42, device: str = "cpu") -> None:
    """Source 'https://forums.fast.ai/t/solved-reproducibility-where-is-the-randomness-coming-in/31628/5'.

    :param seed_value: random state value
    :param device: device for which seeds would be fixed
    """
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

# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_NAME = "google/medgemma-1.5-4b-it"   
# MODEL_NAME = "Qwen/Qwen3-8B"
# MODEL_NAME = "Qwen/Qwen3.5-0.8B"
# MODEL_NAME = "Qwen/Qwen3-0.6B"

MODEL_SHORT    = MODEL_NAME.split('/')[-1]
DATA_PATH      = "./data/med_dataset_only_test_questions.jsonl"
OUTPUT_DIR     = f"./results/eval/{MODEL_SHORT}/"

if not os.path.exists(os.path.join(OUTPUT_DIR, "ckpts")):
    os.makedirs(os.path.join(OUTPUT_DIR, "ckpts"))

# Generation settings for student answers
GEN_BATCH_SIZE  = 4
GEN_MAX_LENGTH  = 10000
GEN_TEMPERATURE = 0.6
GEN_TOP_P       = 0.95
GEN_TOP_K       = 20
GEN_DO_SAMPLE   = False

# Set False so the student gives only a committed answer without re-reasoning.
# The calibrator confidence and entropy features already capture uncertainty from
# the hidden states seen while processing the expert's reasoning in Steps 2-4.
# Set True only if you specifically want to evaluate the student's own reasoning.
ENABLE_THINKING = True

utils.assure_path_exists(OUTPUT_DIR)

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

data_list = []
errors = []

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f, 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data_list.append(json.loads(stripped))
        except json.JSONDecodeError as e:
            errors.append((i, str(e), stripped[:50]))
            break  # Stop at first error to inspect

print(f"Loaded: {len(data_list)} records")
if errors:
    print(f"❌ Failed at line {errors[0][0]}: {errors[0][1]}")
    print(f"   Preview: {repr(errors[0][2])}")

# `[prompt, expert_text, student_text, batch, taskNum]`

df = pd.DataFrame(columns=["taskNum", "prompt", "expert_text"])
identifiers, questions, expert_texts = [], [], []

for el in tqdm(data_list):
    identifiers.append(el['original_index'])
    
    quest, ans = el['messages'][0]['content'], el['messages'][1]['content']
    questions.append(quest)
    expert_texts.append(ans)

df["taskNum"] = identifiers
df["prompt"] = questions
df["expert_text"] = expert_texts
df["batch"] = -1

CHUNK_SIZE = 16
SAVE_EVERY = 16
student_generations = []

for chunk_start in tqdm(range(0, len(df), CHUNK_SIZE), desc='Chunks'):
    chunk_questions = questions[chunk_start : chunk_start + CHUNK_SIZE]

    generations, _ = generate.basic_inference(
        model=model,
        tok=tok,
        prompts=chunk_questions,
        batch_size=GEN_BATCH_SIZE,
        temperature=GEN_TEMPERATURE,
        top_p=GEN_TOP_P,
        top_k=GEN_TOP_K,
        max_length=GEN_MAX_LENGTH,
        do_sample=GEN_DO_SAMPLE,
        mode='generate',
        device=device,
        enable_thinking=ENABLE_THINKING,
    )
    torch.cuda.empty_cache()
    student_generations.extend(generations)
    
    if chunk_start % SAVE_EVERY < CHUNK_SIZE:
        utils.savepickle(os.path.join(OUTPUT_DIR, "ckpts", f"ckpt_{chunk_start}.pickle"), {
            'generations':  student_generations,
            'done_indices': chunk_start,
        })
        print(f"  Checkpoint saved ({chunk_start}/{len(df)} done)")

student_generations

df["student_text"] = student_generations

df[["prompt", "expert_text", "student_text", "batch", "taskNum"]].to_pickle(os.path.join(OUTPUT_DIR, "expert_student_ans.pkl"))

print("Done!")