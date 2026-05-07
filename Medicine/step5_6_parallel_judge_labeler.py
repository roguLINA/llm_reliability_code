"""
Medical Answer Judge Labeler
============================
Reads a CSV/JSONL/Parquet/Pickle file with columns:
  - prompt        : the question
  - expert_text   : answer from the big/expert model
  - student_text  : answer from the small/student model

For each row, a judge LLM labels critical spans in BOTH answers independently.

Output is a JSONL file — one object per row — with highlights for both answers.

Supported judge providers
-------------------------
  anthropic  — claude-opus-4-5, claude-sonnet-4-5, claude-haiku-4-5, ...
  openai     — gpt-4o, gpt-4o-mini, o3-mini, ...
  deepseek   — deepseek-chat, deepseek-reasoner, ...
  qwen       — qwen-plus, qwen-max, qwen-turbo, ...
  together   — any Together AI model
  fireworks  — any Fireworks AI model
  (or pass --openai-base for any other OpenAI-compatible endpoint)

Usage examples
--------------
python judge_labeler.py --input data.pkl  --judge anthropic/claude-sonnet-4-5 --key sk-ant-...
python judge_labeler.py --input data.pkl  --judge deepseek/deepseek-chat      --key sk-...
python judge_labeler.py --input data.pkl  --judge openai/gpt-4o               --key sk-...

# Free via OpenRouter (no credit card):
python judge_labeler.py --input data.pkl \
    --judge openai/deepseek/deepseek-chat-v3-0324:free \
    --key sk-or-... \
    --openai-base https://openrouter.ai/api/v1

# Process only first 50 rows, resume if interrupted:
python judge_labeler.py --input data.pkl --judge deepseek/deepseek-chat --key sk-... \
    --n 50 --out labels.jsonl --resume

Install:
    pip install anthropic openai pandas pyarrow tqdm
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterator

# ── Provider registry ─────────────────────────────────────────────────────────
PROVIDERS = {
    "anthropic":   (None,                                                "ANTHROPIC_API_KEY"),
    "openai":      (None,                                                "OPENAI_API_KEY"),
    "openrouter":  ("https://openrouter.ai/api/v1",                      "OPENROUTER_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1",                  "HF_TOKEN"),
    "deepseek":    ("https://api.deepseek.com/v1",                       "DEEPSEEK_API_KEY"),
    "qwen":        ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "together":    ("https://api.together.xyz/v1",                       "TOGETHER_API_KEY"),
    "fireworks":   ("https://api.fireworks.ai/inference/v1",             "FIREWORKS_API_KEY"),
}

# ── Judge system prompt ───────────────────────────────────────────────────────
# SYSTEM_PROMPT = """\
# You are a precise annotation judge for science and medicine questions.

# Your task is to read a question and a model-generated answer, then identify spans
# of text that are SEMANTICALLY PIVOTAL — meaning that changing or removing them
# would either reverse the meaning, lead to the wrong conclusion, or cause a
# clinically/scientifically dangerous error.

# This includes:
#   - Direction words that could be flipped: "increase" vs "decrease",
#     "inhibits" vs "activates", "proximal" vs "distal"
#   - A key quantity, threshold, or comparison ("above pH 7", "half-life of 8 days")
#   - The logical hinge of an argument ("because", "therefore", "however")
#   - A negation that inverts meaning ("not", "except", "unlikely")
#   - A specific named entity the answer hinges on (drug name, enzyme, gene)

# Do NOT highlight bare answer labels like "answer D" or "option C" in isolation —
# highlight the reasoning or concept that justifies the choice instead.
# If the answer contains only a bare label with no reasoning, return an empty
# highlights list and note this in the summary.

# Return ONLY a valid JSON object (no markdown fences, no extra text):
# {
#   "highlights": [
#     {
#       "span":   "<exact substring copied character-for-character from the answer>",
#       "type":   "<one of: decision | reasoning | conclusion | caution | mechanism>",
#       "reason": "<one sentence explaining why this span is critical>"
#     }
#   ],
#   "summary": "<2-3 sentence summary of what is most critical in this answer>"
# }

# Type definitions:
#   decision   - a clinical or scientific action to take or avoid
#   reasoning  - a pivotal logical step that drives the conclusion
#   conclusion - the final answer or diagnosis
#   caution    - a risk, contraindication, or warning
#   mechanism  - a biological/pharmacological mechanism being explained

# Rules:
#   * Highlight every span that is semantically pivotal — neither more nor less.
#   * Do not add spans to reach a minimum count.
#   * Do not drop spans to stay under a maximum count.
#   * A very short answer may have 1-2 highlights; a long reasoning chain may have more.
# """
SYSTEM_PROMPT = """\
You are a precise annotation judge for science and medicine questions.

Your task is to read a question and a model-generated answer, then identify spans
of text that are SEMANTICALLY PIVOTAL — meaning that changing or removing them
would either reverse the meaning, lead to the wrong conclusion, or cause a
clinically or scientifically dangerous error.

The questions come from a broad range of domains:
  - Molecular and cell biology (mechanisms, pathways, organelles, proteins)
  - Genetics and genomics (mutations, inheritance, sequencing, gene regulation)
  - Physiology and anatomy (organ systems, hormones, homeostasis)
  - Neuroscience (synapses, neurotransmitters, brain function)
  - Ecology and evolution (selection, population dynamics, symbiosis)
  - Clinical medicine (diagnosis, treatment, surgical indications, patient management)
  - Pharmacology (drug targets, mechanisms of action, resistance)
  - Research methods (PCR, sequencing, microscopy, assays)
  - Healthcare systems and policy (EHR, public health, technology)

Semantically pivotal spans include:
  - Direction or magnitude words whose reversal flips the answer:
    "increase" vs "decrease", "inhibits" vs "activates", "proximal" vs "distal"
  - A negation that inverts the meaning of a claim:
    "not", "except", "unlikely", "absent"
  - A specific named entity the answer critically depends on:
    a drug name, enzyme, gene, pathway, or anatomical structure
  - A key quantity, threshold, or relationship:
    "above pH 7", "half-life of 8 days", "binds competitively"
  - The clause that eliminates a distractor in NOT/incorrect/except questions:
    the reasoning that rules out a wrong option, not just the option letter

Do NOT highlight:
  - Bare answer labels in isolation ("answer D", "option C") — highlight the
    reasoning or concept that justifies the choice instead
  - Connector words alone ("because", "therefore", "however") — highlight the
    clause they introduce if that clause is pivotal, not the connector itself
  - Background or contextual sentences that do not affect the correctness of
    the answer if removed

If the answer contains only a bare label with no reasoning, return an empty
highlights list and note this in the summary.

Return ONLY a valid JSON object (no markdown fences, no extra text):
{
  "highlights": [
    {
      "span":   "<exact substring copied character-for-character from the answer>",
      "type":   "<one of: decision | reasoning | conclusion | caution | mechanism | elimination>",
      "reason": "<one sentence explaining why changing this span would make the answer wrong>"
    }
  ],
  "summary": "<2-3 sentence summary of what is semantically pivotal in this answer>"
}

Type definitions:
  decision    - a clinical, surgical, or scientific action to take or avoid
  reasoning   - a pivotal logical step that drives the conclusion
  conclusion  - the final answer or diagnosis, expressed as a concept not a letter
  caution     - a risk, contraindication, warning, or negation that prevents a wrong action
  mechanism   - a biological, pharmacological, or molecular mechanism the answer hinges on
  elimination - reasoning that rules out a wrong option (critical for NOT/incorrect/except questions)

Rules:
  * "span" must be an exact character-for-character substring of the answer text
  * Highlight every span that is semantically pivotal — neither more nor less
  * Do not add spans to reach a minimum count
  * Do not drop spans to stay under a maximum count
  * A short answer may have 1-2 highlights; a long reasoning chain may have more
  * Spans may overlap; that is fine
  * Do NOT include any text outside the JSON object
"""

# ══════════════════════════════════════════════════════════════════════════════
# Text cleaning
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Strip common chat-template artifacts and thinking-block prefixes so the
    judge sees only the actual answer text.

    Handles patterns visible in the dataframe screenshot:
      - <think>\\n...\\n</think>  explicit thinking blocks (expert_text)
      - user\\n<prompt repeated>  chat-template prefix    (student_text)
    """
    if not isinstance(text, str):
        return ""

    # Remove <think>...</think> blocks (including unclosed ones)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*",          "", text, flags=re.DOTALL)

    # Remove chat-template role prefixes ("user\n", "assistant\n", etc.)
    text = re.sub(r"^(system|user|assistant|human|model)\s*\n", "", text, flags=re.IGNORECASE)

    # Collapse excessive blank lines and strip edges
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# Judge backends
# ══════════════════════════════════════════════════════════════════════════════

class AnthropicJudge:
    def __init__(self, model: str, api_key: str):
        try:
            import anthropic
        except ImportError:
            sys.exit("pip install anthropic")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def label(self, question: str, answer: str) -> dict:
        parts = []
        if question:
            parts.append(f"Question:\n{question}")
        parts.append(f"Answer to analyze:\n{answer}")
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            temperature=0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "\n\n".join(parts)}],
        )
        return _parse_json(msg.content[0].text)


class OpenAIJudge:
    def __init__(self, model: str, api_key: str, base_url=None):
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("pip install openai")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def label(self, question: str, answer: str) -> dict:
        parts = []
        if question:
            parts.append(f"Question:\n{question}")
        parts.append(f"Answer to analyze:\n{answer}")
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1500,
            temperature=0,
            seed=123,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": "\n\n".join(parts)},
            ],
            response_format={"type": "json_object"},
        )
        return _parse_json(resp.choices[0].message.content)


def _parse_json(raw: str) -> dict:
    # Strip thinking blocks that some models (Qwen3, DeepSeek-R1) emit before JSON
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*",          "", cleaned, flags=re.DOTALL)
    # Strip markdown fences
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    if not cleaned:
        raise ValueError(
            "Model returned an empty response after stripping think blocks. "
            "This usually means the model used all its tokens on reasoning "
            "before producing JSON. Try increasing --max-tokens."
        )
    return json.loads(cleaned)


def build_judge(judge_str: str, key_flag: str, openai_base: str):
    if "/" not in judge_str:
        sys.exit(
            f"--judge must be  provider/model-name\n"
            f"Built-in providers: {', '.join(PROVIDERS)}\n"
            f"Example: deepseek/deepseek-chat"
        )
    provider, model = judge_str.split("/", 1)
    provider = provider.lower()

    base_url, env_var = PROVIDERS.get(provider, (openai_base or None, "OPENAI_API_KEY"))
    if openai_base:
        base_url = openai_base

    key = key_flag or os.environ.get(env_var, "") or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        sys.exit(f"No API key for '{provider}'. Pass --key or set {env_var}.")

    if provider == "anthropic":
        return AnthropicJudge(model, key)
    return OpenAIJudge(model, key, base_url=base_url)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading  (.pkl / .csv / .jsonl / .json / .parquet / .xlsx)
# ══════════════════════════════════════════════════════════════════════════════

REQUIRED_COLS = {"prompt", "expert_text", "student_text"}


def load_dataframe(path: str):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pip install pandas")

    ext = Path(path).suffix.lower()
    if ext in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True)
    elif ext == ".json":
        df = pd.read_json(path)
    elif ext in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)  # fallback

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        sys.exit(
            f"Input file is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}\n"
            f"Required: {sorted(REQUIRED_COLS)}"
        )
    return df


def iter_rows(df, max_n):
    for i, (idx, row) in enumerate(df.iterrows()):
        if max_n is not None and i >= max_n:
            break
        yield int(idx), row.to_dict()


# ══════════════════════════════════════════════════════════════════════════════
# Output helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_done_ids(out_path: str) -> set:
    done = set()
    if Path(out_path).exists():
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        if "row_id" in obj:
                            done.add(obj["row_id"])
                    except Exception:
                        pass
    return done


def append_result(out_path: str, result: dict):
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Labeling
# ══════════════════════════════════════════════════════════════════════════════

def call_judge(judge, question: str, answer: str, retries: int) -> dict:
    for attempt in range(retries + 1):
        try:
            return judge.label(question, answer)
        except Exception as e:
            if attempt < retries:
                wait = 2 ** attempt
                print(f"\n    error: {e} — retrying in {wait}s ...")
                time.sleep(wait)
            else:
                return {"error": str(e), "highlights": [], "summary": ""}
    return {}


def run(args):
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False

    judge = build_judge(args.judge, args.key, args.openai_base)
    df    = load_dataframe(args.input)

    total = min(len(df), args.n) if args.n else len(df)
    print(f"Loaded {len(df)} rows — will process {total}.")

    done_ids = load_done_ids(args.out) if args.resume else set()
    if done_ids:
        print(f"Resuming — {len(done_ids)} rows already done, skipping them.")

    stats = {"labeled": 0, "skipped": 0, "errors": 0}
    rows  = iter_rows(df, max_n=args.n)
    it    = tqdm(rows, total=total, desc="Labeling") if use_tqdm else rows

    for row_id, row in it:
        if row_id in done_ids:
            stats["skipped"] += 1
            continue

        question      = str(row.get("prompt", "")).strip()
        expert_clean  = clean_text(str(row.get("expert_text",  "")))
        student_clean = clean_text(str(row.get("student_text", "")))

        if not expert_clean and not student_clean:
            stats["skipped"] += 1
            continue

        # Label expert answer
        expert_label = {}
        if expert_clean:
            expert_label = call_judge(judge, question, expert_clean, args.retries)
            if "error" in expert_label:
                stats["errors"] += 1

        # Label student answer
        student_label = {}
        if student_clean:
            student_label = call_judge(judge, question, student_clean, args.retries)
            if "error" in student_label:
                stats["errors"] += 1

        result = {
            "row_id": row_id,
            "judge":  args.judge,
            "prompt": question,

            "expert_text":       expert_clean,
            "expert_highlights": expert_label.get("highlights", []),
            "expert_summary":    expert_label.get("summary", ""),

            "student_text":       student_clean,
            "student_highlights": student_label.get("highlights", []),
            "student_summary":    student_label.get("summary", ""),
        }
        if "error" in expert_label:
            result["expert_error"] = expert_label["error"]
        if "error" in student_label:
            result["student_error"] = student_label["error"]

        append_result(args.out, result)
        stats["labeled"] += 1

        if args.delay > 0:
            time.sleep(args.delay)

    print("\n── Done ──────────────────────────────────────")
    print(f"  Rows labeled : {stats['labeled']}")
    print(f"  Rows skipped : {stats['skipped']}")
    print(f"  API errors   : {stats['errors']}")
    print(f"  Output       : {args.out}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description=(
            "Label critical spans in expert and student medical answers using a judge LLM.\n"
            "Input must have columns: prompt, expert_text, student_text."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument("--input",  required=True,
                   help="Input file (.pkl / .csv / .jsonl / .json / .parquet / .xlsx)")
    p.add_argument("-n", "--n", type=int, default=None,
                   help="Max rows to process (default: all)")

    p.add_argument("--judge", required=True,
                   help="provider/model  e.g. deepseek/deepseek-chat  or  anthropic/claude-sonnet-4-5")
    p.add_argument("--key",   default="",
                   help="API key (or set env var: ANTHROPIC_API_KEY / DEEPSEEK_API_KEY / etc.)")
    p.add_argument("--openai-base", default="",
                   help="Override base URL (e.g. https://openrouter.ai/api/v1)")

    p.add_argument("--out",    default="labels.jsonl",
                   help="Output JSONL file (default: labels.jsonl)")
    p.add_argument("--resume", action="store_true",
                   help="Skip rows already present in --out (safe to Ctrl-C and restart)")

    p.add_argument("--retries", type=int,   default=3,   help="Retries on API error (default: 3)")
    p.add_argument("--delay",   type=float, default=0.5, help="Seconds between requests (default: 0.5)")

    run(p.parse_args())


if __name__ == "__main__":
    main()