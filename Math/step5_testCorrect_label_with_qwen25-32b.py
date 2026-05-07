# Prepare for import and import
import sys
import os
import numpy as np
from scipy import stats
import torch
from tqdm import tqdm
from itertools import compress
import json

# getting the name of the directory where the this file is present.
current = os.path.dirname(os.path.realpath(__file__))
# Getting the parent directory name where the current directory is present.
parent = os.path.dirname(current)
# adding the parent directory to the sys.path.
sys.path.append(parent)

import utils 

DEVICE_IDX = 2

device = f"cuda:{DEVICE_IDX}"

model, tok = utils.load_model_tok(model_name = "Qwen/Qwen2.5-32B", device=device)

model.generation_config.pad_token_id = tok.pad_token_id

# Load questions
data = utils.loadpickle("from_Nikita.gz")

resultList = []


k = -10
writingStep = 100
shouldWrite = writingStep 
writingBatch = 0

# task by task
for task in tqdm(data):
    # Check existance file
    if not os.path.isfile(f"./labelling_with_qwen25-32b/CheckAnswer_{writingBatch}.pickle"):
        promptTask = task[0]
        expert = task[1]
        small = task[2]
        batch = task[3]
        taskNum = task[4]
        # Form prompt
        prompt = f"""You are evaluating whether two model outputs are the same (present the same answer to problem).
    
        **Large Model answer:**
        {expert}
    
        **Small Model answer:**
        {small}
    
        Your task:
        1. Extract the final answer from each model's summary (look for \\boxed{{...}} format)
        2. Determine if the two answers are equivalent (they may be worded differently but mean the same thing)
        3. Provide your judgment
    
        Please output a JSON object with this format:
        {{
        "match": true or false,
        "large_answer": "extracted answer from large model",
        "small_answer": "extracted answer from small model",
        "reasoning": "brief explanation of your judgment",
        "confidence": "high/medium/low"
        }}
    
        Important:
        - Answers like "B" and "B" are exact matches
        - Answers like "20" and "20.0" are equivalent matches
        - Answers like "$20" and "20 dollars" are equivalent matches
        - Answers like "B" and "C" are NOT matches
        - If you cannot extract a clear answer from either summary, set match to false and explain in reasoning
    
        Output only the JSON object, no additional text."""
    
        messages = [
            {"role": "system", "content": "You are a precise evaluator that judges answer equivalence and outputs structured JSON."},
            {"role": "user", "content": prompt}
        ]
    
        text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tok([text], return_tensors="pt").to(model.device)
    
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512
        )
    
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
    
        response = tok.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
        try:
            result = json.loads(response)
    
            resultList += [[batch, taskNum, result['match'], result['confidence']]]
    
    
        except json.JSONDecodeError as e:
    
            resultList += [[batch, taskNum, 'Error', 'Error']]

    shouldWrite -= 1
    if shouldWrite == 0:
        utils.savepickle(f"./labelling_with_qwen25-32b/CheckAnswer_{writingBatch}.pickle", resultList)
        resultList = []
        writingBatch += 1
        shouldWrite = writingStep 

    k -= 1
    if k == 0:
         break

utils.savepickle(f"./labelling_with_qwen25-32b/CheckAnswer_{writingBatch}.pickle", resultList)
