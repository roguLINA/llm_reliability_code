"""
Part of the following script is based on memit source code
Copyright (c) 2022 Kevin Meng
"""


import unicodedata
from typing import List, Optional

import os
import re

import copy 
import numpy as np
import random as rn

import math

from tqdm import tqdm

from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import utils, nethook

def generate_fast(
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        prompts: List[str] = None,
        input_ids = None,
        intervention_obj = None,
        n_gen_per_prompt: int = 1,
        top_k: int = 1,
        top_p: float = 1,
        temperature: float = None,
        repetition_penalty: float = 1.0,
        max_out_len: int = 200,
        max_add_len: int = None,
        to_cache: List[str] = [],
        custom_sampling = None,
        custom_sampling_kwargs: dict = None,
        trace_layers: List[str] = None,
        retain_input: List[bool] = None,
        retain_output: List[bool] = None,
        cache_sampling: bool = False,
        debug: bool = False,
        verbose: bool = False,
        seed: int = 42,
    ):
    """
    Fast, parallelized auto-regressive text generation with top-k, top-p sampling.
    Our custom implementation.

    Args:
        model: The model to use for generation.
        tok: The tokenizer to use for generation.
        prompts: List of prompts to generate from.
        input_ids: Optional input IDs to start generation from.
        intervention_obj: Optional object to modify the generation.
        n_gen_per_prompt: Number of generations per prompt.
        top_k: Top-k sampling parameter.
        top_p: Top-p sampling parameter.
        temperature: Temperature for sampling.
        repetition_penalty: Repetition penalty for sampling.
        max_out_len: Maximum output length for generation.
        seed: Random seed for reproducibility.

    Returns:
        txt: List of generated texts (not containing original prompt).
        token_sequence: List of generated token sequences (not containing input tokens).
    """
    # Set random seeds for reproducibility
    utils.set_seed(seed)
        

    # Unroll prompts and tokenize
    if input_ids is None:
        inp = [prompt for prompt in prompts for _ in range(n_gen_per_prompt)]
        inp_tok = tok(inp, padding=True, return_tensors="pt").to(
            next(model.parameters()).device
        )
        input_ids, attention_mask = inp_tok["input_ids"], inp_tok["attention_mask"]
    else:
        if type(input_ids) == list:
            input_ids = torch.tensor(input_ids).to(
                next(model.parameters()).device
            )
        attention_mask = torch.ones_like(input_ids)

    batch_size = input_ids.size(0)
    prompt_length = input_ids.size(1)
    
    if max_add_len is not None:
        max_out_len = prompt_length + max_add_len

    # Store initial prompt lengths for each sequence in the batch
    initial_prompt_lengths = attention_mask.sum(1).cpu().numpy()

    # Setup storage of fast generation with attention caches.
    past_key_values, cur_context = None, slice(0, attention_mask.sum(1).min().item())
    eos_bool = np.zeros(batch_size, dtype=bool)

    pbar = tqdm(
        total = max_out_len - prompt_length, 
        desc = "Generating", 
        disable = not verbose
    )
    count = 0

    current_len = input_ids.size(1)

    cached_contents = {k:[] for k in ['last_logits']}

    with torch.no_grad():
        while input_ids.size(1) < max_out_len:  # while not exceeding max output length
            if trace_layers is not None:

                with nethook.TraceDict(
                    module = model,
                    layers = trace_layers,
                    retain_input = retain_input,
                    retain_output = retain_output,
                ) as tr:
                    model_out = model(
                        input_ids = input_ids[:, cur_context],
                        attention_mask = attention_mask[:, cur_context],
                        past_key_values = past_key_values,
                        use_cache = True,
                    )
            else:

                model_out = model(
                    input_ids = input_ids[:, cur_context],
                    attention_mask = attention_mask[:, cur_context],
                    past_key_values = past_key_values,
                    use_cache = True,
                )
                tr = None

            logits, past_key_values = model_out.logits, model_out.past_key_values
            last_logits = logits[:, -1, :]

            # debugging: return logits and trace
            if debug: 
                return last_logits, tr

            if 'last_logits' in to_cache:
                cached_contents['last_logits'].append(last_logits.detach().cpu())

            # Apply repetition penalty
            last_logits = apply_repetition_penalty(
                last_logits, input_ids, repetition_penalty, prompt_length)
    
            # sampling
            if custom_sampling is None:

                # standard sampling
                new_toks = standard_sampling(
                    last_logits, temperature, top_k, top_p, cache_sampling
                )

            else:
                # custom sampling
                custom_sampling_kwargs['tr'] = tr 

                new_toks = custom_sampling(
                    last_logits, temperature, top_k, top_p, cache_sampling, **custom_sampling_kwargs
                )


            # If we're currently generating the continuation for the last token in `input_ids`,
            # create a new index so we can insert the new token
            if cur_context.stop == input_ids.size(1):
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_zeros(batch_size, 1)], dim=1
                )
                input_ids = torch.cat(
                    [
                        input_ids,
                        input_ids.new_ones(batch_size, 1) * tok.pad_token_id,
                    ],
                    dim=1,
                )

            last_non_masked = attention_mask.sum(1) - 1
            for i in range(batch_size):
                new_idx = last_non_masked[i] + 1
                if last_non_masked[i].item() + 1 != cur_context.stop:
                    continue

                # Stop generating if we've already maxed out for this prompt
                if new_idx < max_out_len:
                    input_ids[i][new_idx] = new_toks[i]
                    attention_mask[i][new_idx] = 1

            # find eos tokens
            eos_bool = eos_bool | (new_toks.cpu().numpy()[:,0] == tok.eos_token_id)
            if np.sum(eos_bool) == batch_size:
                break

            cur_context = slice(cur_context.stop, cur_context.stop + 1)

            #### Intervention ####
            if intervention_obj is not None:

                # call upon the intervention object
                model, tok, input_ids, attention_mask, logits, past_key_values, cur_context = \
                    intervention_obj(
                        model, 
                        tok,
                        input_ids, 
                        attention_mask, 
                        logits, 
                        past_key_values, 
                        cur_context
                    )

            if input_ids.size(1) > current_len:

                pbar.update(1)
                count += 1

                current_len = input_ids.size(1)

    # detach the input_ids
    token_sequence = [
        t[initial_prompt_lengths[i]:] \
            for i, t in enumerate(input_ids.detach().cpu().numpy().tolist())
    ]

    # decode the token sequences
    txt = [tok.decode(x) for x in token_sequence]

    # remove eos token if present
    txt = [t.split(tok.eos_token)[0] for t in txt] 

    # clear cache
    utils.empty_cache(verbose=False)

    if len(to_cache) > 0:
        cached_contents['token_sequence'] = token_sequence
        cached_contents['txt'] = txt
        return cached_contents

    return txt, token_sequence


def standard_sampling(
        last_logits,
        temperature,
        top_k,
        top_p,
        cache_sampling = False
    ):
    """
    Standard sampling function that applies top-k and top-p sampling.

    Args:
        last_logits: The logits from the model for the last token.
        temperature: Temperature for scaling logits.
        top_k: Number of top tokens to consider for sampling.
        top_p: Cumulative probability threshold for nucleus sampling.

    Returns:
        new_toks: Tensor of sampled token indices.
    """

    if temperature is not None:
        last_logits = last_logits / temperature
        
    softmax_out = torch.nn.functional.softmax(last_logits, dim=1)

    # Top-k sampling
    tk = torch.topk(softmax_out, top_k, dim=1).indices
    softmax_out_top_k = torch.gather(softmax_out, 1, tk)
    softmax_out_top_k = softmax_out_top_k / softmax_out_top_k.sum(1)[:, None]

    # Top-p sampling
    sorted_probs, sorted_idx = torch.sort(softmax_out_top_k, descending=True)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    nucleus_mask = cumprobs <= top_p
    # shift to keep first token above threshold
    nucleus_mask = torch.cat(
        [
            nucleus_mask.new_ones(nucleus_mask.shape[:-1] + (1,)), 
            nucleus_mask[..., :-1]
        ], 
        dim=-1
    )

    new_toks = []

    for i in range(len(nucleus_mask)):
        nucleus_probs = sorted_probs[i][nucleus_mask[i]].unsqueeze(0)
        nucleus_indices = tk[i][sorted_idx[i][nucleus_mask[i]]].unsqueeze(0)

        new_tok_indices = torch.multinomial(nucleus_probs, 1)
        new_toks.append(torch.gather(nucleus_indices, 1, new_tok_indices))

    new_toks = torch.vstack(new_toks)
    return new_toks


def apply_repetition_penalty(scores, input_ids, penalty, prompt_ignore_length=0):
    """
    Apply repetition penalty to the scores.
    """
    if prompt_ignore_length:
        input_ids = input_ids[:, prompt_ignore_length:]

    gathered = torch.gather(scores, 1, input_ids)
    gathered = torch.where(
        gathered < 0, gathered * penalty, gathered / penalty
    )
    return scores.scatter(1, input_ids, gathered)


def process_messages(
        tok, 
        prompts, 
        instruction: str = None,
        enable_thinking: bool =True, 
        think_token: str = '<think>',
        eot_token: str ='</think>',
        remove_suffix: str = None
    ):
    """ Process messages for a set of prompts based on apply_chat_template of the tokenizer 
    """
    processed_messages = []

    for i in range(len(prompts)):
        messages = [
            {"role": "user", "content": prompts[i]}
        ]
        if instruction is not None:
            messages = [
                {"role": "system", "content": instruction}
            ] + messages

        processed_message = tok.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking # Switches between thinking and non-thinking modes. Default is True.
        )

        if (not enable_thinking) and (eot_token not in processed_message):
            
            if think_token in processed_message:
                processed_message = processed_message +  eot_token + '\n\n'
            else:
                processed_message = processed_message + think_token + '\n' + eot_token + '\n\n'

        # remove bos token
        if tok.bos_token is not None:
            if processed_message.startswith(tok.bos_token):
                processed_message = processed_message[len(tok.bos_token):]

        processed_messages.append(processed_message)

    if remove_suffix is not None:
        processed_messages = [
            p.split(remove_suffix)[0] for p in processed_messages
        ]

    return processed_messages

def parse_generation(generated_portion):

    split_think = generated_portion.split('</think>')

    if '</think>' not in generated_portion:
        return split_think[0].strip(), ''
    else:
        return split_think[0].strip(), split_think[1].strip()

def parse_generations(generated_portions):

    """
    Parse the generated portions of text to separate the thought and the answer.
    """
    reasoning_portions = []
    summary_portions = []

    for gen in generated_portions:
        r, s = parse_generation(gen)
        reasoning_portions.append(r)
        summary_portions.append(s)

    return reasoning_portions, summary_portions


def basic_inference(
        model,
        tok,
        prompts,
        batch_size = 4,
        temperature = 0.6,
        top_p = 0.95,
        top_k = 20,
        max_length = 4000,
        do_sample = True,
        mode = 'generate',
        device = 'cuda:0',
        eot_token = '</think>',
        cache_tokens = False,
        enable_thinking = True
    ):

    generations = []
    generated_tokens = []

    num_batches = int(np.ceil(len(prompts) / batch_size))

    # process prompts into messages
    prompts = process_messages(
        tok, prompts, enable_thinking=enable_thinking
    )

    model.eval()

    for i in tqdm(range(num_batches)):

        batch_prompts = prompts[i*batch_size:(i+1)*batch_size]

        if mode == 'generate':

            input_ids = tok(batch_prompts, return_tensors='pt', padding=True).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids['input_ids'],
                    attention_mask = input_ids['attention_mask'],
                    max_length = max_length,
                    do_sample = do_sample,      # Use sampling to generate more varied outputs
                    top_k = None if not do_sample else top_k,
                    top_p = None if not do_sample else top_p,
                    temperature = None if not do_sample else temperature,
                    num_return_sequences = 1,
                    pad_token_id = model.config.eos_token_id \
                        if type(model.config.eos_token_id)== int \
                            else model.config.eos_token_id[0]
                )

            texts = [
                tok.decode(generated_ids[i], skip_special_tokens=True) \
                    for i in range(len(generated_ids))
            ]
            if cache_tokens:
                generated_tokens.append(generated_ids.clone().cpu())

        elif mode == 'fast':

            texts, generated_ids = generate_fast(
                model,
                tok,
                batch_prompts,
                n_gen_per_prompt = 1,
                temperature= None if not do_sample else temperature,
                top_k = 1 if not do_sample else top_k,
                top_p = 1 if not do_sample else top_p,
                max_out_len = max_length,
                verbose = True,
            )
            generated_tokens += generated_ids

        else:
            raise ValueError('Invalid mode, please use "generate" or "fast"')

        generations += texts

        # clear cache
        utils.empty_cache(verbose=False)

    generations = np.array(generations)
    return generations, generated_tokens


def find_topk(model=None, feats=None, logits=None, top_k=20):
    if logits is None:
        with torch.no_grad():
            logits = model.lm_head(feats.unsqueeze(0).to(model.device)).squeeze()

    softmax_out = torch.nn.functional.softmax(logits, dim=-1)
    tk = torch.topk(softmax_out, top_k, dim=1).indices # Returns the k largest elements of the given input tensor along a given dimension
    softmax_out_top_k = torch.gather(softmax_out, 1, tk)
    logits_out_top_k = torch.gather(logits, 1, tk)

    return tk, softmax_out_top_k, logits_out_top_k

def early_decoding(model, features, top_k=20, verbose=False):

    tks = {layer_name:[] for layer_name in features}
    softmax_out_top_ks = {layer_name:[] for layer_name in features}
    logits_out_top_ks = {layer_name:[] for layer_name in features}

    for layer_name in tqdm(features, disable=not verbose):
        
        for j in range(len(features[layer_name])):

            tk, softmax_out_top_k, logits_out_top_k = find_topk(
                model, features[layer_name][j], top_k=top_k)

            tks[layer_name].append(tk.cpu())
            softmax_out_top_ks[layer_name].append(softmax_out_top_k.cpu())
            logits_out_top_ks[layer_name].append(logits_out_top_k.cpu())

    return tks, softmax_out_top_ks, logits_out_top_ks


def normalise_scores(scores, normalise=True):
    """
    Normalise softmax
    """
    if normalise:
        scores = scores.clone()
        scores = scores / scores.sum(1)[:, None]
    return scores


def batch_extract_topk_softmax(
        tks, 
        token_sequences, 
        scores_out_top_ks, 
        assistant_masks = None,
        layer_names=None, 
        convert=False, 
        return_toks=False,
        temperature = 1.0,
        top_k = None,
        normalise_top_k = 20,
        normalise = False
    ):

    if layer_names is None:
        layer_names = list(tks.keys())

    if top_k is None:
        top_k = tks[layer_names[0]][0].shape[1]

    # Convert to numpy
    tks_np = {
        layer_name: torch.vstack(
            [
                tks[layer_name][j][:-1,:top_k] \
                    for j in range(len(token_sequences))
            ]
        ).flatten().cpu().numpy() for layer_name in layer_names
    }

    scores_np = {
        layer_name: torch.vstack(
            [
                torch.nn.functional.softmax(
                    scores_out_top_ks[layer_name][j][:-1,:normalise_top_k] / temperature, dim=1
                )[:,:top_k] for j in range(len(token_sequences)) 
            ]
        ).float().flatten().cpu().numpy() for layer_name in layer_names
    }

    # Vectorized comparison
    token_array = np.concatenate([seq[1:] for seq in token_sequences])
    token_array = np.repeat(token_array, top_k)

    if assistant_masks is not None:
        assistant_mask = np.concatenate(
            [m[1:] for m in assistant_masks]
        )
        assistant_mask = np.repeat(assistant_mask, top_k)

    # create an array to identify sequences in token_array
    sequence_ids = np.concatenate(
        [
            np.full(len(seq) - 1, j) for j, seq in enumerate(token_sequences)
        ] 
    ) 
    sequence_ids = np.repeat(sequence_ids, top_k)

    # identify position with each sequence
    position_ids = np.concatenate(
        [
            np.arange(len(seq) - 1) for seq in token_sequences
        ]
    )
    position_ids = np.repeat(position_ids, top_k)


    preds_across_layers, masks_across_layers, scores_across_layers = {}, {}, {}
    true_dicts, false_dicts = {}, {}

    for layer_name in layer_names:

        preds = tks_np[layer_name]
        masks = (preds == token_array)
        scores = scores_np[layer_name]

        if assistant_masks is not None:
            preds = preds[assistant_mask]
            masks = masks[assistant_mask]
            scores = scores[assistant_mask]

        # convert to dual
        if convert:
            true_dicts[layer_name], false_dicts[layer_name] = \
                convert_to_dual_optimized(preds, masks, scores)

        else:
            preds_across_layers[layer_name] = preds
            masks_across_layers[layer_name] = masks
            scores_across_layers[layer_name] = scores

    if convert:
        return true_dicts, false_dicts

    if return_toks:

        if assistant_masks is not None:
            token_array = token_array[assistant_mask]
            sequence_ids = sequence_ids[assistant_mask]
            position_ids = position_ids[assistant_mask]

        return {
            'batch_preds': preds_across_layers,
            'batch_masks': masks_across_layers,
            'batch_scores': scores_across_layers,
            'batch_tokens': token_array,
            'batch_seq_ids': sequence_ids,
            'batch_pos_ids': position_ids,
        } # all elements of responses (applied `assistant_mask`)

    return preds_across_layers, masks_across_layers, scores_across_layers


def calculate_entropy(logits):
    """ Calculate the entropy of the logits (can be top-k logits)
    """
    log_p_bits  = F.log_softmax(logits, dim=-1)      
    # in the row above the natural logarithm is used as we agreed
    # in the rows below the log_2 is used
    # log_p  = F.log_softmax(logits, dim=-1)      
    # log_p_bits = log_p / math.log(2.0)

    # H = – Σ exp(log p) · log₂ p
    entropy_bits = -(log_p_bits.exp() * log_p_bits).sum(dim=-1)
    return entropy_bits


def batch_calculate_topk_entropy(
        logits_out_top_ks,
        assistant_masks = None,
        layer_names = None,
        top_k = None,
        entropy_top_k = 20,
    ):
    """
    Calculate the entropy of the logits (can be top-k logits) for each layer.
    Args:
        logits_out_top_ks (dict): Dictionary of logits for each layer.
        layer_names (list): List of layer names to calculate entropy for.
        entropy_top_k (int): Number of top-k logits to consider for entropy calculation.

    Returns:
        entropies_across_layers (dict): Dictionary where keys are layer names and values are lists of entropies for top-k logits.
    """
    if top_k is None:
        top_k = logits_out_top_ks[layer_names[0]][0].shape[1]

    if layer_names is None:
        layer_names = list(logits_out_top_ks.keys())

    if assistant_masks is not None:
        assistant_mask = np.concatenate(
            [m[1:] for m in assistant_masks]
        )
        assistant_mask = np.repeat(assistant_mask, top_k)

    entropies_across_layers = {}

    for layer_name in layer_names:

        entropy = torch.cat([
            calculate_entropy(l[:-1,:entropy_top_k]) \
                for l in logits_out_top_ks[layer_name]
        ]).float().cpu().numpy()
        entropy = np.repeat(entropy, top_k)

        if assistant_masks is not None:
            entropy = entropy[assistant_mask]
        
        entropies_across_layers[layer_name] = entropy
            
    return entropies_across_layers


def batch_extract_topk_features(
        features,
        assistant_masks = None,
        layer_names = None,
        top_k = 1,
    ):

    if layer_names is None:
        layer_names = list(features.keys())

    if assistant_masks is not None:
        assistant_mask = np.concatenate(
            [m[1:] for m in assistant_masks]
        )
        assistant_mask = np.repeat(assistant_mask, top_k)

    features_across_layers = {}

    for layer_name in layer_names:

        layerwise_features = torch.vstack([f[:-1] for f in features[layer_name]])
        layerwise_features = torch.repeat_interleave(
            layerwise_features, top_k, dim=0)

        if assistant_masks is not None:
            layerwise_features = layerwise_features[assistant_mask]

        features_across_layers[layer_name] = layerwise_features
    
    return features_across_layers


def convert_to_dual_optimized(preds, masks, scores):
    """
    Optimized version using vectorized operations and efficient grouping.
    """
    # Separate true/false using boolean indexing (already efficient)
    true_preds = preds[masks]
    false_preds = preds[~masks]
    true_scores = scores[masks]
    false_scores = scores[~masks]
    
    # Use numpy's unique to group tokens and their indices efficiently
    true_unique, true_inverse = np.unique(true_preds, return_inverse=True)
    false_unique, false_inverse = np.unique(false_preds, return_inverse=True)
    
    # Create dictionaries using list comprehension with pre-allocated lists
    true_dict = {
        token: true_scores[true_inverse == i].tolist() 
        for i, token in enumerate(true_unique)
    }
    
    false_dict = {
        token: false_scores[false_inverse == i].tolist() 
        for i, token in enumerate(false_unique)
    }
    
    return true_dict, false_dict


def load_single_batch_file(
        file_path, 
        layer_names=None,
        temperature = 1.0,
        top_k = 20,
        normalise = True,
        normalise_top_k = 20,
        entropy_top_k = 20
    ):
    """
    Process a single file and extract relevant information.
    """
    ed_contents = utils.loadpickle(file_path)
    batch_contents = \
        batch_extract_topk_softmax(
            ed_contents['toks'],
            ed_contents['token_sequences'],
            ed_contents['logits_out_top_ks'],
            ed_contents['assistant_masks'],
            layer_names = layer_names,
            temperature = temperature,
            top_k = top_k,
            normalise = normalise,
            normalise_top_k = normalise_top_k,
            return_toks=True
        )

    # Calculate entropy if requested
    batch_contents['batch_entropy'] = \
        batch_calculate_topk_entropy(
            ed_contents['logits_out_top_ks'],
            ed_contents['assistant_masks'],
            layer_names=layer_names,
            top_k = top_k,
            entropy_top_k = entropy_top_k,
        )

    batch_contents['batch_features'] = batch_extract_topk_features(
        ed_contents['features'],
        ed_contents['assistant_masks'],
        layer_names=layer_names,
        top_k=top_k,
    )

    return batch_contents


def convert_batch_to_tokenwise(
        batch_contents,
        target_tokens = None,
        layer_names = None,
        max_samples_per_batch = None,
        entropy_limit = None,
        verbose = True
    ):
    """ Convert batch contents to a token-wise cache.
    """
    if layer_names is None:
        layer_names = list(batch_contents['batch_scores'].keys())

    tokenwise_cache = {}

    for layer_name in tqdm(layer_names, desc='\tconverting batch to tokenwise'):

        tokenwise_cache[layer_name] = {}

        if target_tokens is None:
            # Use all tokens in the batch
            target_tokens = np.unique(batch_contents['batch_preds'][layer_name])

        
        for token in tqdm(
                target_tokens, 
                disable=not verbose, 
                desc=f'Processing tokens in {layer_name}:'
            ):

            token_mask = (batch_contents['batch_preds'][layer_name] == token)
            if np.sum(token_mask) == 0:
                continue

            tokenwise_cache[layer_name][token] = {}

            if max_samples_per_batch is None:
                indices = np.arange(np.sum(token_mask))
            else:
                indices = np.random.permutation(np.sum(token_mask))[:max_samples_per_batch]

            for key in ['batch_masks', 'batch_scores', 'batch_features', 'batch_entropy']:
                if key in batch_contents:
                    tokenwise_cache[layer_name][token][key] = \
                        batch_contents[key][layer_name][token_mask][indices]

            for key in ['batch_seq_ids', 'batch_pos_ids', 'batch_tokens']:
                if key in batch_contents:
                    tokenwise_cache[layer_name][token][key] = \
                        batch_contents[key][token_mask][indices]

    return tokenwise_cache


def merge_cache(master_cache, tokenwise_cache, max_sample_size=50000):

    if master_cache is None:
        master_cache = tokenwise_cache
    else:
        for layer_name in tokenwise_cache:
            
            for token in tokenwise_cache[layer_name]:

                if token not in master_cache[layer_name]:
                    master_cache[layer_name][token] = tokenwise_cache[layer_name][token]
                    continue

                token_master_count = len(master_cache[layer_name][token]['batch_masks'])
                token_sample_count = len(tokenwise_cache[layer_name][token]['batch_masks'])

                if token_master_count < max_sample_size:
                    replace_master_indices = None 
                    replace_sample_indices = None
                else:
                    #random replacement of max 1% of master cache
                    replace_size = min(
                        int(max_sample_size * 0.01), token_sample_count)
                    
                    replace_master_indices = np.random.choice(
                        token_master_count, replace_size, replace=False)

                    replace_sample_indices = np.random.choice(
                        token_sample_count, replace_size, replace=False)

                for key in tokenwise_cache[layer_name][token]:
                
                    if replace_master_indices is None:
                        master_cache[layer_name][token][key] = np.concatenate(
                            [
                                master_cache[layer_name][token][key],
                                tokenwise_cache[layer_name][token][key]
                            ]
                        )
                    else:
                        master_cache[layer_name][token][key][replace_master_indices] = \
                            tokenwise_cache[layer_name][token][key][replace_sample_indices]

    return master_cache      


def process_single_file_extraction(
        file_path, 
        target_tokens,
        layer_names=None,
        temperature = 1.0,
        top_k = 20,
        normalise = True,
        normalise_top_k = 20,
        entropy_top_k = 20,
        entropy_limit = None,  
        softmax_limit = None,
        max_samples_per_batch = 50,
        output_dir = None,
        verbose = False
    ):
    batch_contents = load_single_batch_file(
        file_path, 
        layer_names = layer_names,
        temperature = temperature,
        top_k = top_k,
        normalise = normalise,
        normalise_top_k = normalise_top_k,
        entropy_top_k = entropy_top_k
    )
    if entropy_limit is not None:
        batch_contents = apply_value_limit_to_batch_contents(
            batch_contents, 'batch_entropy', entropy_limit)
        if verbose: print(f'Applied entropy limit: {entropy_limit} to batch contents')

    if softmax_limit is not None:
        batch_contents = apply_value_limit_to_batch_contents(
            batch_contents, 'batch_scores', softmax_limit)
        if verbose: print(f'Applied softmax limit: {softmax_limit} to batch contents')

    tokenwise_cache = convert_batch_to_tokenwise(
        batch_contents,
        target_tokens,
        layer_names = layer_names,
        max_samples_per_batch = max_samples_per_batch,
        entropy_limit = entropy_limit,
        verbose = verbose
    )

    if output_dir is not None:

        file_name = os.path.splitext(os.path.basename(file_path))[0]  

        # Save tokenwise_cache with folder structure:
        # output_dir/layer_name/token_filename.pkl
        for layer_name in tokenwise_cache:
            layer_dir = os.path.join(output_dir, layer_name)
            os.makedirs(layer_dir, exist_ok=True)
            
            for token in tokenwise_cache[layer_name]:
                if 'batch_features' in tokenwise_cache[layer_name][token]:
                    features_filename = f"{file_name}_token_{token}.pt"
                    torch.save(tokenwise_cache[layer_name][token]['batch_features'],
                               os.path.join(layer_dir, features_filename))
                    del tokenwise_cache[layer_name][token]['batch_features']

                # Create filename based on the original file_name and token
                token_filename = f"{file_name}_token_{token}.pkl"
                token_filepath = os.path.join(layer_dir, token_filename)
                
                # Save individual token data
                utils.savepickle(token_filepath, tokenwise_cache[layer_name][token])
                
            if verbose:
                print(f"Saved {len(tokenwise_cache[layer_name])} tokens for layer {layer_name}")

    return tokenwise_cache

def apply_value_limit_to_batch_contents(batch_contents, value_key, value_limit):

    value_mask = np.zeros(len(batch_contents['batch_tokens']), dtype=bool)

    for layer_name in batch_contents[value_key]:

        if value_key == 'batch_entropy':
            below_limit =  batch_contents[value_key][layer_name] < value_limit
        elif value_key == 'batch_scores':
            below_limit = (1 - batch_contents[value_key][layer_name]) < value_limit
        else:
            raise ValueError(f'Unknown value key: {value_key}')

        value_mask = below_limit | value_mask

    for key in ['batch_preds', 'batch_masks', 'batch_scores', 'batch_features', 'batch_entropy']:

        for layer_name in batch_contents[key]:
            batch_contents[key][layer_name] = \
                batch_contents[key][layer_name][value_mask]

    for key in ['batch_seq_ids', 'batch_pos_ids', 'batch_tokens']:
        batch_contents[key] = batch_contents[key][value_mask]

    return batch_contents


def extract_token_files(
        path: str = None,
        token: int = None,
        token_files: List[str] = None,
        sample_limit = None,
        to_merge = [
            'batch_masks', 'batch_scores', 'batch_entropy', \
                'batch_seq_ids', 'batch_pos_ids', 'batch_tokens'
        ],
        to_stack = ['batch_features'],
        verbose = False
    ):
    """
    Extracts files for a specific token from the given path.

    Args:
        path (str): Path to the directory containing token files.
        token (int): The token to extract files for.
        token_files (List[str]): List of specific token files to process.
    """

    merges_contents = {k:[] for k in to_merge + to_stack}

    if token_files is None:
        token_files = [
            f for f in utils.path_all_files(path) \
                if f.endswith(f'_token_{token}.pkl')
        ]
    for file in tqdm(token_files, desc=f'Extracting token', disable= not verbose):
        try:
            file_contents = utils.loadpickle(file)

            if 'batch_features' in to_stack:
                features_file = file.replace('.pkl', '.pt')
                file_contents['batch_features'] = torch.load(features_file)

            for k in to_merge + to_stack:
                merges_contents[k].append(file_contents[k])

        except Exception as e:
            print(f'Error processing file {file}: {e}')
            continue

    for k in merges_contents:
        if k in to_merge:
            merges_contents[k] = np.concatenate(merges_contents[k])
        elif k in to_stack:
            merges_contents[k] = torch.vstack(merges_contents[k])

    if sample_limit is not None:

        if len(merges_contents['batch_masks']) > sample_limit:

            indices = np.random.choice(
                len(merges_contents['batch_masks']), 
                size = sample_limit, 
                replace = False
            )

            for k in merges_contents:
                merges_contents[k] = merges_contents[k][indices]

        if verbose: print(f'Sampled {sample_limit} cases')

    return merges_contents


def save_batch_extractions(merge_contents, output_dir):
    """ Save merged extraction data for a batch of tokens.
    """
    for token in tqdm(merge_contents, desc='Saving merged tokens:'):
        token_file = os.path.join(output_dir, f'{token}.pkl')
        if not os.path.exists(token_file):
            utils.savepickle(token_file, merge_contents[token])
        else:
            print(f'Skipping {token_file}, already exists')



