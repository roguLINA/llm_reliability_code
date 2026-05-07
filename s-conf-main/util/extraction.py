import unicodedata
from typing import List, Tuple, Optional

import os 

import numpy as np

from tqdm import tqdm

import torch

from . import utils, nethook

def adjust_input_attn(tok, batch_sequences, extra_pad=0, device="cuda:0"):

    max_len = max([len(p) for p in batch_sequences])

    if tok.padding_side == 'left':

        input_ids = torch.from_numpy(
            np.array(
                [
                    [tok.pad_token_id]*(max_len - len(p) + extra_pad) + p \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)

        attention_mask = torch.from_numpy(
            np.array(
                [
                    [0]*(max_len - len(p)) + [1]*(extra_pad + len(p)) \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)
        
        # Create prompt_mask: 1 for actual tokens, 0 for extra padding
        prompt_mask = torch.from_numpy(
            np.array(
                [
                    [0]*(max_len - len(p) + extra_pad) + [1]*len(p) \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)

    elif tok.padding_side == 'right':

        input_ids = torch.from_numpy(
            np.array(
                [
                   [tok.pad_token_id]*(extra_pad) + p + [tok.pad_token_id] * (max_len - len(p)) \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)

        attention_mask = torch.from_numpy(
            np.array(
                [
                    [1]*(extra_pad + len(p)) + [0]*(max_len - len(p)) \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)
        
        # Create prompt_mask: 1 for actual tokens, 0 for extra padding
        prompt_mask = torch.from_numpy(
            np.array(
                [
                    [0]*(extra_pad) + [1]*len(p) + [0]*(max_len - len(p)) \
                        for p in batch_sequences
                ], 
                dtype=int
            )
        ).to(device)

    return input_ids, attention_mask, prompt_mask


def extract_multilayer_with_tokens(
        model,
        tok,
        tok_sequences,
        layers,
        batch_size = 8,
        extra_pad = 0,
        retain_input = True,
        retain_output = False,
        final_only = True,
        unnest = False,
        return_logits = False,
        verbose = True,
        device = "cuda:0",
    ):
    """ Multi-layer extraction with sequences of tokens 
    """
    num_batches = int(np.ceil(len(tok_sequences) / batch_size))

    model.eval()
    model = model.to(device)
    for param in model.parameters():
        param.data = param.data.to(device)
    for buffer in model.buffers():
        buffer.data = buffer.data.to(device)

    # If it's a transformer model, also check embeddings
    if hasattr(model, 'embeddings'):
        model.embeddings = model.embeddings.to(device)
    if hasattr(model, 'word_embeddings'):
        model.word_embeddings = model.word_embeddings.to(device)

    to_return_across_layers = {layer:{"in": [], "out": []} for layer in layers}
    cached_logits = [] if return_logits else None

    for i in tqdm(range(num_batches), disable = not verbose):

        batch_sequences = tok_sequences[i*batch_size:(i+1)*batch_size]

        if type(batch_sequences[0])!= list:
            batch_sequences = [list(s) for s in batch_sequences]

        # adjust input and attention mask for extra padding
        input_ids, attention_mask, prompt_mask = adjust_input_attn(tok, batch_sequences, extra_pad=extra_pad, device=device)
        gather_indices = attention_mask.sum(dim=1) - 1

        batch_toks = {
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }
        with torch.no_grad():
            with nethook.TraceDict(
                module = model,
                layers = layers,
                retain_input = retain_input,
                retain_output = retain_output,
            ) as tr:
                logits = model(**batch_toks).logits
                logits = logits.detach().cpu()

            # modify indices for gather function
            if retain_input[0]:

                for layer in layers:
                    try:
                        if type(tr[layer].input) == tuple:
                            tr[layer].input = tr[layer].input[0]
                    except:
                        pass

                gather_indices = gather_indices.unsqueeze(1).expand(
                    -1, tr[layers[0]].input.shape[-1]).unsqueeze(1)

            elif retain_output[0]:

                for layer in layers:
                    try:
                        if type(tr[layer].output) == tuple:
                            tr[layer].output = tr[layer].output[0]
                    except:
                        pass
                    
                gather_indices = gather_indices.unsqueeze(1).expand(
                    -1, tr[layers[0]].output.shape[-1]).unsqueeze(1)
                    

            for j, layer in enumerate(layers):

                if retain_input[j]:
                    if type(tr[layer].input) == tuple:
                        tr[layer].input = tr[layer].input[0]

                    if final_only:
                        to_return_across_layers[layer]["in"].append(
                            torch.gather(tr[layer].input, 1, gather_indices).squeeze().cpu().clone())
                    else:
                        # Extract only features where prompt_mask=1 (excluding extra padding)
                        batch_features = []
                        for b in range(tr[layer].input.shape[0]):
                            # Get indices where prompt_mask=1 for this batch item
                            valid_indices = prompt_mask[b].nonzero(as_tuple=True)[0]
                            # Extract features at valid positions
                            valid_features = tr[layer].input[b, valid_indices, :]
                            batch_features.append(valid_features.cpu().clone())
                        to_return_across_layers[layer]["in"].append(batch_features)

                if retain_output[j]:
                    if type(tr[layer].output) == tuple:
                        tr[layer].output = tr[layer].output[0]

                    if final_only:
                        to_return_across_layers[layer]["out"].append(
                            torch.gather(tr[layer].output, 1, gather_indices).squeeze().cpu().clone())
                    else:
                        # Extract only features where prompt_mask=1 (excluding extra padding)
                        batch_features = []
                        for b in range(tr[layer].output.shape[0]):
                            # Get indices where prompt_mask=1 for this batch item
                            valid_indices = prompt_mask[b].nonzero(as_tuple=True)[0]
                            # Extract features at valid positions
                            valid_features = tr[layer].output[b, valid_indices, :]
                            batch_features.append(valid_features.cpu().clone())
                        to_return_across_layers[layer]["out"].append(batch_features)

            if return_logits:
                for b in range(logits.shape[0]):
                    # Get indices where prompt_mask=1 for this batch item
                    valid_indices = prompt_mask[b].nonzero(as_tuple=True)[0]
                    # Extract logits at valid positions
                    valid_logits = logits[b, valid_indices.cpu(), :]
                    cached_logits.append(valid_logits.cpu().clone())


            # clear cache
            utils.empty_cache(verbose=False)

        # stack batch features
        if final_only:
            for layer in layers:
                for key in to_return_across_layers[layer]: 
                    if len(to_return_across_layers[layer][key]) > 0:
                        to_return_across_layers[layer][key] = torch.vstack(to_return_across_layers[layer][key])
        else:
            # Flatten the list of lists for non-final_only case
            for layer in layers:
                for key in to_return_across_layers[layer]:
                    if len(to_return_across_layers[layer][key]) > 0:
                        flattened = []
                        for batch_list in to_return_across_layers[layer][key]:
                            flattened.extend(batch_list)
                        to_return_across_layers[layer][key] = flattened

        if unnest:
            extractions = {}
            for layer_name in to_return_across_layers:
                if len(to_return_across_layers[layer_name]['in']) != 0:
                    extractions[layer_name + '-in'] = to_return_across_layers[layer_name]['in']
                if len(to_return_across_layers[layer_name]['out']) != 0:
                    extractions[layer_name + '-out'] = to_return_across_layers[layer_name]['out']
            to_return_across_layers = extractions

        if return_logits:
            try:
                to_return_across_layers['logits'] = torch.stack(cached_logits)
            except:
                to_return_across_layers['logits'] = cached_logits

        return to_return_across_layers



def process_locations(locations, layer_indices):
    """
    Process the locations and additional layers to create a list of layer names and their corresponding input/output flags.
    """
    # Initialize lists to store the processed information

    retain_input = []
    retain_output = []

    layer_names = []

    for location in locations:

        if '{}' in location[0]:
            layers = [location[0].format(l) for l in layer_indices]
        else:
            layers = [location[0]]

        if location[1] == 'in':
            retain_input += [True] * len(layers)
            retain_output += [False] * len(layers)
        elif location[1] == 'out':
            retain_input += [False] * len(layers)
            retain_output += [True] * len(layers)
        elif location[1] == 'both':
            retain_input += [True] * len(layers)
            retain_output += [True] * len(layers)
        else:
            raise ValueError(f"Unknown location type: {location[1]}")

        layer_names += layers

    return layer_names, retain_input, retain_output


def cache_tok_features(
        model,
        tok,
        tok_sequences: List[List[int]],
        layer_indices: List[int],
        locations: List[Tuple[str, str]],
        extra_pad = 0,
        batch_size: int = 8,
        final_only: bool = True,
        return_logits = False,
        output_dir: str = None,
        sample_limit: int = 20000,
        verbose: bool = True,
        device: str = "cuda:0",
    ):
    """ Cache tok features for multiple locations in the model

    Args:
        model: The model to extract features from.
        tok: The tokenizer used to encode the prompts.
        tok_sequences: A list of token sequences to extract features from.
        layer_indices: A list of layer indices to extract features from.    
        locations: A list of tuples specifying the locations to extract features from.
            Each tuple should contain a string representing the layer name (with '{}' for layer indices) and a string indicating whether to retain input ('in'), output ('out'), or both ('both').
        extra_pad: Number of extra padding tokens to add to the input sequences.
        batch_size: The batch size for processing the token sequences.
        final_only: If True, only the final token features are retained.
        output_dir: The directory where the cached features will be saved. If None, features will not be cached.
        sample_limit: The maximum number of token sequences to process in each batch. If None, all sequences are processed in one batch.

    
    Locations are in the form of
        ```python
        locations = [
            ('model.layers.{}.mlp', 'in'),
            ('model.layers.{}.self_attn', 'in'),
            ('model.layers.{}.self_attn.q_proj', 'out'),
            ('model.layers.{}.self_attn.k_proj', 'out'),
            ('model.layers.{}.self_attn.v_proj', 'out'),
            ('model.layers.{}.self_attn.o_proj', 'out'),
            ('model.layers.{}.mlp.down_proj', 'in'),
            ('model.lm_head', 'in'),
            ('model.embed_tokens', 'out'),
        ]
        ```
    """
    utils.assure_path_exists(output_dir)

    # find layer names and input/output flags
    layer_names, retain_input, retain_output = \
        process_locations(locations, layer_indices)

    # find number of iterations (to divide list of token sequences)
    num_iters = int(np.ceil(len(tok_sequences) / sample_limit))

    if (output_dir is None) and (num_iters != 1):
        raise ValueError('num_iters > 1 but output_dir is None. \
            Please set output_dir or set num_iters to 1.')

    if output_dir is not None:
        layer_names, retain_input, retain_output = filter_cached_layers(
            output_dir, layer_names, retain_input, retain_output, num_iters, sample_limit)

        if len(layer_names) == 0:
            if verbose: print('Layers already cached')
            return None

    for iter in range(num_iters):

        batch_sequences = tok_sequences[iter*sample_limit:(iter+1)*sample_limit]

        extracted_contents = extract_multilayer_with_tokens(
                model,
                tok,
                batch_sequences,
                layers = layer_names,
                batch_size = batch_size,
                extra_pad = extra_pad,
                retain_input = retain_input,
                retain_output = retain_output,
                final_only = final_only,
                return_logits = return_logits,
                unnest = True,
                verbose = verbose,
                device = device,
            )

        if output_dir is not None:
            save_cached_features(
                output_dir, extracted_contents, batch_sequences, \
                    num_iters, extra_pad,sample_limit, iter, verbose)

    if output_dir is None:
        return extracted_contents



def filter_cached_layers(
        output_dir, layer_names, retain_input, retain_output, num_iters, sample_limit
    ):

    for j, layer_name in enumerate(layer_names):
        if retain_input[j]:

            if (num_iters == 1.0) or (sample_limit is None):
                cache_file = os.path.join(output_dir, layer_name + '-in.pickle')
                complete = os.path.exists(cache_file)
            else:
                complete = True
                for iter in range(num_iters):
                    cache_file = os.path.join(
                        output_dir, layer_name + f'-in-n{sample_limit}-{iter}.pickle')
                    if not os.path.exists(cache_file):
                        complete = False
                        break

            retain_input[j] = not complete

        elif retain_output[j]:

            if (num_iters == 1.0) or (sample_limit is None):
                cache_file = os.path.join(output_dir, layer_name + '-out.pickle')
                complete = os.path.exists(cache_file)
            else:
                complete = True
                for iter in range(num_iters):
                    cache_file = os.path.join(
                        output_dir, layer_name + f'-out-n{sample_limit}-{iter}.pickle')
                    if not os.path.exists(cache_file):
                        complete = False
                        break

            retain_output[j] = not complete

    mask = (np.array(retain_input, dtype=int) + np.array(retain_output, dtype=int)) == 0

    if np.sum(mask) > 0:
        layer_names = np.array(layer_names)[~mask].tolist()
        retain_input = np.array(retain_input)[~mask].tolist()
        retain_output = np.array(retain_output)[~mask].tolist()

    return layer_names, retain_input, retain_output
    

def save_cached_features(
        output_dir, 
        extracted_contents, 
        batch_sequences, 
        num_iters, 
        extra_pad,
        sample_limit = None,
        iter=None,
        verbose = True
    ):
    """ Save extracted features to disk in a cache file
    """
    for layer_name in extracted_contents:
        
        if (num_iters == 1.0) or (sample_limit is None):
            cache_file = os.path.join(
                output_dir, layer_name + '.pickle')
        else:
            cache_file = os.path.join(
                output_dir, layer_name + f'-n{sample_limit}-{iter}.pickle')

        utils.savepickle(cache_file, {
            'features': extracted_contents[layer_name],
            'tok_sequences': batch_sequences,
            'extra_pad': extra_pad,
        })
        
    if verbose: print(f'Cached features')


def load_cached_features(
        cached_path = None,
        return_sequences = False,
        verbose = True,
    ):
    """ Load cached features from a directory 
    """
    cached_files = [f for f in os.listdir(cached_path) if f.endswith('.pickle')]
    cached_files = np.sort(cached_files)

    cached_features = {}
    for file in tqdm(cached_files, disable = not verbose):
        contents = utils.loadpickle(os.path.join(cached_path, file))
        cached_features[file.split('.pickle')[0]] = contents['features']

    if return_sequences:
        tok_sequences = contents['tok_sequences']
        return cached_features, tok_sequences

    return cached_features
