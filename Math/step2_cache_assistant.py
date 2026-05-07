# import required elements

import sys
import os

# getting the name of the directory where the this file is present.
current = os.path.dirname(os.path.realpath(__file__))

# Getting the parent directory name where the current directory is present.
parent = os.path.dirname(current)

# adding the parent directory to the sys.path.
sys.path.append(parent)

import numpy as np
from tqdm import tqdm

from util import utils
from util import extraction
from util import generate

from dataclasses import dataclass

# Describe structure
@dataclass
class Arguments:
    model: str = "qwen-3-8b"
    dataset: str = 'oasst-top1'
    split: str = None
    custom_file: str = None
    custom_name: str = None
    batch_size: int = 8
    max_num_batches: int = None
    cache_features: bool = True
    final_only: bool = False
    early_decode: bool = False
    save_path: str = './results/'
    
args = Arguments()
# Set not default values
args.dataset = 'custom'
args.cache_features = True
args.early_decode = True

## Processing of one file
def processor(args: Arguments):
    
    # args.save_path = os.path.join(args.save_path, save_name + '/')
    utils.assure_path_exists(args.save_path)
    
    ## LOAD DATA #######################################################
    
    model, tok = utils.load_model_tok(args.model)

    if args.dataset == 'oasst-top1':
        
        from dsets import oasst
    
        ds_dict = oasst.load_oasst_top1_split(tok, split=args.split)
    
    elif args.dataset == 'custom':
        if args.custom_file is None:
            raise ValueError("Custom file must be specified for custom dataset.")
        ds_dict = utils.loadpickle(args.custom_file)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    
    lens = [len(x) for x in ds_dict['token_sequences']]
    sort_indices = np.argsort(lens)
    
    for key in ds_dict:
        sorted_values = [ds_dict[key][i] for i in sort_indices]
        ds_dict[key] = sorted_values
    
    
    ## PROCESSING #######################################################
    
    locations = [
        ('lm_head', 'in'),
    ]
   
    extraction_params = {
        'model': model,
        'tok': tok,
        'layer_indices': [], #layer_indices,
        'locations': locations,
        'extra_pad': 0,
        'batch_size': 8,
        'final_only': args.final_only,
        'return_logits': False,
        'verbose': False
    }
    
    num_batches = int(np.ceil(len(ds_dict['token_sequences']) / args.batch_size))
    
    if args.max_num_batches is not None:
        num_batches = min(num_batches, args.max_num_batches)
    
    for k in tqdm(range(num_batches)):
    
        cache_file = os.path.join(args.save_path, f'batch_{k}.pkl')
        if os.path.exists(cache_file):
            continue
    
        prompts = ds_dict['prompts'][k * args.batch_size:(k + 1) * args.batch_size]
        token_sequences = ds_dict['token_sequences'][k * args.batch_size:(k + 1) * args.batch_size]
        assistant_masks = ds_dict['assistant_masks'][k * args.batch_size:(k + 1) * args.batch_size]
    
        features = extraction.cache_tok_features(
            tok_sequences = token_sequences,
            **extraction_params
        )
        cache_contents = {
            'prompts': prompts,
            'token_sequences': token_sequences,
            'assistant_masks': assistant_masks,
        }
        if args.cache_features:
    
            cache_contents['features'] = features
    
        if args.early_decode:
    
            tks, softmax_out_top_ks, logits_out_top_ks = \
                generate.early_decoding(model, features, top_k=50)
    
            cache_contents['toks'] = tks
            cache_contents['softmax_out_top_ks'] = softmax_out_top_ks
            cache_contents['logits_out_top_ks'] = logits_out_top_ks
    
        utils.savepickle(cache_file, cache_contents)

        utils.empty_cache()
        del cache_contents, features

# main loop
for batch in range(0, 72):
    args.custom_file = f'./data/batch_{batch}.pickle'
    args.save_path = f'./results/pkls/{batch}/'
    processor(args)