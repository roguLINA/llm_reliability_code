## DEPENDENCIES #####################################################
import numpy 
import sys

if not hasattr(numpy, '_core'):
    import numpy.core as core
    sys.modules['numpy._core'] = core
    numpy._core = core


import os
import sys
import numpy as np

parent_dir = os.path.dirname(os.getcwd())
sys.path.append(parent_dir)

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
print(torch.__version__)
print(torch.__file__)
print("Number of available GPUs:", torch.cuda.device_count())
print("Current GPU index:", torch.cuda.current_device())
print("GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))

import argparse

from tqdm import tqdm
from collections import Counter, defaultdict
import time

import torch
from util import utils, generate

## PATHS & PARAMETERS ##############################################

parser = argparse.ArgumentParser(
        description='Extract information from cached model outputs')

parser.add_argument('--ed_path', type=str, required=True,
        help='Path to directory containing cached model outputs')

parser.add_argument('--target_tokens', type=int, nargs='+', default=None,
        help='list of token integers to extract features for')
parser.add_argument('--coverage_file', type=str, default=None, 
        help='file containing target tokens')

parser.add_argument('--output_path', type=str, default='./results/tmp/',
        help='Path to save extracted scores')

parser.add_argument('--temperature', type=float, default=1.0,
        help='temperature to adjust scores (default: 1, no adjustment)')
parser.add_argument('--top_k', type=int, default=1,
        help='top-k scores to extract from model outputs')

parser.add_argument('--normalise_top_k', type=int, default=20, 
        help='top_k scores to renormalise over (default: 20)')
parser.add_argument('--normalise', type=int, default=1,
        help='renormalise top_k scores')
parser.add_argument('--entropy_top_k', type=int, default=20,
        help='calculate entropy of top_k scores')

parser.add_argument('--entropy_limit', type=float, default=None,
        help='extract only samples with entropy below this limit (default: None, extract all)')
parser.add_argument('--softmax_limit', type=float, default=None,
        help='extract only samples with (1-softmax) below this limit (default: None, extract all)')

parser.add_argument('--max_samples_per_batch', type=int, default=None,
    help='max number of samples to extract per batch (default: all)')

parser.add_argument('--max_files', type=int, default=None,
        help='Maximum number of files to process (for debugging)')

parser.add_argument('--seed', type=int, default=42,
        help='Seed for random number generation (default: 42)')

args = parser.parse_args()

# seeding
utils.set_seed(args.seed)

# boolean parameters
args.normalise = bool(args.normalise)

# ensure output directory exists
utils.assure_path_exists(args.output_path)

# find target tokens
if not (args.coverage_file is None or args.coverage_file == "None"):
    args.target_tokens = utils.loadjson(args.coverage_file)['covered']

ed_files = utils.path_all_files(args.ed_path, file_suffix='.pkl')
print(f'Found {len(ed_files)} files')


## PROCESSING #######################################################


count = 0

for file in tqdm(ed_files, desc='Processing files:'):

    _ = generate.process_single_file_extraction(
            file, 
            args.target_tokens,
            layer_names=None,
            temperature= args.temperature,
            top_k = args.top_k,
            normalise = args.normalise,
            normalise_top_k = args.normalise_top_k,
            entropy_top_k = args.entropy_top_k,
            entropy_limit = args.entropy_limit,
            softmax_limit = args.softmax_limit,
            max_samples_per_batch = args.max_samples_per_batch,
            output_dir = args.output_path,
            verbose = False
        )

    count += 1

    if args.max_files is not None:
        if count > args.max_files:
            print(f'Stopping after processing {count} files')
            break

