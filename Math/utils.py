import os
import copy 

import torch
import numpy as np
import random as rn

from transformers import AutoModelForCausalLM, AutoTokenizer

from typing import List, Optional
from collections import deque, defaultdict, Counter


class Namespace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


MODEL_ALIASES = {
    "gpt-j-6b":               "EleutherAI/gpt-j-6b",
    "gpt2":                   "gpt2",
    "gpt2-xl":                "gpt2-xl",
    "qwen-2.5-math-1.5b":     "Qwen/Qwen2.5-Math-1.5B",
    "llama-2-7b-chat":        "meta-llama/Llama-2-7b-chat-hf",
    "llama-3.1-8b":           "meta-llama/Meta-Llama-3.1-8B",
    "llama-3.1-8b-it":        "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama-3.2-1b":           "meta-llama/Llama-3.2-1B",
    "llama-3.2-3b":           "meta-llama/Llama-3.2-3B",

    # state space models
    "mamba-1.4b":             "state-spaces/mamba-1.4b-hf",

    # reasoning models
    "deepseek-r1-qwen-1.5b":  "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-r1-llama-8b":   "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-r1-qwen-8b":    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "qwen-3-0.6b":            "Qwen/Qwen3-0.6B",
    "qwen-3-1.7b":            "Qwen/Qwen3-1.7B",
    "qwen-3-8b":              "Qwen/Qwen3-8B",
    "qwen-3-8b-base":         "Qwen/Qwen3-8B-Base",
    "phi-4-mini-reasoning":   "microsoft/Phi-4-mini-reasoning",

    # diffusion llms
    "llada-8b-it":            "GSAI-ML/LLaDA-8B-Instruct",
    "llada-8b":               "GSAI-ML/LLaDA-8B-Base",
}


def load_tok(model_name="gpt2-xl"):
    """ 
    Load tokenizer from transformers package

    Args:
        model_name (str, optional): Model name, either alias or full name 

    Returns:
        AutoTokenizer: Tokenizer object
    """
    from transformers import AutoTokenizer

    if model_name in MODEL_ALIASES:
        huggingface_name = MODEL_ALIASES[model_name]
    else:
        huggingface_name = model_name

    if model_name.startswith('llava'):
        tok = AutoTokenizer.from_pretrained(
            huggingface_name, revision='main', trust_remote_code=True)
    else:
        tok = AutoTokenizer.from_pretrained(huggingface_name)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    if model_name == 'phi-4-mini-reasoning':
        tok.eos_token = '<|end|>'
        tok.eos_token_id = tok.encode(tok.eos_token)[0]
        print('Replaced EOS token for', model_name)

    return tok


def load_model_tok(
        model_name = "gpt2-xl", 
        torch_dtype = torch.float16, 
        device = 'cuda',
        device_map = None
    ):
    """ 
    Load model and tokenizer from transformers package

    Args:
        model_name (str, optional): Model name, either alias or full name 
        torch_dtype (torch.dtype, optional): Torch data type. Defaults to torch.float16.
        device (str, optional): Device to load the model on. Defaults to 'cuda'.
        
    Returns:
        model: Loaded model
        tok: Loaded tokenizer
    """
    
    if device.startswith('cuda'): device_map = device #"auto"
    
    if model_name == 'mamba-1.4b':

        from transformers import MambaForCausalLM

        model_name = 'state-spaces/mamba-1.4b-hf'
        model = MambaForCausalLM.from_pretrained(model_name)
        tok = AutoTokenizer.from_pretrained(model_name)

    elif model_name == 'llama-3.2-11b-vision':

        from transformers import MllamaForConditionalGeneration, AutoProcessor

        model_id = "meta-llama/Llama-3.2-11B-Vision"

        model = MllamaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype = torch_dtype,
            device_map = device_map
        )
        processor = AutoProcessor.from_pretrained(model_id)
        return model, processor

    elif model_name == 'llava-v1.5-7b':

        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path

        model_path = "liuhaotian/llava-v1.5-7b"

        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path = model_path,
            model_base = None,
            torch_dtype = torch_dtype,
            model_name = get_model_name_from_path(model_path)
        )
        # return model, tokenizer, image_processor, context_len
        return model, tokenizer

    elif model_name == 'mplug-owl2-llama2-7b':

        from mplug_owl2.model.builder import load_pretrained_model
        from mplug_owl2.mm_utils import get_model_name_from_path

        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path, 
            None, 
            model_name, 
            load_8bit = False, 
            load_4bit = False, 
            torch_dtype = torch_dtype,
            device = device
        )
        return model, tokenizer, image_processor, context_len

    elif model_name == 'blip2-opt-2.7b':

        from transformers import Blip2Processor, Blip2Model
        
        processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        model = Blip2Model.from_pretrained(
            "Salesforce/blip2-opt-2.7b", 
            torch_dtype = torch_dtype
        )
        return model, processor

    elif model_name.startswith('llada'):

        from transformers import AutoTokenizer, AutoModel

        huggingface_name = MODEL_ALIASES[model_name]

        tok = AutoTokenizer.from_pretrained(
            huggingface_name, revision='main', trust_remote_code=True)

        model = AutoModel.from_pretrained(
            huggingface_name, 
            revision='main', 
            trust_remote_code=True, 
            torch_dtype=torch.bfloat16
        ).to(device)

        return model, tok

    else:

        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_name in MODEL_ALIASES:
            huggingface_name = MODEL_ALIASES[model_name]
        else:
            huggingface_name = model_name

        model = AutoModelForCausalLM.from_pretrained(
            huggingface_name,
            torch_dtype = torch_dtype,
            device_map = device_map,
           # local_files_only=True,
        )
        tok = load_tok(model_name)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    if device is not None:
        model = model.to(device)

    return model, tok


def load_activation(activation_name):
    """ Load activation function from transformers package
    """
    from transformers import activations

    if activation_name.lower() == "gelu":
        activation = activations.NewGELUActivation()
    elif activation_name.lower() == "gelu_org":
        activation = activations.GELUActivation()
    elif activation_name.lower() == "silu":
        activation = activations.silu
    elif activation_name.lower() == "relu":
        activation = activations.ACT2CLS['relu']()
    else:
        raise AssertionError("Activation not supported:", activation_name)
    return activation


def assure_path_exists(path, create=True, out=True):
    """Checks if path exists, if not then create the corresponding path

    Args:
        path (str): folder path or dir path 
        create (bool, optional): create path if it does not exist. Defaults to True.
    """
    if path is None: return None

    if not (path.endswith('/') or path.endswith('\\')):
        path = path + '/'

    if not os.path.exists(path):
        if create:
            os.makedirs(path)
            if out: print("PATH CREATED:", path)
        else:
            if out: print("PATH DOES NOT EXIST:", path)
    else:
        if out: print("PATH EXISTS:", path)


def delete(path, out=True):
    """ delete a specific file/path
    """
    if os.path.isfile(path):
        os.remove(path)
        if out: print('Deleted file:', path)
    elif os.path.isdir(path):
        import shutil
        shutil.rmtree(path)
        if out: print('Deleted directory (with contents):', path)
    else:
        if out: print('Unable to delete:', path)


def file_as_folder(file_path, filetype='.pickle'):
    """ Create a folder for a file 
    """
    base_dir = os.path.dirname(file_path)
    base_file = os.path.basename(file_path)

    folder_name = base_file.split(filetype)[0] + '/'
    folder_path = os.path.join(base_dir, folder_name)
    assure_path_exists(folder_path)

    return folder_path


def path_all_files(path, file_suffix=None, file_prefix=None):
    """ list of files in all subdirectories
    """
    list_of_files = os.listdir(path)
    all_files = list()
    for item in list_of_files:
        p = os.path.join(path, item)
        if os.path.isdir(p):
            all_files = all_files + path_all_files(p)
        else:
            all_files.append(p)

    if file_suffix is not None:
        all_files = [f for f in all_files if f.endswith(file_suffix)]

    if file_prefix is not None:
        all_files = [f for f in all_files if f.startswith(file_prefix)]
        
    return all_files



def savepickle(file_name, data):
    """ Save dict as pickle file
    """
    import pickle
    with open(file_name, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
def loadpickle(file_name):
    """ Load pickle file as dict
    """
    import pickle
    
    if str(file_name).endswith('.gz'):
        import gzip
        with gzip.open(file_name, 'rb') as handle:
            data = pickle.load(handle)
    else:
        with open(file_name, 'rb') as handle:
            data = pickle.load(handle)
    
    return data

def loadjson(file_name):
    import json
    with open(file_name, 'r') as f:
        json_content = json.load(f)
    return json_content


def savejson(file_name, data):
    import json
    with open(file_name, 'w') as f:
        json.dump(data, f)
        
def loadjsonl(json_file):
    """Load a jsonl file into a list of dictionaries.
    """
    import json

    all_lines = []
    with open(json_file) as f:
        for line in f.readlines():
            line = json.loads(line.strip())
            all_lines.append(line)
    return all_lines


def load_from_cache(file_path, verbose=False, allow_fail=True):
    """ Function ot load a cached pickle file 
    """
    if os.path.isfile(file_path):

        try:
            if verbose: print('Loading fcloud from cache...')
            cache_contents = loadpickle(file_path)
            return cache_contents
        except:
            if allow_fail: raise AssertionError('Load cache fail:', file_path)

    else:
        if allow_fail: raise AssertionError('File not found:', file_path)
    return None


def comp(item1, item2, out=False, cfn=False, to_list=False):
    """ Efficient Comparison between two sequences
    """
    item1 = set(item1)
    item2 = set(item2)
    both = item1.intersection(item2)
    only1 = item1 - item2
    only2 = item2 - item1
    if out:
        print('No. of items only in variable 1: ', len(only1))
        print('No. of items only in variable 2: ', len(only2))
        print('No. of items both variable 1 & 2:', len(both))

    if to_list:
        only1 = list(only1)
        only2 = list(only2)
        both  = list(both)

    if cfn:
        assert len(both)==0
    else:
        return only1, only2 , both


def shuffle(*arrays, **kwargs):
    from sklearn.utils import shuffle
    return shuffle(*arrays, **kwargs)

def shuffle_list(l):
    if type(l)!=list: l = list(l)
    rn.shuffle(l)
    return l

def generate_mask(list1, list2):
    """ Generate mask of list 1 by contents of list 2
    """
    # import numpy as np
    mask = np.zeros(len(list1))
    for i in range(len(list2)):
        indices = np.where(list1==list2[i])[0]
        mask[indices] = 1
    return np.array(mask, dtype=bool)

def generate_loc(list1, list2, inverse=False, verbose=0):
    """ Generate locations of list 2 items in list 1
    """    
    # convert lists to numpy arrays
    list1 = np.array(list1)
    list2 = np.array(list2)

    locs = []
    for i in range(len(list2)):  
        indices = np.where(list1==list2[i])[0]
        if len(indices)>1:
            print('Found multiples of', list2[i])
        locs.append(indices[0])

    if inverse:
        all_locs = np.arange(len(list1))
        o1, o2, bt = comp(all_locs, locs)
        return np.array(list(o1), dtype=int)
        
    return np.array(locs, dtype=int)


def filter_for_selection(dictionary, boolean_mask):
    """ Filter dictionary for boolean mask
    """
    for key in dictionary:
        if type(dictionary[key]) == list:
            dictionary[key] = np.array(dictionary[key])[boolean_mask]
        elif type(dictionary[key]) == np.ndarray:
            dictionary[key] = dictionary[key][boolean_mask]            
    return dictionary



def find_torch_module_by_name(model, name):
    """
    Find the module with a specified name within a given model

    Based on oliver-sutton/staining
    """
    for mod_name, module in model.named_modules():
        if name == mod_name:
            return module
    raise ValueError(f'Unable to find module with name {name} in model')


def find_torch_name_by_module(model, module):
    """
    Find the name of module within a given torch model

    Based on oliver-sutton/staining
    """
    for mod_name, mod in model.named_modules():
        if mod == module:
            return mod_name
    raise ValueError(f'Unable to find module {module} in model')


def find_torch_module(model, module_or_name):
    """
    Get a pair ``(module_name, module)``.
    If the name of a module is given, it will attempt
    to find the named module within ``model``.
    If a module itself is given, it will attempt to
    find the name of that module within ``model``.

    Based on oliver-sutton/staining
    """
    import torch 
    
    if isinstance(module_or_name, str):
        return find_torch_module_by_name(model, module_or_name)
    elif isinstance(module_or_name, torch.nn.Module):
        return find_torch_name_by_module(model, module_or_name)

    raise ValueError(f'Cannot extract module and name from {module_or_name}')


def centre_and_normalize(t, c):
    centred = t - c
    normed = centred / torch.norm(centred, dim=-1, keepdim=True)
    return normed

def norm_to_sphere(tensor):
    return tensor / torch.norm(tensor, dim=-1, keepdim=True)


def typeI_to_sphere(tensor, norm_learnables):
    """ Project back to sphere for type I MLP component (e.g. from models gpt2-xl and gpt-j)
    """
    if (tensor is None) or (norm_learnables is None): return tensor

    if len(tensor.shape) == 1:
        d = len(tensor)
    else:
        d = tensor.shape[1]

    if type(tensor) == np.ndarray:
        return (copy.deepcopy(tensor) - norm_learnables['norm_bias'].cpu().numpy() ) \
            / np.sqrt(d) / norm_learnables['norm_weight'].cpu().numpy()
    else:
        return (torch.clone(tensor) - norm_learnables['norm_bias']) \
            / np.sqrt(d) / norm_learnables['norm_weight']
            

def typeII_to_sphere(tensor, norm_learnables):
    """ Project back to sphere for type II MLP component (e.g. from models gemma and llama-2)
    """
    if (tensor is None) or (norm_learnables is None): return tensor

    if len(tensor.shape) == 1:
        d = len(tensor)
    else:
        d = tensor.shape[1]

    if type(tensor) == np.ndarray:
        return copy.deepcopy(tensor) / norm_learnables['norm_weight'].cpu().numpy() / np.sqrt(d)
    else:
        return torch.clone(tensor) / norm_learnables['norm_weight'] / np.sqrt(d)


def calculate_response(features, w, b=None):
    """ Basic function to calculate response of features given weights and biases
    """
    response = torch.matmul(features, w.half())
    if b is not None:
        response += b

    try:
        response = response.cpu().float().item()
    except:
        response = response.cpu().float().numpy()

    return response


def construct_detector(tau, centre=None, Delta=10, theta=0.005):
    """ Construct detector for a given centre and tau
    """
    if centre is not None:
        raise AssertionError('Centre not supported yet')

    else:

        alpha = Delta / theta

        # find weights and biases in spherical space
        w = alpha * tau
        b = alpha * (theta - torch.matmul(tau, tau))

    return w, b

def construct_detectors(taus, centre=None, Delta=10, theta=0.005):

    if centre is not None:
        raise AssertionError('Centre not supported yet')

    else:

        alpha = Delta / theta

        # find weights and biases in spherical space
        ws = alpha * taus
        bs = alpha * (theta - torch.diag(torch.matmul(taus, taus.T)))

    return ws, bs   


def empty_cache(verbose=False):

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if verbose: print("GPU cache cleared successfully")
    else:
        if verbose: print("No GPU available to clear cache")


def sliding_window(lst, window_size):
    """
    Convert a list into a list of sliding windows of specified size.
    """
    # Check if window size is valid
    if window_size <= 0:
        raise ValueError("Window size must be positive")
    if window_size > len(lst):
        raise ValueError("Window size cannot be larger than list length")
    
    # Create sliding windows
    result = []
    for i in range(len(lst) - window_size + 1):
        window = lst[i:i + window_size]
        result.append(window)
    
    return result


def find_lvs(features, centre=None, normalise=True):
    """ Find the least variance direction for a set of feature vectors (torch.Tensor)
    """
    # find unique features
    features = torch.unique(features, dim=0).float()
    if len(features)<features.shape[1]:
        raise AssertionError('Number of features less than dimensions!')

    # find (or define) the centre
    if centre is None: centre = torch.mean(features, dim=0)
    centre = centre.float()

    # centre the features by subtracting the mean
    centered_features = features - centre

    # calculate the covariance matrix
    C = torch.matmul(centered_features.T, centered_features) / (features.shape[0] - 1)

    # compute least variance direction
    v = torch.matmul(
        torch.linalg.inv(C),
        centre
    )
    if normalise: v = v /torch.norm(v)
    return v, centre



def counter(l):
    return dict(Counter(l))


def find_indices_for_sequences(target_tok_seqs, windowed_sequences, verbose=False):

    sequence_locs = []


    for i, s in enumerate(target_tok_seqs):

        found = False
        
        for j, w in enumerate(windowed_sequences):
            
            if s == w:
                if verbose: print('Found target sequence in windowed sequences', i)
                sequence_locs.append(j)
                found = True
                break
        
        if not found:
            sequence_locs.append(None)

    return sequence_locs


def set_seed(seed):
    """ Set random seed for reproducibility
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rn.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        

def merge_dicts(dicts):
    """ Merge a dict of dictionaries into a single dictionary
    """
    merged_dict = defaultdict(list)

    for k in dicts:
        for q in dicts[k]:
            merged_dict[q].append(dicts[k][q])

    for k in merged_dict:
        if type(merged_dict[k][0]) in [list, np.ndarray]:
            merged_dict[k] = np.concatenate(merged_dict[k])
        else:
            merged_dict[k] = torch.vstack(merged_dict[k])

    # convert defaultdict to dict
    merged_dict = dict(merged_dict)

    return merged_dict


def get_file_size(file_path, verbose=True):
    """ Get file size and convert bytes to human readable format
    """
    size_bytes = os.path.getsize(file_path)
    iter_size = copy.deepcopy(size_bytes)

    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if iter_size < 1024.0:
            if verbose: print(f"{iter_size:.2f} {unit}")
            verbose = False
        iter_size /= 1024.0

    return size_bytes


def zero_after_EOS_token(preds, EOS_token, PAD):
    """
    Find the first occurrence of EOS_token in a 1D tensor and set all subsequent elements to 0.
    
    Args:
        tensor: 1D torch.Tensor
        
    Returns:
        Modified tensor with elements after first '2' set to 0
    """
    # Create a copy to avoid modifying the original tensor
    result = preds.clone()
    
    # Find indices where tensor equals 2
    EOS_token_indices = torch.where(preds == EOS_token)[0]
    
    # If no 2 is found, return original tensor
    if len(EOS_token_indices) == 0:
        return result
    
    # Get the index of the first occurrence of 2
    first_EOS_token_idx = EOS_token_indices[0]
    
    # Set all elements after the first 2 to 0
    if first_EOS_token_idx + 1 < len(result):
        result[first_EOS_token_idx + 1:] = PAD
    
    return result