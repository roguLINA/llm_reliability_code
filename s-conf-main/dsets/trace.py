
from typing import Any, Literal

import numpy as np
import pandas as pd
import random as rn

from tqdm import tqdm
import re

from datasets import load_dataset



class SimpleSynthetic1SFT:
    """
    A simple dataset class for the SYNTHETIC-1-SFT dataset.
    https://huggingface.co/datasets/PrimeIntellect/SYNTHETIC-1-SFT-Data
    """

    def __init__(
            self,
            model_name: str,
            tok,
            # select_indices: list[int] | None = None,
        ):

        self.model_name = model_name
        self.tok = tok

        # load and process data
        self.ds = load_dataset("PrimeIntellect/SYNTHETIC-1-SFT-Data", split="train")

        # if select_indices is not None:
        #     self.ds = self.ds.select(select_indices)

    def _generate_input_prompt(self, idx: int, tokenize: bool = False) -> (str, str):
        
        processed_qs = self.tok.apply_chat_template(
            [self.ds[idx]['messages'][0]],
            tokenize = tokenize,
            add_generation_prompt=True,
            enable_thinking=True 
        )

        if self.model_name.startswith('qwen'):
            
            processed_message = self.tok.apply_chat_template(
                self.ds[idx]['messages'],
                tokenize = tokenize,
                add_generation_prompt=False,
                enable_thinking=True 
            )

        elif self.model_name.startswith('deepseek'):

            processed_message = processed_qs \
                + self.ds[idx]['messages'][1]['content'].split('<think>')[-1]

            if '<think>\n<think>' in processed_message:
                processed_message = processed_message.replace('<think>\n<think>', '<think>\n')

        else:
            raise ValueError(f'Unknown model {self.model_name}')
        
        identifier = self.ds[idx]['response_id']

        return identifier, processed_qs, processed_message

