from typing import Any, Literal

import numpy as np
import pandas as pd
import random as rn

from tqdm import tqdm
import re

from datasets import load_dataset


class SimpleOASST_Top1:

    def __init__(self, tok=None, breakpoints = None, split='train'):
        """
        Initialize the SimpleOASST_Top1 dataset loader.
        
        Args:
            split: Dataset split to load, e.g., 'train', 'test'
        """
        self.tok = tok
        self.split = split
        self.breakpoints = breakpoints

        # load the dataset
        self._load()

    def _load(self):
        """
        Load the OpenAssistant Top-1 dataset from HuggingFace.
        """
        ds = load_dataset('OpenAssistant/oasst_top1_2023-08-25', split=self.split)
        self.prompts = ds['text']

        if self.breakpoints is not None:
            self._apply_breakpoint(self.breakpoints)

    def _apply_breakpoint(self, breakpoints):
        """
        Apply breakpoints to the prompts.
        
        Args:
            breakpoints: List of breakpoints for each prompt
            
        Returns:
            List of prompts truncated at the specified breakpoints
        """
        print("Applying breakpoints to prompts...")
        
        assert len(self.prompts) == len(breakpoints), \
            "Number of prompts and breakpoints must match."
        
        self.prompts = [
            self.prompts[i][:breakpoints[i]] \
                for i in range(len(self.prompts)) \
                    if breakpoints[i] is not None
        ]

    def _generate_message(self, idx):
        """
        Generate a messages list for the given index.
        
        Args:
            idx: Index of the prompt to generate
            
        Returns:
            list: The messages list
        """
        return parse_guanacco_to_chat_format(self.prompts[idx])

    def _generate_prompt(self, idx):
        """
        Generate a prompt for the given index in the chat format.
        
        Args:
            tok: Tokenizer object (not used here, but can be used for tokenization)
            idx: Index of the prompt to generate
            
        Returns:
            List[dict]: List of messages in chat format
        """
        prompt = self.tok.apply_chat_template(
            parse_guanacco_to_chat_format(
                    self.prompts[idx]
                ),
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False
        )
        return prompt

    def _generate_assistant_masked(self, idx):

        # Get messages and full formatted prompt
        messages = self._generate_message(idx)
        formatted_prompt = self._generate_prompt(idx)
        full_tokens = self.tok.encode(formatted_prompt, add_special_tokens=True)

        # Initialize mask
        assistant_mask = np.zeros(len(full_tokens), dtype=bool)

        # Decode tokens to text for matching
        full_text = self.tok.decode(full_tokens)

        # Track position in the full text
        current_pos = 0
        
        for msg in messages:
            if msg['role'] == 'assistant':
                # Find where this assistant content appears in the full text
                content = msg['content']
                
                # Find the content in the remaining text
                content_start = full_text.find(content, current_pos)
                if content_start != -1:
                    content_end = content_start + len(content)
                    
                    # Find which tokens correspond to this text range
                    char_count = 0
                    for i, token_id in enumerate(full_tokens):
                        token_text = self.tok.decode([token_id])
                        token_start = char_count
                        token_end = char_count + len(token_text)
                        
                        # Check if this token overlaps with assistant content
                        if token_start < content_end and token_end > content_start:
                            assistant_mask[i] = True
                        
                        char_count = token_end
                        
                        # Stop if we've passed the content
                        if char_count > content_end:
                            break
                    
                    current_pos = content_end

        return full_text, full_tokens, assistant_mask

    def _get_random_assistant_break(self, idx, seed=None):
        """
        Find a random break position within an assistant message in the original prompt.
        
        Args:
            idx: Index of the prompt
            seed: Random seed for reproducibility
            
        Returns:
            int: Character position in self.prompts[idx] where to break, or None if no assistant messages
        """
        if seed is not None:
            rn.seed(seed)
        
        prompt_text = self.prompts[idx]
        
        # Find all assistant message positions in the original text
        assistant_positions = []
        
        # Look for assistant sections
        parts = prompt_text.split('<|im_start|>')
        current_pos = 0
        
        for i, part in enumerate(parts[1:]):  # Skip first empty part
            # Add length of '<|im_start|>' that was removed by split
            if i > 0:
                current_pos += len('<|im_start|>')
            
            if part.startswith('assistant\n'):
                # Find start and end of assistant content
                content_start = current_pos + len('<|im_start|>assistant\n')
                
                # Find where this part ends
                im_end_pos = part.find('<|im_end|>')
                if im_end_pos != -1:
                    content_end = current_pos + len('<|im_start|>') + im_end_pos
                    assistant_positions.append((content_start, content_end))
            
            current_pos += len(part)
        
        if not assistant_positions:
            return None
        
        # Choose random assistant message
        start, end = rn.choice(assistant_positions)
        
        # Find all space positions within this range
        content = prompt_text[start:end]
        space_positions = [i for i, char in enumerate(content) if char == ' ']
        
        if not space_positions:
            return None
        
        # Choose a random space position
        relative_pos = rn.choice(space_positions)
        break_pos = start + relative_pos
        
        return break_pos

    def _generate_breakpoint(self, seed=None):
        """
        Generate a random breakpoint within the assistant message of the prompt.
        
        Args:
            idx: Index of the prompt
            seed: Random seed for reproducibility
            
        Returns:
            int: Character position in self.prompts[idx] where to break, or None if no assistant messages
        """
        breakpoints = [
            self._get_random_assistant_break(idx, seed=seed) \
                for idx in range(len(self.prompts))
        ]
        return breakpoints

    def __len__(self):
        """
        Return the number of prompts in the dataset.
        
        Returns:
            int: Number of examples
        """
        return len(self.prompts)




def parse_guanacco_to_chat_format(text):
    """
    Parse OpenAssistant Guanacco style export format text into 
        HuggingFace chat template format.
    
    Args:
        text: String containing the conversation in OpenAssistant format
        
    Returns:
        List of dictionaries with 'role' and 'content' keys
    """
    messages = []
    
    # Split by message boundaries
    parts = text.split('<|im_start|>')
    
    for part in parts[1:]:  # Skip first empty part
        if '<|im_end|>' in part:
            # Extract role and content
            role_content = part.split('\n', 1)
            if len(role_content) >= 2:
                role = role_content[0].strip()
                content = role_content[1].split('<|im_end|>')[0].strip()
                
                # Map role names if needed
                if role.lower() == 'user':
                    messages.append({"role": "user", "content": content})
                elif role.lower() == 'assistant':
                    messages.append({"role": "assistant", "content": content})
    
    return messages



def load_oasst_top1_split(tok, split='test'):
    """
    Load the OpenAssistant Top-1 dataset for a specific split and generate
    prompts, token sequences, and assistant masks.
    
    Args:
        tok: Tokenizer object
        split: Dataset split to load, e.g., 'train', 'test'

    Returns:
        dict: Dictionary containing prompts, token sequences, and assistant masks
    """

    ds = SimpleOASST_Top1(tok, split=split)

    prompts = []
    tok_sequences = []
    assistant_masks = []

    for i in tqdm(range(len(ds))):

        full_text, full_tokens, assistant_mask = ds._generate_assistant_masked(i)

        prompts.append(full_text)
        tok_sequences.append(full_tokens)
        assistant_masks.append(assistant_mask)

    return {
        'prompts': prompts,
        'token_sequences': tok_sequences,
        'assistant_masks': assistant_masks
    }

    
# Visualize assistant portions using the model-agnostic approach
def visualize_assistant_portions(tok, token_sequence, mask, max_length=None):
    """
    Visualize which parts of the conversation are from the assistant.
    """
    print("Legend: [ASSISTANT TEXT] | regular text\n")
    
    current_text = ""
    was_assistant = False

    if max_length is None:
        max_length = len(token_sequence)
    
    for i in range(min(max_length, len(token_sequence))):
        token_text = tok.decode([token_sequence[i]])
        is_assistant = mask[i]
        
        if is_assistant != was_assistant:
            if current_text:
                if was_assistant:
                    print(f"[{current_text}]", end="")
                else:
                    print(current_text, end="")
            current_text = token_text
            was_assistant = is_assistant
        else:
            current_text += token_text
    
    # Print remaining text
    if current_text:
        if was_assistant:
            print(f"[{current_text}]", end="")
        else:
            print(current_text, end="")
    print("\n")
