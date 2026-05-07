import os 
import re
import copy

import numpy as np
import random as rn

import matplotlib.pyplot as plt

from tqdm import tqdm

from . import utils
# from . import evaluation
from . import generate


import torch
import torch.nn as nn

def red_gradient(value):
    """
    Returns a color from light red to dark red based on the input value.
    
    Parameters:
    value (float): A value between 0 and 1, where 0 is light red and 1 is dark red.
    
    Returns:
    str: A color code in hexadecimal.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    # Ensure the value is within the expected range
    value = max(0, min(1, value))
    
    # Define the range of colors from light red to dark red
    cmap = plt.get_cmap("Reds")
    
    # Get the color corresponding to the value
    color = cmap(value)
    
    # Convert the color to hexadecimal format
    color_hex = mcolors.to_hex(color)
    
    return color_hex

def blue_gradient(value: float) -> str:
    """
    Returns a colour from light blue to dark blue based on the input value.

    Parameters
    ----------
    value : float
        A value between 0 and 1, where 0 is light blue and 1 is dark blue.

    Returns
    -------
    str
        A hex colour code (e.g. "#4a80ff").
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    # Clamp the value to the [0, 1] range
    value = max(0.0, min(1.0, value))

    # Use Matplotlib's sequential "Blues" colour-map
    cmap = plt.get_cmap("Blues")

    # Extract the RGBA tuple for this position in the map
    color = cmap(value)

    # Convert to hexadecimal
    return mcolors.to_hex(color)



def create_compact_token_visualization(
        tok, 
        tokens, 
        scores, 
        predictions = None, 
        masks = None, 
        max_tokens=200, 
        decode=True,
        colormap='Blues', #RdYlBu_r
        incorrect_border_color='#dc3545', # Red
        correct_border_color=None,  # None means no border for correct predictions
        vmin=None,  # Minimum value for color scale (None = auto from data)
        vmax=None   # Maximum value for color scale (None = auto from data)
    ):
    """
    Create a compact HTML visualization of tokens with scores, predictions, and correctness indicators.
    Incorrect predictions are shown with a colored border, and hovering shows prediction details.
    
    Args:
        tokens: Array of token IDs (ground truth)
        scores: Array of softmax scores
        predictions: Array of predicted token IDs
        masks: Array of masks (1 if prediction is correct, 0 otherwise)
        tok: Tokenizer to decode tokens
        max_tokens: Maximum number of tokens to display
        decode: if True, tokens are decoded 
        colormap: Matplotlib colormap name for score coloring
        incorrect_border_color: Hex color code for incorrect prediction borders (default: '#dc3545' - red)
        correct_border_color: Hex color code for correct prediction borders (default: None - no border)
        vmin: Minimum value for color scale (default: None - use min of scores)
        vmax: Maximum value for color scale (default: None - use max of scores)
    """
    from IPython.display import HTML
    import matplotlib.colors as mcolors

    if masks is None:
        masks = np.ones_like(tokens, dtype=bool)  # Default to all correct if no masks provided
        print('Warning: No masks provided, assuming all predictions are correct.')
    
    if predictions is None:
        predictions = tokens
        print('Warning: No predictions provided, using ground truth tokens as predictions.')
    
    # Limit the number of tokens if needed
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
        scores = scores[:max_tokens]
        predictions = predictions[:max_tokens]
        masks = masks[:max_tokens]
        truncated = True
    else:
        truncated = False
    
    # Determine the range for normalization
    if vmin is None:
        min_score = np.nanmin(scores)  # Use nanmin to ignore NaN values
    else:
        min_score = vmin
    
    if vmax is None:
        max_score = np.nanmax(scores)  # Use nanmax to ignore NaN values
    else:
        max_score = vmax
    
    # Normalize scores to [0, 1] for coloring
    normalized_scores = np.zeros_like(scores)
    if max_score > min_score:
        # Clip scores to the range [min_score, max_score] before normalizing
        clipped_scores = np.clip(scores, min_score, max_score)
        normalized_scores = (clipped_scores - min_score) / (max_score - min_score)
    else:
        normalized_scores = np.ones_like(scores) * 0.5
    
    # Keep NaN values as NaN in normalized scores
    normalized_scores[np.isnan(scores)] = np.nan
    
    # Get colormap
    cmap = plt.get_cmap(colormap)
    
    accuracy = np.mean(masks) 
    
    # Generate the gradient colors for the legend
    gradient_colors = ', '.join([mcolors.to_hex(cmap(i/100)) for i in range(101)])
    
    # Build HTML
    html_parts = [
        """
        <style>
        .compact-token-viz {
            font-family: 'Courier New', monospace;
            font-size: 12px;
            line-height: 1.3;
            white-space: pre-wrap;
            word-wrap: break-word;
            background-color: #f5f5f5;
            padding: 15px;
            border-radius: 8px;
            margin: 8px 0;
        }
        .ctoken {
            padding: 1px 3px;
            margin: 0.5px;
            border-radius: 2px;
            display: inline-block;
            position: relative;
            cursor: pointer;
            border: 1.5px solid transparent;
        }
        """ + (f"""
        .ctoken.incorrect {{
            border-color: {incorrect_border_color};
            box-shadow: 0 0 3px {incorrect_border_color}66;
        }}
        """ if incorrect_border_color else "") + """
        """ + (f"""
        .ctoken.correct {{
            border-color: {correct_border_color};
            box-shadow: 0 0 3px {correct_border_color}66;
        }}
        """ if correct_border_color else "") + """
        .ctoken:hover::after {
            content: attr(data-info);
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            background-color: #333;
            color: white;
            padding: 3px 6px;
            border-radius: 3px;
            font-size: 10px;
            white-space: nowrap;
            z-index: 1000;
            max-width: 250px;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .compact-legend {
            margin: 6px 0;
            font-family: Arial, sans-serif;
            font-size: 11px;
            display: flex;
            gap: 20px;
            align-items: center;
        }
        .compact-legend-bar {
            width: 150px;
            height: 12px;
            background: linear-gradient(to right, """ + gradient_colors + """);
            border: 1px solid #ddd;
            border-radius: 2px;
        }
        .compact-legend-labels {
            display: flex;
            justify-content: space-between;
            width: 150px;
            margin-top: 2px;
            font-size: 9px;
        }
        .accuracy-info {
            background-color: #e8f4f8;
            padding: 3px 6px;
            border-radius: 3px;
            font-weight: bold;
            font-size: 11px;
        }
        """ + (f"""
        .incorrect-marker {{
            display: inline-block;
            width: 10px;
            height: 10px;
            border: 1.5px solid {incorrect_border_color};
            border-radius: 2px;
            vertical-align: middle;
            margin-right: 3px;
        }}
        """ if incorrect_border_color else "") + """
        </style>
        """
    ]
    
    # Add legend and accuracy info
    html_parts.append(f"""
        <div class="compact-legend">
            <div>
                <div style="font-weight: bold; margin-bottom: 3px;">Score</div>
                <div class="compact-legend-bar"></div>
                <div class="compact-legend-labels">
                    <span>{min_score:.3f}</span>
                    <span>{max_score:.3f}</span>
                </div>
            </div>
            <div class="accuracy-info" style="color: black;">
                Accuracy: {accuracy:.1%}
            </div>
            """ + (f"""
            <div style="font-size: 10px;">
                <span class="incorrect-marker"></span>Incorrect
            </div>
            """ if incorrect_border_color else "") + """
        </div>
    """)
    
    html_parts.append('<div class="compact-token-viz">')
    
    for i, (token_id, score, pred_id, mask, norm_score) in enumerate(zip(tokens, scores, predictions, masks, normalized_scores)):
        if decode:
            # Decode tokens
            token_text = tok.decode([token_id], skip_special_tokens=False)
            pred_text = tok.decode([pred_id], skip_special_tokens=False) if mask == 0 else ""
        else:
            token_text = str(token_id)
            pred_text = str(pred_id)
        # Escape HTML characters
        token_text = token_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        pred_text = pred_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        
        # Replace newlines and tabs for display
        display_text = token_text.replace('\n', '\\n').replace('\t', '\\t')
        pred_display = pred_text.replace('\n', '\\n').replace('\t', '\\t') if pred_text else ""
        
        # Get color
        if np.isnan(norm_score):
            color = '#808080'  # Gray color for NaN values
            text_color = '#ffffff'  # White text on gray background
        else:
            color = mcolors.to_hex(cmap(norm_score))
            # Determine text color based on background brightness
            rgb = mcolors.to_rgb(color)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_color = '#000000' if brightness > 0.5 else '#ffffff'
        
        # Determine correctness
        is_correct = mask == 1
        if is_correct:
            correctness_class = ' correct' if correct_border_color else ''
        else:
            correctness_class = ' incorrect' if incorrect_border_color else ''
        
        # Create hover info
        if np.isnan(score):
            score_str = "N/A"
        else:
            score_str = f"{score:.3f}"
        
        if is_correct:
            hover_info = f"Score: {score_str} | Correct"
        else:
            hover_info = f"Score: {score_str} | Predicted: '{pred_display}'"
        
        html_parts.append(
            f'<span class="ctoken{correctness_class}" '
            f'style="background-color: {color}; color: {text_color};" '
            f'data-info="{hover_info}">{display_text}</span>'
        )
        
        # Add actual newlines where tokens contain them
        if '\n' in token_text:
            html_parts.append('<br>')
    
    html_parts.append('</div>')
    
    if truncated:
        html_parts.append(f'<p style="font-style: italic; color: #666;">Showing first {max_tokens} tokens out of {len(tokens)} total tokens.</p>')
    
    return HTML(''.join(html_parts))

def create_comparative_token_visualizations(
        tok, 
        tokens, 
        scores, 
        entropies,
        model_type,
        normalize_values, 
        predictions=None, 
        masks=None, 
        max_tokens=200, 
        decode=True,
        colormap='Blues', 
        reverse=False,
    ):
    """
    Create a comparative HTML visualization of tokens with scores, predictions, and correctness indicators.
    Incorrect predictions are shown with a colored border, and hovering shows prediction details.
    
    Args:
        tokens: Array of token IDs (ground truth)
        scores: Array of softmax scores
        predictions: Array of predicted token IDs
        masks: Array of masks (1 if prediction is correct, 0 otherwise)
        tok: Tokenizer to decode tokens
        max_tokens: Maximum number of tokens to display
        decode: if True, tokens are decoded 
        colormap: Matplotlib colormap name for score coloring
        incorrect_border_color: Hex color code for incorrect prediction borders (default: '#dc3545' - red)
        correct_border_color: Hex color code for correct prediction borders (default: None - no border)
        vmin: Minimum value for color scale (default: None - use min of scores)
        vmax: Maximum value for color scale (default: None - use max of scores)
        reverse: if True, predicted and ground truth are displayed in reverse way (predictions are shown and ground truth is shown only by mouse)
    """
    from IPython.display import HTML
    import matplotlib.colors as mcolors

    if masks is None:
        masks = np.ones_like(tokens, dtype=bool)  # Default to all correct if no masks provided
        print('Warning: No masks provided, assuming all predictions are correct.')
    
    if predictions is None:
        predictions = tokens
        print('Warning: No predictions provided, using ground truth tokens as predictions.')
    
    # Limit the number of tokens if needed
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
        scores = scores[:max_tokens]
        predictions = predictions[:max_tokens]
        masks = masks[:max_tokens]
        truncated = True
    else:
        truncated = False

    min_score = np.nanmin(scores)  # Use nanmin to ignore NaN values
    min_entropy_score = np.nanmin(entropies)

    max_score = np.nanmax(scores)  # Use nanmax to ignore NaN values
    max_entropy_score = np.nanmax(entropies)
    
    if normalize_values:
    # Normalize scores to [0, 1] for coloring
        normalized_scores = np.zeros_like(scores)
        if max_score > min_score:
            # Clip scores to the range [min_score, max_score] before normalizing
            normalized_scores = (scores - min_score) / (max_score - min_score)
        else:
            normalized_scores = np.ones_like(scores) * 0.5
        
        # Keep NaN values as NaN in normalized scores
        normalized_scores[np.isnan(scores)] = np.nan

        ######################################################################################################
        # Normalize entropy
        normalized_entropies = np.zeros_like(entropies)
        if max_entropy_score > min_entropy_score:
            # Clip entropies to the range [min_entropy_score, max_entropy_score] before normalizing
            normalized_entropies = (entropies - min_entropy_score) / (max_entropy_score - min_entropy_score)
        else:
            normalized_entropies = np.ones_like(entropies) * 0.5
        
        # Keep NaN values as NaN in normalized entropies
        normalized_entropies[np.isnan(entropies)] = np.nan
        ######################################################################################################
    else:
        normalized_scores = scores
        normalized_entropies = entropies
    # Get colormap
    cmap = plt.get_cmap(colormap)
    
    # Calculate accuracy (excluding NaN scores)
    # valid_mask = ~np.isnan(scores)
    accuracy = np.mean(masks) #if np.any(valid_mask) else 0.0
    
    # Generate the gradient colors for the legend
    gradient_colors = ', '.join([mcolors.to_hex(cmap(i/100)) for i in range(101)])
    
    # Build HTML
    html_parts = [
        """
        <style>
        .comparative-token-viz {
            font-family: 'Courier New', monospace;
            font-size: 16px;
            line-height: 1.3;
            white-space: pre-wrap;
            word-wrap: break-word;
            background-color: #f5f5f5;
            padding: 15px;
            padding-left: 100px;
            border-radius: 8px;
            margin: 8px 0;
            color: #333;
        }
        .ctoken {
            padding: 1px 3px;
            margin: 0.5px;
            border-radius: 2px;
            display: inline-block;
            position: relative;
            cursor: pointer;
            color: inherit;
            font-weight: bold;
            border: 4px solid transparent;
        }
        .ctoken:hover::after {
            content: attr(data-info);
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            background-color: #333;
            color: white;
            padding: 3px 6px;
            border-radius: 3px;
            font-size: 12px;
            white-space: nowrap;
            z-index: 1000;
            max-width: 500px;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .comparative-legend {
            margin: 6px 0;
            margin-left: 100px;
            font-family: Arial, sans-serif;
            font-size: 16px;
            display: flex;
            gap: 20px;
            align-items: center;
        }
        .comparative-legend-bar {
            width: 150px;
            height: 16px;
            background: linear-gradient(to right, """ + gradient_colors + """);
            border: 1px solid #ddd;
            border-radius: 2px;
        }
        .comparative-legend-labels {
            display: flex;
            justify-content: space-between;
            width: 150px;
            margin-top: 2px;
            font-size: 12px;
        }
        .accuracy-info {
            background-color: #e8f4f8;
            padding: 3px 6px;
            border-radius: 3px;
            font-weight: bold;
            font-size: 16px;
        }
        /* ENTROPY LEGEND SECTION - ADD THIS */
        .entropy-legend {
            margin-left: 20px;
        }
        .entropy-legend-bar {
            width: 150px;
            height: 16px;
            background: linear-gradient(to right, """ + gradient_colors + """);
            border: 1px solid #ddd;
            border-radius: 2px;
        }
        </style>
        """
    ]
    
    # Add legend and accuracy info
    html_parts.append(f"""
        <div class="comparative-legend">
            <div>
                <div style="font-weight: bold; margin-bottom: 3px;">Score</div>
                <div class="comparative-legend-bar"></div>
                <div class="comparative-legend-labels">
                    <span>{np.nanmin(normalized_scores):.3f}</span>
                    <span>{np.nanmax(normalized_scores):.3f}</span>
                </div>
            </div>
            <div class="entropy-legend">
                <div style="font-weight: bold; margin-bottom: 3px;">Entropy</div>
                <div class="entropy-legend-bar"></div>
                <div class="comparative-legend-labels">
                    <span>{np.nanmin(normalized_entropies):.3f}</span>
                    <span>{np.nanmax(normalized_entropies):.3f}</span>
                </div>
            </div>
            <div class="accuracy-info" style="color: black;">
                Accuracy: {accuracy:.1%}
            </div>
        </div>
    """)
    
    html_parts.append('<div class="comparative-token-viz">')
    
    for i, (token_id, score, pred_id, mask, norm_score, entropy, norm_entropy) in enumerate(zip(tokens, scores, predictions, masks, normalized_scores, entropies, normalized_entropies)):
        if decode:
            if "llm" in model_type.lower() and tok is not None:
                # Decode tokens
                token_text = tok.decode([token_id], skip_special_tokens=False)
                pred_text = tok.decode([pred_id], skip_special_tokens=False) if mask == 0 else ""
            elif "tiny_bf" in model_type.lower():
                import sys
                parent_dir = os.path.join(os.path.dirname(os.getcwd()), '../bfgen-2')
                sys.path.append(parent_dir)
                from tiny_bf import BOS, EOS, PAD, ID_TO_BF
                ID_TO_BF[BOS] = "[BOS]"
                ID_TO_BF[EOS] = "[EOS]"
                ID_TO_BF[PAD] = "[PAD]"
                token_text = ID_TO_BF[token_id] 
                pred_text = ID_TO_BF[pred_id] 
        else:
            token_text = str(token_id)
            pred_text = str(pred_id)
        # Escape HTML characters
        token_text = token_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        pred_text = pred_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        
        if not reverse:
            # Replace newlines and tabs for display
            display_text = token_text.replace('\n', '\\n').replace('\t', '\\t')
            pred_display = pred_text.replace('\n', '\\n').replace('\t', '\\t') if pred_text else ""
        else:
            display_text = pred_text.replace('\n', '\\n').replace('\t', '\\t') if pred_text else ""
            pred_display = token_text.replace('\n', '\\n').replace('\t', '\\t')

        # Determine correctness
        is_correct = mask == 1
        
        # Get color
        if np.isnan(norm_score):
            border_color = '#808080' # "#525252" # "#81106A"
            color = '#808080'  # Gray color for NaN values
            text_color = '#ffffff'  # White text on gray background
        else:
            border_color =  mcolors.to_hex(cmap(norm_entropy)) # "#d9dc35"
            color = mcolors.to_hex(cmap(norm_score))
            # Determine text color based on background brightness
            rgb = mcolors.to_rgb(color)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            if is_correct:
                text_color = "#018107" if brightness > 0.5 else "#00FF0D"
            else:
                text_color = "#6E0202" if brightness > 0.5 else "#FF0000"
        
        # Create hover info
        score_str = f"{norm_score:.3f}" if not np.isnan(norm_score) else "N/A"
        entropy_str = f"{norm_entropy:.3f}" if not np.isnan(norm_entropy) else "N/A"
        
        
        if is_correct:
            hover_info = f"Score: {score_str} | Entropy: {entropy_str} | Correct"
        else:
            if not reverse:
                hover_info = f"Score: {score_str} | Entropy: {entropy_str} | Predicted: '{pred_display}'"
            else:
                hover_info = f"Score: {score_str} | Entropy: {entropy_str} | 'Ground truth': '{pred_display}'"
        
        html_parts.append(
            f'<span class="ctoken" '
            f'style="'
            f'background-color: {color}; '
            f'color: {text_color}; '
            f'border-color: {border_color}; '
            f'box-shadow: 0 0 2px {border_color}88;'  # Subtle glow effect
            f'" '
            f'data-info="{hover_info}">{display_text}</span>'
        )
        
        # Add actual newlines where tokens contain them
        if '\n' in token_text:
            html_parts.append('<br>')
    
    html_parts.append('</div>')
    
    if truncated:
        html_parts.append(f'<p style="font-style: italic; color: #666;">Showing first {max_tokens} tokens out of {len(tokens)} total tokens.</p>')
    
    return HTML(''.join(html_parts))

