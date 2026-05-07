"""
Patch for visualisation.py
──────────────────────────
Drop-in additions / replacements:

1.  SPAN_COLORS  – canonical colour map (mirrors the one in the notebook).
2.  _build_token_span_map()  – maps each token index → span type (or None).
3.  create_comparative_token_visualizations()  – updated signature adds an
    optional `highlights` argument.  Everything else is unchanged.

Usage in the notebook (cell ~20 / ~29):

    viz = visualisation.create_comparative_token_visualizations(
        tok=tok,
        tokens=token_sequence,
        scores=measured_confidence,
        entropies=entropy,
        normalize_values=True,
        model_type="llm",
        predictions=predictions_aligned,
        masks=mask_aligned,
        max_tokens=5000,
        decode=True,
        colormap='Blues',
        highlights=judge_rows.iloc[EXAMPLE_IDX]["expert_highlights"],  # ← new
    )
    display(viz)
"""

# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPAN_COLORS  (same palette as the notebook)
# ─────────────────────────────────────────────────────────────────────────────

SPAN_COLORS = {
    "decision":    {"bg": "#EEEDFE", "text": "#3C3489"},
    "reasoning":   {"bg": "#E1F5EE", "text": "#085041"},
    "conclusion":  {"bg": "#E6F1FB", "text": "#0C447C"},
    "caution":     {"bg": "#FAEEDA", "text": "#633806"},
    "mechanism":   {"bg": "#FBEAF0", "text": "#72243E"},
    "elimination": {"bg": "#F1EFE8", "text": "#444441"},
}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Token → span-type mapping helper
# ─────────────────────────────────────────────────────────────────────────────

def _build_token_span_map(tok, tokens, highlights, model_type="llm"):
    """
    For each token index return the span type string if that token overlaps a
    highlight region, otherwise return None.

    Strategy
    --------
    • Decode every token individually to recover its text.
    • Concatenate to reconstruct the full string and record each token's
      [char_start, char_end) interval.
    • For each highlight dict {"span": <str>, "type": <str>}, find its
      position in the full string and record its [char_start, char_end).
    • A token is "in" a highlight when their intervals overlap.
      First matching highlight wins (sorted left-to-right).

    Parameters
    ----------
    tok         : HuggingFace tokenizer (or None for non-LLM models)
    tokens      : 1-D array/list of token IDs
    highlights  : list of {"span": str, "type": str} dicts  (may be None/[])
    model_type  : forwarded from the parent visualisation call

    Returns
    -------
    list[str | None]  – length == len(tokens)
    """
    import os

    if not highlights:
        return [None] * len(tokens)

    # ── decode each token individually ──────────────────────────────────────
    token_texts = []
    for token_id in tokens:
        if "llm" in model_type.lower() and tok is not None:
            t = tok.decode([int(token_id)], skip_special_tokens=False)
        elif "tiny_bf" in model_type.lower():
            import sys
            parent_dir = os.path.join(os.path.dirname(os.getcwd()), "../bfgen-2")
            sys.path.append(parent_dir)
            from tiny_bf import BOS, EOS, PAD, ID_TO_BF  # type: ignore
            ID_TO_BF[BOS] = "[BOS]"
            ID_TO_BF[EOS] = "[EOS]"
            ID_TO_BF[PAD] = "[PAD]"
            t = ID_TO_BF[int(token_id)]
        else:
            t = str(token_id)
        token_texts.append(t)

    # ── build per-token character intervals ─────────────────────────────────
    full_text = "".join(token_texts)
    char_offsets = []          # list of (start, end)
    pos = 0
    for t in token_texts:
        char_offsets.append((pos, pos + len(t)))
        pos += len(t)

    # ── locate each highlight span in the full text ──────────────────────────
    # Sort left-to-right so that earlier spans take priority on overlap.
    sorted_hl = sorted(highlights, key=lambda h: full_text.find(h["span"]))
    highlight_ranges = []      # list of (hl_start, hl_end, span_type)
    cursor = 0
    for h in sorted_hl:
        span_text = h["span"]
        span_type = h["type"]
        idx = full_text.find(span_text, cursor)
        if idx == -1:
            # Try without cursor restriction (fallback)
            idx = full_text.find(span_text)
        if idx != -1:
            highlight_ranges.append((idx, idx + len(span_text), span_type))
            cursor = idx + len(span_text)

    # ── assign span type to each token ──────────────────────────────────────
    token_span_types = []
    for (tok_start, tok_end) in char_offsets:
        assigned = None
        for (hl_start, hl_end, hl_type) in highlight_ranges:
            # Overlap condition: intervals [a,b) and [c,d) overlap iff a<d and b>c
            if tok_start < hl_end and tok_end > hl_start:
                assigned = hl_type
                break
        token_span_types.append(assigned)

    return token_span_types


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Updated create_comparative_token_visualizations
# ─────────────────────────────────────────────────────────────────────────────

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
        colormap="Blues",
        reverse=False,
        highlights=None,       
):
    """
    Comparative token visualization with optional span-importance highlighting.

    New parameter
    -------------
    highlights : list[dict] | None
        Each dict must have keys "span" (substring of the decoded text) and
        "type" (one of the SPAN_COLORS keys: decision / reasoning / conclusion /
        caution / mechanism / elimination).
        Tokens that overlap a highlight receive a coloured *outline* (outer ring)
        whose colour matches the span type from SPAN_COLORS.
        The existing 4-px inner border continues to encode entropy.
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from IPython.display import HTML

    # ── defaults ────────────────────────────────────────────────────────────
    if masks is None:
        masks = np.ones_like(tokens, dtype=bool)
        print("Warning: No masks provided, assuming all predictions are correct.")

    if predictions is None:
        predictions = tokens
        print("Warning: No predictions provided, using ground truth tokens as predictions.")

    # ── truncate ─────────────────────────────────────────────────────────────
    if len(tokens) > max_tokens:
        tokens      = tokens[:max_tokens]
        scores      = scores[:max_tokens]
        predictions = predictions[:max_tokens]
        masks       = masks[:max_tokens]
        entropies   = entropies[:max_tokens]
        truncated   = True
    else:
        truncated = False

    # ── span map (computed BEFORE any truncation-related slicing of texts) ──
    token_span_types = _build_token_span_map(
        tok=tok,
        tokens=tokens,
        highlights=highlights,
        model_type=model_type,
    )

    # ── score / entropy normalisation ────────────────────────────────────────
    min_score         = np.nanmin(scores)
    max_score         = np.nanmax(scores)
    min_entropy_score = np.nanmin(entropies)
    max_entropy_score = np.nanmax(entropies)

    if normalize_values:
        if max_score > min_score:
            normalized_scores = (np.clip(scores, min_score, max_score) - min_score) / (max_score - min_score)
        else:
            normalized_scores = np.ones_like(scores) * 0.5
        normalized_scores[np.isnan(scores)] = np.nan

        if max_entropy_score > min_entropy_score:
            normalized_entropies = (entropies - min_entropy_score) / (max_entropy_score - min_entropy_score)
        else:
            normalized_entropies = np.ones_like(entropies) * 0.5
        normalized_entropies[np.isnan(entropies)] = np.nan
    else:
        normalized_scores   = np.array(scores,    dtype=float)
        normalized_entropies = np.array(entropies, dtype=float)

    # ── colourmap ────────────────────────────────────────────────────────────
    cmap     = plt.get_cmap(colormap)
    accuracy = np.mean(masks)

    gradient_colors = ", ".join([mcolors.to_hex(cmap(i / 100)) for i in range(101)])

    # ── decide which span types actually appear (for legend) ────────────────
    active_span_types = sorted(
        {st for st in token_span_types if st is not None},
        key=lambda s: list(SPAN_COLORS.keys()).index(s) if s in SPAN_COLORS else 99,
    )

    # ═════════════════════════════════════════════════════════════════════════
    # CSS
    # ═════════════════════════════════════════════════════════════════════════
    html_parts = [
        """
        <style>
        .comparative-token-viz {
            font-family: 'Courier New', monospace;
            font-size: 16px;
            line-height: 2.2;          /* extra room so outlines don't clip */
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
            margin: 2px 3px;
            border-radius: 2px;
            display: inline-block;
            position: relative;
            cursor: pointer;
            color: inherit;
            font-weight: bold;
            border: 4px solid transparent;
            /* outline is reserved for span-type highlighting */
            outline: 3px solid transparent;
            outline-offset: 2px;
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
            align-items: flex-start;
            flex-wrap: wrap;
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
            align-self: center;
        }
        .entropy-legend { margin-left: 20px; }
        .entropy-legend-bar {
            width: 150px;
            height: 16px;
            background: linear-gradient(to right, """ + gradient_colors + """);
            border: 1px solid #ddd;
            border-radius: 2px;
        }
        /* ── span-type legend ─────────────────────────────────────────── */
        .span-legend {
            margin: 6px 0 6px 100px;
            font-family: Arial, sans-serif;
            font-size: 13px;
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            align-items: center;
        }
        .span-legend-label { font-weight: bold; margin-right: 4px; }
        .span-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 13px;
            border: 2px solid transparent;
        }
        .span-chip-swatch {
            width: 14px;
            height: 14px;
            border-radius: 3px;
            display: inline-block;
            border: 2px solid currentColor;
        }
        </style>
        """
    ]

    # ═════════════════════════════════════════════════════════════════════════
    # Score / entropy legend + accuracy
    # ═════════════════════════════════════════════════════════════════════════
    html_parts.append(f"""
        <div class="comparative-legend">
            <div>
                <div style="font-weight:bold;margin-bottom:3px;">Score</div>
                <div class="comparative-legend-bar"></div>
                <div class="comparative-legend-labels">
                    <span>{np.nanmin(normalized_scores):.3f}</span>
                    <span>{np.nanmax(normalized_scores):.3f}</span>
                </div>
            </div>
            <div class="entropy-legend">
                <div style="font-weight:bold;margin-bottom:3px;">Entropy (border)</div>
                <div class="entropy-legend-bar"></div>
                <div class="comparative-legend-labels">
                    <span>{np.nanmin(normalized_entropies):.3f}</span>
                    <span>{np.nanmax(normalized_entropies):.3f}</span>
                </div>
            </div>
            <div class="accuracy-info" style="color:black;">
                Accuracy: {accuracy:.1%}
            </div>
        </div>
    """)

    # ═════════════════════════════════════════════════════════════════════════
    # Span-type legend  (only if highlights were supplied and any matched)
    # ═════════════════════════════════════════════════════════════════════════
    if active_span_types:
        chips_html = ""
        for stype in active_span_types:
            sc = SPAN_COLORS.get(stype, {"bg": "#F1EFE8", "text": "#444441"})
            chips_html += (
                f'<span class="span-chip" '
                f'style="background:{sc["bg"]};color:{sc["text"]};'
                f'border-color:{sc["text"]}44;">'
                f'<span class="span-chip-swatch" '
                f'style="background:{sc["bg"]};border-color:{sc["text"]};"></span>'
                f'{stype}'
                f'</span>'
            )
        html_parts.append(f"""
            <div class="span-legend">
                <span class="span-legend-label">Span types (outline):</span>
                {chips_html}
            </div>
        """)

    # ═════════════════════════════════════════════════════════════════════════
    # Token rendering
    # ═════════════════════════════════════════════════════════════════════════
    html_parts.append('<div class="comparative-token-viz">')

    for i, (token_id, score, pred_id, mask, norm_score, entropy, norm_entropy) in enumerate(
        zip(tokens, scores, predictions, masks,
            normalized_scores, entropies, normalized_entropies)
    ):
        # ── decode ──────────────────────────────────────────────────────────
        if decode:
            if "llm" in model_type.lower() and tok is not None:
                token_text = tok.decode([int(token_id)], skip_special_tokens=False)
                pred_text  = tok.decode([int(pred_id)],  skip_special_tokens=False) if mask == 0 else ""
            elif "tiny_bf" in model_type.lower():
                import sys
                parent_dir = os.path.join(os.path.dirname(os.getcwd()), "../bfgen-2")
                sys.path.append(parent_dir)
                from tiny_bf import BOS, EOS, PAD, ID_TO_BF  # type: ignore
                ID_TO_BF[BOS] = "[BOS]"; ID_TO_BF[EOS] = "[EOS]"; ID_TO_BF[PAD] = "[PAD]"
                token_text = ID_TO_BF[int(token_id)]
                pred_text  = ID_TO_BF[int(pred_id)] if mask == 0 else ""
            else:
                token_text = str(token_id); pred_text = str(pred_id)
        else:
            token_text = str(token_id); pred_text = str(pred_id)

        # HTML-escape
        token_text = token_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        pred_text  = pred_text .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        if not reverse:
            display_text = token_text.replace("\n", "\\n").replace("\t", "\\t")
            pred_display = pred_text .replace("\n", "\\n").replace("\t", "\\t") if pred_text else ""
        else:
            display_text = pred_text .replace("\n", "\\n").replace("\t", "\\t") if pred_text else ""
            pred_display = token_text.replace("\n", "\\n").replace("\t", "\\t")

        is_correct = (mask == 1)

        # ── background / border colours (unchanged logic) ───────────────────
        if np.isnan(norm_score):
            border_color = "#808080"
            color        = "#808080"
            text_color   = "#ffffff"
        else:
            border_color = mcolors.to_hex(cmap(norm_entropy))
            color        = mcolors.to_hex(cmap(norm_score))
            rgb        = mcolors.to_rgb(color)
            brightness = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            if is_correct:
                text_color = "#018107" if brightness > 0.5 else "#00FF0D"
            else:
                text_color = "#6E0202" if brightness > 0.5 else "#FF0000"

        # ── span-type outline ────────────────────────────────────────────────
        span_type  = token_span_types[i]
        outline_style    = ""
        span_type_label  = ""
        if span_type:
            sc = SPAN_COLORS.get(span_type, {"bg": "#F1EFE8", "text": "#444441"})
            # Use the text colour of the span for a crisp, visible ring.
            outline_style   = f"outline:2px solid {sc['text']}; outline-offset:0px;"
            span_type_label = f" | ⬡ {span_type}"

        # ── hover text ───────────────────────────────────────────────────────
        score_str   = f"{norm_score:.3f}"   if not np.isnan(norm_score)   else "N/A"
        entropy_str = f"{norm_entropy:.3f}" if not np.isnan(norm_entropy) else "N/A"

        if is_correct:
            hover_info = f"Score: {score_str} | Entropy: {entropy_str} | Correct{span_type_label}"
        else:
            if not reverse:
                hover_info = f"Score: {score_str} | Entropy: {entropy_str} | Predicted: '{pred_display}'{span_type_label}"
            else:
                hover_info = f"Score: {score_str} | Entropy: {entropy_str} | Ground truth: '{pred_display}'{span_type_label}"

        html_parts.append(
            f'<span class="ctoken" '
            f'style="'
            f'background-color:{color};'
            f'color:{text_color};'
            f'border-color:{border_color};'
            f'box-shadow:0 0 2px {border_color}88;'
            f'{outline_style}'
            f'" '
            f'data-info="{hover_info}">{display_text}</span>'
        )

        if "\n" in token_text:
            html_parts.append("<br>")

    html_parts.append("</div>")

    if truncated:
        html_parts.append(
            f'<p style="font-style:italic;color:#666;">'
            f'Showing first {max_tokens} tokens out of {len(tokens)} total tokens.</p>'
        )

    return HTML("".join(html_parts))

# pip install playwright && playwright install chromium
# from playwright.sync_api import sync_playwright

async def save_html_as_png(html_obj, path="output.png", width=1800, height=2000):
    from playwright.async_api import async_playwright
    html_string = html_obj.data
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.set_viewport_size({"width": width, "height": height})
        await page.set_content(html_string)
        await page.wait_for_timeout(500)
        await page.locator(".comparative-token-viz").screenshot(path=path)
        await browser.close()