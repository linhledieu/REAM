"""
Segmentation and mask-building for head-level reasoning importance (paper
\\S3.1): locates the prompt/trace boundary and USER/ITEM/MATCH/RATE section
spans, builds the per-segment evidence region K^(s)(x) used for retrieval
criticality, and the PROMPT/ANALYZE/MATCH attention-region masks used for
decision faithfulness at RATE-step positions.
"""

import torch


def find_prompt_length(ids_list, tokenizer, chat_boundary):
    boundary = tokenizer.encode(chat_boundary, add_special_tokens=False)
    n = len(boundary)
    for i in range(len(ids_list) - n, -1, -1):
        if ids_list[i:i + n] == boundary:
            return i + n
    raise ValueError(f"Could not find {chat_boundary!r} boundary")


def find_section_spans(prediction_text, tokenizer):
    enc = tokenizer(prediction_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    tag_pairs = {
        "analyze_user": ("<analyze user>", "</analyze user>"),
        "analyze_item": ("<analyze item>", "</analyze item>"),
        "match": ("<match>", "</match>"),
        "rate": ("<rate>", "</rate>"),
    }

    spans = {}
    for section, (open_tag, close_tag) in tag_pairs.items():
        open_char = prediction_text.find(open_tag)
        if open_char == -1:
            spans[section] = None
            continue
        content_start_char = open_char + len(open_tag)

        close_char = prediction_text.find(close_tag, content_start_char)
        if close_char == -1:
            spans[section] = None
            continue
        content_end_char = close_char

        # Strict containment: a token only counts as section content if it lies
        # entirely within [content_start_char, content_end_char).
        tok_start = tok_end = None
        for tok_idx, (cs, ce) in enumerate(offsets):
            if tok_start is None and cs >= content_start_char:
                tok_start = tok_idx
            if ce <= content_end_char:
                tok_end = tok_idx + 1

        if tok_start is not None and (tok_end is None or tok_end <= tok_start):
            tok_end = tok_start + 1  # guard: always include at least one token

        spans[section] = (tok_start, tok_end) if tok_start is not None else None

    return spans


def build_prompt_field_masks(prompt_text, prompt_length, tokenizer, field_end_marker):
    enc = tokenizer(prompt_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    field_masks = {
        "user_history": torch.zeros(prompt_length, dtype=torch.bool),
        "user_avg_rating": torch.zeros(prompt_length, dtype=torch.bool),
        "target_item": torch.zeros(prompt_length, dtype=torch.bool),
        "target_item_avg_rating": torch.zeros(prompt_length, dtype=torch.bool),
    }

    field_boundaries = [
        ("user_history", "user_history:", "\n\n    user_avg_rating"),
        ("user_avg_rating", "user_avg_rating:", "\n\n    target_item"),
        ("target_item", "target_item:", "\n\n    target_item_avg_rating"),
        ("target_item_avg_rating", "target_item_avg_rating:", field_end_marker),
    ]

    found_count = 0
    for field_name, start_marker, end_marker in field_boundaries:
        sc = prompt_text.find(start_marker)
        if sc == -1:
            continue
        sc += len(start_marker)
        ec = prompt_text.find(end_marker, sc)
        if ec == -1:
            ec = len(prompt_text)

        for tok_idx, (cs, ce) in enumerate(offsets):
            if tok_idx >= prompt_length:
                break
            if cs >= sc and ce <= ec:
                field_masks[field_name][tok_idx] = True

        found_count += 1

    if found_count < 4:
        print(f"  WARNING: only {found_count}/4 field markers found for this sample")

    return field_masks


def get_section(t, section_spans):
    for name, span in section_spans.items():
        if span is not None:
            s, e = span
            if s <= t < e:
                return name
    return "other"


def build_kt_mask(t, section, field_masks, section_spans, prompt_length, total_visible):
    kt = torch.zeros(total_visible, dtype=torch.bool)

    if section == "analyze_user":
        pl = min(prompt_length, total_visible)
        kt[:pl] = field_masks["user_history"][:pl] | field_masks["user_avg_rating"][:pl]

    elif section == "analyze_item":
        pl = min(prompt_length, total_visible)
        kt[:pl] = field_masks["target_item"][:pl] | field_masks["target_item_avg_rating"][:pl]

    elif section == "match":
        pl = min(prompt_length, total_visible)
        kt[:pl] = (
            field_masks["user_history"][:pl] |
            field_masks["user_avg_rating"][:pl] |
            field_masks["target_item"][:pl] |
            field_masks["target_item_avg_rating"][:pl]
        )
        for prior in ("analyze_user", "analyze_item"):
            if section_spans[prior] is not None:
                s, e = section_spans[prior]
                abs_s, abs_e = prompt_length + s, min(prompt_length + e, total_visible)
                if abs_s < abs_e:
                    kt[abs_s:abs_e] = True

    elif section == "rate":
        for prior in ("analyze_user", "analyze_item", "match"):
            if section_spans[prior] is not None:
                s, e = section_spans[prior]
                abs_s, abs_e = prompt_length + s, min(prompt_length + e, total_visible)
                if abs_s < abs_e:
                    kt[abs_s:abs_e] = True

    return kt


def get_rate_attention_position_ranges(section_spans, prompt_length, abs_t):
    prompt_range = (0, min(prompt_length, abs_t))

    analyze_ranges = []
    for sec in ("analyze_user", "analyze_item"):
        if section_spans[sec] is not None:
            s, e = section_spans[sec]
            abs_s, abs_e = prompt_length + s, min(prompt_length + e, abs_t)
            if abs_s < abs_e:
                analyze_ranges.append((abs_s, abs_e))

    match_range = None
    if section_spans["match"] is not None:
        s, e = section_spans["match"]
        abs_s, abs_e = prompt_length + s, min(prompt_length + e, abs_t)
        if abs_s < abs_e:
            match_range = (abs_s, abs_e)

    return prompt_range, analyze_ranges, match_range


def build_rate_attention_masks(section_spans, prompt_length, abs_t):
    prompt_range, analyze_ranges, match_range = get_rate_attention_position_ranges(
        section_spans, prompt_length, abs_t
    )

    mask_prompt = torch.zeros(abs_t, dtype=torch.bool)
    mask_prompt[prompt_range[0]:prompt_range[1]] = True

    mask_analyze = torch.zeros(abs_t, dtype=torch.bool)
    for (s, e) in analyze_ranges:
        mask_analyze[s:e] = True

    mask_match = torch.zeros(abs_t, dtype=torch.bool)
    if match_range is not None:
        mask_match[match_range[0]:match_range[1]] = True

    return mask_prompt, mask_analyze, mask_match
