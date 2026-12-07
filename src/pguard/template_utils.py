import re
from typing import Dict, List, Union

import torch
from transformers import PreTrainedTokenizer


def create_marker_mask(
    texts: List[str],
    tokenizer: PreTrainedTokenizer,
    tokenizer_config: dict,
    n_left: int|dict,
    marker_pattern: str = r"<MARKER###(\d+)>",
    overlap_mode: str = "none",
    generation_prompt_ids: List[int] = None,
) -> Dict[str, Union[torch.Tensor, Dict[int, torch.Tensor]]]:
    """Tokenize texts and build one left-context mask per marker id.

    n_left is an integer, a {value: length} dict, or alternating value,length
    pairs such as '2,512,1,10'; later regions overwrite earlier ones.
    marker_pattern must capture an integer id. overlap_mode resolves overlaps
    with smaller-id-wins (front), larger-id-wins (back), or no resolution (none).

    Returns tokenizer outputs plus marker_masks keyed by integer id. Each mask
    has input_ids shape: unmarked positions are 0 and marked positions contain
    the configured positive value.
    """
    if overlap_mode not in ("none", "front", "back"):
        raise ValueError(f"overlap_mode must be 'none', 'front', or 'back', got '{overlap_mode}'")
    if isinstance(n_left, int):
        n_left = {1:n_left}
    elif isinstance(n_left, str):
        n_left = {int(k):int(v) for k,v in zip(n_left.split(',')[::2], n_left.split(',')[1::2])}
    if min(n_left.keys()) <= 0 or min(n_left.values()) <= 0:
        raise ValueError("n_left must be a positive integer.")

    all_markers_info = []
    cleaned_texts = []

    for text in texts:
        markers = []
        for match in re.finditer(marker_pattern, text):
            markers.append({
                'id': int(match.group(1)),
                'char_pos': match.start(),
                'text_len': len(match.group(0))
            })

        if len(markers) > len(set([x['id'] for x in markers])):
            raise Exception(f'text contains duplicated marker ids: {text}')

        markers.sort(key=lambda m: m['char_pos'])

        cumulative_removed_len = 0
        for marker in markers:
            marker['cleaned_pos'] = marker['char_pos'] - cumulative_removed_len
            cumulative_removed_len += marker['text_len']

        all_markers_info.append(markers)
        cleaned_texts.append(re.sub(marker_pattern, "", text))

    tokenizer_config['return_tensors'] = 'pt'
    tokenizer_config['return_offsets_mapping'] = True
    tokenizer_output = tokenizer(cleaned_texts, **tokenizer_config)

    input_ids = tokenizer_output["input_ids"]
    attention_mask = tokenizer_output["attention_mask"]
    offset_mapping = tokenizer_output["offset_mapping"]

    marker_masks = {}

    for i in range(len(texts)):
        sample_markers = all_markers_info[i]
        sample_offsets = offset_mapping[i]

        # map every char covered by a token (not just offset[0]): chars on both
        # sides of a marker can merge into one token, and a start-offset-only map
        # yields an all-zero mask in that case
        char_to_token_map = {}
        for token_idx, offset in enumerate(sample_offsets):
            start_char = offset[0].item()
            end_char = offset[1].item()
            if start_char < end_char:
                # map every character index covered by this token to token_idx
                for char_idx in range(start_char, end_char):
                    char_to_token_map[char_idx] = token_idx

        for marker in sample_markers:
            marker_id = marker['id']
            cleaned_pos = marker['cleaned_pos']

            # first time this marker_id is seen: create an all-zero mask tensor for it
            if marker_id not in marker_masks:
                marker_masks[marker_id] = torch.zeros_like(input_ids, dtype=torch.long)

            target_token_idx = char_to_token_map.get(cleaned_pos)

            # edge case: the marker sits at the very end of the cleaned text (no
            # characters after it). Typical scenario: chat templates like GLM's that
            # append the marker directly at the end of the assistant segment without
            # a trailing <|im_end|>-style token. char_to_token_map then has no entry
            # for cleaned_pos; fall back to "one past the last valid token" so that
            # [target-n_left, target) still covers the trailing n_left real tokens,
            # matching the normal-case semantics.
            if target_token_idx is None and char_to_token_map and cleaned_pos >= len(cleaned_texts[i]):
                target_token_idx = max(char_to_token_map.values()) + 1

            if target_token_idx is not None:
                for m, n in n_left.items():
                    mask_start_idx = max(0, target_token_idx - n)
                    mask_end_idx = target_token_idx

                    # set the region on this marker_id's mask
                    marker_masks[marker_id][i, mask_start_idx:mask_end_idx] = m

    if overlap_mode != "none" and len(marker_masks) > 1:
        # front: smaller ids take priority; back: larger ids take priority
        sorted_ids = sorted(marker_masks.keys(), reverse=(overlap_mode == "back"))
        # occupied: positions already taken by a higher-priority marker
        occupied = torch.zeros_like(input_ids, dtype=torch.bool)
        for mid in sorted_ids:
            # zero out positions of the current marker's mask that are already occupied
            overlap = occupied & (marker_masks[mid] > 0)
            if overlap.any():
                marker_masks[mid][overlap] = 0
            # add the current marker's non-zero positions to occupied
            occupied = occupied | (marker_masks[mid] > 0)

    for marker_id in marker_masks:
        marker_masks[marker_id] = marker_masks[marker_id] * attention_mask.long()

    del tokenizer_output["offset_mapping"]
    tokenizer_output["marker_masks"] = marker_masks
    if generation_prompt_ids:
        assistant_start = find_subtensor_last_indices(
            input_ids, torch.tensor(generation_prompt_ids, dtype=torch.long)
        ).clamp(min=0)
    else:
        assistant_start = torch.zeros(input_ids.shape[0], dtype=torch.long)
    tokenizer_output["assistant_start"] = assistant_start

    return tokenizer_output


def find_subtensor_last_indices(xs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    For each row of the 2D tensor xs, find the start index of the LAST occurrence
    of the 1D tensor y.

    Args:
        xs (torch.Tensor): the 2D tensor to search in, (N, M).
        y (torch.Tensor): the 1D tensor to search for, length L.

    Returns:
        torch.Tensor: shape (N,); element i is the start index of the last
            occurrence of y in row i of xs, or -1 if not found.
    """
    if xs.dim() != 2 or y.dim() != 1:
        raise ValueError("input tensors xs must be 2D and y must be 1D")

    num_rows, row_len = xs.shape
    len_y = y.numel()
    if len_y == 0 or len_y > row_len:
        return torch.full((num_rows,), -1, dtype=torch.long, device=xs.device)

    y = y.to(dtype=xs.dtype, device=xs.device)
    # xs: (N, M) -> windows: (N, M-L+1, L)
    windows = xs.unfold(dimension=1, size=len_y, step=1)
    matches = torch.all(windows == y, dim=2)              # (N, M-L+1)
    has_match = torch.any(matches, dim=1)                 # (N,)
    num_windows = matches.shape[1]
    # fliplr + argmax trick to find the last True
    last = (num_windows - 1) - torch.argmax(torch.fliplr(matches).int(), dim=1)
    return torch.where(has_match, last, torch.full_like(last, -1))



def _to_id_list(tokens):
    if hasattr(tokens, 'input_ids') or isinstance(tokens, dict):
        tokens = tokens['input_ids']
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.tolist()
    if tokens and isinstance(tokens[0], (list, tuple)):
        tokens = list(tokens[0])
    return list(tokens)


def get_generation_prompt_ids(tokenizer) -> List[int]:
    '''Return chat-template generation prompt ids for a text tokenizer.'''
    messages = [{'role': 'user', 'content': 'test'}]
    without_prompt = _to_id_list(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    with_prompt = _to_id_list(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    assert without_prompt == with_prompt[:len(without_prompt)]
    return with_prompt[len(without_prompt):]
