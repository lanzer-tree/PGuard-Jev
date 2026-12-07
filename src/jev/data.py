# Map-style dataset over prepared Jev jsonl + PGuard marker collation +
# length-bucketed batching (frozen-backbone throughput is padding-sensitive).

import json
import random

import torch
from torch.utils.data import Dataset, Sampler

from src.pguard.template_utils import create_marker_mask
from src.jev.rendering import MAX_OPTIONS


class JevJsonlDataset(Dataset):
    def __init__(self, table_path, limit):
        items = []
        with open(table_path, 'r', encoding='utf-8') as f:
            for line in f:
                items.append(json.loads(line))
        if limit > 0 and len(items) > limit:
            # evenly spaced sample over the whole file (representative subset)
            stride = len(items) / limit
            items = [items[int(i * stride)] for i in range(limit)]
        self.items = items
        self.lengths = [it['length'] for it in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class LengthBucketSampler(Sampler):
    """Shuffle mega-batches, sort each by length, emit consecutive batches."""

    def __init__(self, lengths, batch_size, mega_batch_size, shuffle, seed):
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_batch_size = mega_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
            megas = [indices[i:i + self.mega_batch_size] for i in range(0, len(indices), self.mega_batch_size)]
            rng.shuffle(megas)
            ordered = []
            for mega in megas:
                mega.sort(key=lambda i: self.lengths[i])
                ordered.extend(mega)
            indices = ordered
        else:
            indices.sort(key=lambda i: self.lengths[i])
        batches = [indices[i:i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch + 1)
            rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class JevCollator:
    def __init__(self, tokenizer, max_length, marker_max_id, marker_sight, overlap_mode, generation_prompt_ids):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.marker_max_id = marker_max_id
        self.marker_sight = marker_sight
        self.overlap_mode = overlap_mode
        self.generation_prompt_ids = generation_prompt_ids

    def __call__(self, examples):
        texts = [it['text'] for it in examples]
        model_inputs = create_marker_mask(
            texts=texts,
            tokenizer=self.tokenizer,
            tokenizer_config=dict(padding=True, truncation=True, max_length=self.max_length,
                                  return_tensors='pt', padding_side='left'),
            n_left=self.marker_sight,
            marker_pattern=r'<MARKER###(\d+)>',
            overlap_mode=self.overlap_mode,
            generation_prompt_ids=self.generation_prompt_ids,
        )
        input_ids = model_inputs['input_ids']
        attention_mask = model_inputs['attention_mask']
        token_type_ids = {}
        for mid in range(1, self.marker_max_id + 1):
            token_type_ids[mid] = model_inputs['marker_masks'].pop(mid, torch.zeros_like(input_ids, dtype=torch.long))
        if model_inputs['marker_masks']:
            raise ValueError(f"unexpected marker ids: {list(model_inputs['marker_masks'].keys())}")

        bs = len(examples)
        kind = torch.tensor([it['kind'] for it in examples], dtype=torch.long)
        n_options = torch.tensor([it['n_options'] for it in examples], dtype=torch.long)
        target = torch.zeros(bs, MAX_OPTIONS, dtype=torch.float)
        for i, it in enumerate(examples):
            t = it['target']
            target[i, :len(t)] = torch.tensor(t, dtype=torch.float)
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'kind': kind,
            'n_options': n_options,
            'target': target,
            'ids': [it['id'] for it in examples],
        }