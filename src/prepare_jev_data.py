# Prepare Open-Jev arrow splits -> PGuard-style marker jsonl for probe training.
# Renders prompts, measures token lengths, and truncates over-long states from
# the front (keeping question/options/marker tail intact) so no row exceeds
# max_length and no marker is ever lost to tokenizer truncation.

import argparse
import json
import os

import datasets

from src.jev.rendering import render_state, render_content, strip_markers, KIND2ID, MAX_OPTIONS


def build_text(tokenizer, content):
    messages = [{'role': 'user', 'content': content}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def prepare_row(tokenizer, row, design, max_length):
    options = row['options']
    if len(options) > MAX_OPTIONS:
        raise ValueError(f"row {row['id']} has {len(options)} options > {MAX_OPTIONS}")
    state_text = render_state(row['state_json'])
    content = render_content(state_text, row['question'], options, design)
    text = build_text(tokenizer, content)
    cleaned = strip_markers(text)
    length = len(tokenizer.encode(cleaned))
    n_trunc = 0
    while length > max_length and n_trunc < 4:
        excess = length - max_length + 16
        state_ids = tokenizer.encode(state_text)
        keep = max(len(state_ids) - excess, 16)
        state_text = tokenizer.decode(state_ids[-keep:], skip_special_tokens=True)
        content = render_content(state_text, row['question'], options, design)
        text = build_text(tokenizer, content)
        cleaned = strip_markers(text)
        length = len(tokenizer.encode(cleaned))
        n_trunc += 1
    if length > max_length:
        raise ValueError(f"row {row['id']} still over budget after state truncation: {length}")
    return {
        'id': row['id'],
        'group_id': row['group_id'],
        'source': row['source'],
        'kind': KIND2ID[row['kind']],
        'kind_name': row['kind'],
        'text': text,
        'target': row['target'],
        'n_options': len(options),
        'length': length,
        'state_truncated': n_trunc > 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--design', type=str, required=True, choices=['slot', 'option'])
    parser.add_argument('--max_length', type=int, required=True)
    parser.add_argument('--splits', type=str, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side='left')

    ds = datasets.load_from_disk(args.dataset_dir)
    out_dir = os.path.join(args.output_dir, args.design)
    os.makedirs(out_dir, exist_ok=True)
    meta = {'design': args.design, 'max_length': args.max_length, 'splits': {}}

    for split in args.splits.split(','):
        d = ds[split]
        out_path = os.path.join(out_dir, f'{split}.jsonl')
        lengths = []
        n_trunc = 0
        kind_counts = {}
        with open(out_path, 'w', encoding='utf-8') as f:
            for start in range(0, len(d), 1000):
                batch = d[start:start + 1000]
                rows = [dict(zip(batch.keys(), vals)) for vals in zip(*batch.values())]
                for row in rows:
                    item = prepare_row(tokenizer, row, args.design, args.max_length)
                    lengths.append(item['length'])
                    n_trunc += int(item['state_truncated'])
                    kind_counts[item['kind_name']] = kind_counts.get(item['kind_name'], 0) + 1
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                if (start // 1000) % 20 == 0:
                    print(f'{split}: {start + len(rows)}/{len(d)}', flush=True)
        lengths.sort()
        n = len(lengths)
        stats = {
            'rows': n,
            'state_truncated_rows': n_trunc,
            'kind_counts': kind_counts,
            'length_mean': sum(lengths) / n,
            'length_p50': lengths[n // 2],
            'length_p90': lengths[int(n * 0.9)],
            'length_p99': lengths[int(n * 0.99)],
            'length_max': lengths[-1],
            'total_tokens': sum(lengths),
        }
        meta['splits'][split] = stats
        print(split, json.dumps(stats), flush=True)

    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('done', flush=True)


if __name__ == '__main__':
    main()