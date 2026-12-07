# Zero-shot baseline: the frozen Qwen3.5-4B backbone itself answers the
# multiple-choice question by generation (option number), for comparison
# against the trained probe. Small sample only (generation is slow).

import argparse
import json
import re

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

from src.jev.rendering import render_state, render_content
from src.jev.metrics import summarize, format_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--split', type=str, required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--device', type=str, required=True)
    args = parser.parse_args()

    import datasets
    ds = datasets.load_from_disk(args.dataset_dir)[args.split]
    stride = max(len(ds) // args.rows, 1)
    indices = list(range(0, len(ds), stride))[:args.rows]

    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = processor.tokenizer
    from src.train_jev import _from_pretrained
    model = _from_pretrained(AutoModelForImageTextToText, args.model_path)
    model.eval().to(args.device)

    records = []
    for n, i in enumerate(indices):
        row = ds[i]
        state = render_state(row['state_json'])
        content = render_content(state, row['question'], row['options'], 'slot')
        content = content.replace('<MARKER###1>', '')
        content += '\nRespond with only the number of the correct option.'
        messages = [{'role': 'user', 'content': content}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = tokenizer([text], return_tensors='pt', truncation=True, max_length=3900).to(args.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        gen = tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        m = re.search(r'\d+', gen)
        K = len(row['options'])
        probs = [0.0] * K
        if m:
            pick = int(m.group()) - 1
            if 0 <= pick < K:
                probs[pick] = 1.0
            else:
                probs = [1.0 / K] * K
        else:
            probs = [1.0 / K] * K
        records.append({'id': row['id'], 'kind_name': row['kind'],
                        'target': row['target'], 'probs': probs, 'generation': gen})
        if (n + 1) % 50 == 0:
            print(f'{n + 1}/{len(indices)}', flush=True)

    summary = summarize(records)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'records': records}, f, ensure_ascii=False, indent=2)
    print(format_table(summary), flush=True)


if __name__ == '__main__':
    main()