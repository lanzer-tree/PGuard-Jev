# Evaluate a trained Jev probe on a prepared split; writes predictions + metrics.

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.pguard.template_utils import get_generation_prompt_ids
from src.jev.data import JevJsonlDataset, LengthBucketSampler, JevCollator
from src.jev.model import JevProbe
from src.jev.metrics import summarize, format_table
from src.train_jev import build_backbone


def load_probe(checkpoint_dir, device, model_path):
    with open(os.path.join(checkpoint_dir, 'jev_config.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    if model_path != 'none':
        cfg['model_name_or_path'] = model_path
    extractor, tokenizer, hidden_size = build_backbone(cfg['model_name_or_path'])
    probe = JevProbe(
        feature_extractor=extractor,
        backbone_hidden_size=hidden_size,
        design=cfg['design'],
        max_options=cfg['max_options'],
        dropout_prob=cfg['dropout_prob'],
        dropout_type=cfg['dropout_type'],
        feature_layers=cfg['feature_layers'],
        loss_type=cfg['loss_type'],
    )
    state = torch.load(os.path.join(checkpoint_dir, 'pytorch_model.bin'), map_location='cpu', weights_only=True)
    probe.wrapper.feature_classifier.load_state_dict(state)
    probe.to(device)
    probe.eval()
    return probe, tokenizer, cfg


@torch.no_grad()
def run_inference(probe, tokenizer, cfg, table_path, batch_size, device, temperature, limit):
    generation_prompt_ids = get_generation_prompt_ids(tokenizer)
    collator = JevCollator(tokenizer, cfg['max_length'], cfg['marker_max_id'], cfg['marker_sight'],
                           cfg['overlap_mode'], generation_prompt_ids)
    dataset = JevJsonlDataset(table_path, limit)
    source_by_id = {it['id']: it['source'] for it in dataset.items}
    sampler = LengthBucketSampler(dataset.lengths, batch_size, 1, False, 0)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=0)
    records = []
    for batch in loader:
        probs = probe.predict(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            token_type_ids={k: v.to(device) for k, v in batch['token_type_ids'].items()},
            kind=batch['kind'].to(device),
            n_options=batch['n_options'].to(device),
            temperature=temperature,
        ).cpu()
        for i, rid in enumerate(batch['ids']):
            n = int(batch['n_options'][i])
            t = batch['target'][i, :n].tolist()
            p = probs[i, :n].tolist()
            s = sum(p)
            p = [x / s for x in p]
            records.append({'id': rid, 'kind_name': ['choice', 'noul', 'score'][int(batch['kind'][i])],
                            'source': source_by_id[rid],
                            'target': t, 'probs': p})
        if len(records) % 5000 < batch_size:
            print(f'inference {len(records)}/{len(dataset)}', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', type=str, required=True)
    parser.add_argument('--input_table', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--temperature_path', type=str, required=True)
    parser.add_argument('--device', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()

    temperature = {}
    if args.temperature_path != 'none':
        with open(args.temperature_path, 'r', encoding='utf-8') as f:
            temperature = json.load(f)

    probe, tokenizer, cfg = load_probe(args.checkpoint_dir, args.device, args.model_path)
    records = run_inference(probe, tokenizer, cfg, args.input_table, args.batch_size,
                            args.device, temperature, args.limit)
    summary = summarize(records)
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, 'predictions.jsonl'), 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(args.output_path, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'temperature': temperature, 'summary': summary}, f, ensure_ascii=False, indent=2)
    print(format_table(summary), flush=True)
    print(f'results written to {args.output_path}', flush=True)


if __name__ == '__main__':
    main()