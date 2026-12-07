# Train the Jev probe (PGuard EMA feature extractor + option heads) on
# prepared Open-Jev jsonl. Single-node DDP training loop (PGuard-style).

import json
import logging
import math
import os
import random
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, AutoConfig, AutoProcessor, AutoTokenizer, AutoModelForImageTextToText
from transformers import get_linear_schedule_with_warmup

from src.utils.ddp_utils import init_ddp, dist_barrier, is_dist_avail_and_initialized
from src.pguard.template_utils import get_generation_prompt_ids
from src.jev.data import JevJsonlDataset, LengthBucketSampler, JevCollator
from src.jev.model import JevProbe, head_specs
from src.jev.metrics import summarize, format_table

logging.basicConfig(format='%(asctime)s -[JevProbe]-[%(name)s]-[%(levelname)s] - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class JevTrainArguments:
    job_name: str = field(default=None)
    model_name_or_path: str = field(default=None)
    train_table: str = field(default=None)
    val_table: str = field(default=None)
    output_path: str = field(default=None)
    design: str = field(default=None)
    loss_type: str = field(default=None)
    max_length: int = field(default=None)
    batch_size: int = field(default=None)
    epochs: int = field(default=None)
    learning_rate: float = field(default=None)
    accumulation_steps: int = field(default=None)
    dropout_prob: float = field(default=None)
    dropout_type: str = field(default=None)
    feature_layers: str = field(default=None)
    marker_sight: str = field(default=None)
    overlap_mode: str = field(default=None)
    max_options: int = field(default=None)
    num_workers: int = field(default=None)
    mega_batch_size: int = field(default=None)
    eval_every_steps: int = field(default=None)
    eval_rows: int = field(default=None)
    seed: int = field(default=None)
    weight_decay: float = field(default=None)
    warmup_ratio: float = field(default=None)
    max_grad_norm: float = field(default=None)
    overwrite: bool = field(default=None)
    model_name: str = field(default=None)


def _from_pretrained(model_class, model_name_or_path):
    try:
        return model_class.from_pretrained(
            model_name_or_path, dtype=torch.bfloat16, attn_implementation='flash_attention_2')
    except (ImportError, ValueError):
        return model_class.from_pretrained(
            model_name_or_path, dtype=torch.bfloat16, attn_implementation='sdpa')


def build_backbone(model_name_or_path):
    config = AutoConfig.from_pretrained(model_name_or_path)
    is_vl = hasattr(config, 'text_config')
    if is_vl:
        processor = AutoProcessor.from_pretrained(model_name_or_path)
        tokenizer = processor.tokenizer
        full_model = _from_pretrained(AutoModelForImageTextToText, model_name_or_path)
        hidden_size = config.text_config.hidden_size
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        from transformers import AutoModelForCausalLM
        full_model = _from_pretrained(AutoModelForCausalLM, model_name_or_path)
        hidden_size = config.hidden_size
    tokenizer.padding_side = 'left'
    tokenizer.truncation_side = 'left'
    # inner transformer only: skips the 248k-vocab lm_head (features are identical)
    extractor = full_model.model
    for p in extractor.parameters():
        p.requires_grad = False
    extractor.eval()
    return extractor, tokenizer, hidden_size


def marker_max_id_for(design, max_options):
    if design == 'slot':
        return 1
    if design == 'option':
        return max_options
    raise ValueError(design)


@torch.no_grad()
def evaluate(model, collator, dataset, batch_size, device, limit):
    model.eval()
    sampler = LengthBucketSampler(dataset.lengths, batch_size, 1, False, 0)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=0)
    records = []
    for batch in loader:
        if limit > 0 and len(records) >= limit:
            break
        probs = model.predict(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            token_type_ids={k: v.to(device) for k, v in batch['token_type_ids'].items()},
            kind=batch['kind'].to(device),
            n_options=batch['n_options'].to(device),
            temperature={},
        ).cpu()
        for i, rid in enumerate(batch['ids']):
            n = int(batch['n_options'][i])
            t = batch['target'][i, :n].tolist()
            p = probs[i, :n].tolist()
            s = sum(p)
            p = [x / s for x in p]
            records.append({'id': rid, 'kind_name': ['choice', 'noul', 'score'][int(batch['kind'][i])],
                            'target': t, 'probs': p})
    model.train()
    return records


def save_checkpoint(probe, args, output_path, tag):
    os.makedirs(output_path, exist_ok=True)
    torch.save(probe.state_dict(), os.path.join(output_path, f'pytorch_model.bin'))
    cfg = {
        'job_name': args.job_name,
        'model_name_or_path': args.model_name_or_path,
        'design': args.design,
        'loss_type': args.loss_type,
        'max_length': args.max_length,
        'feature_layers': args.feature_layers,
        'marker_sight': args.marker_sight,
        'overlap_mode': args.overlap_mode,
        'max_options': args.max_options,
        'marker_max_id': marker_max_id_for(args.design, args.max_options),
        'dropout_prob': args.dropout_prob,
        'dropout_type': args.dropout_type,
        'specs': head_specs(args.design, args.max_options),
        'tag': tag,
    }
    with open(os.path.join(output_path, 'jev_config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def run_train(args, rank, local_rank):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if rank == 0:
        if os.path.exists(args.output_path) and not args.overwrite:
            raise Exception(f'output path exists: {args.output_path}')
        os.makedirs(args.output_path, exist_ok=True)

    extractor, tokenizer, hidden_size = build_backbone(args.model_name_or_path)
    generation_prompt_ids = get_generation_prompt_ids(tokenizer)

    probe = JevProbe(
        feature_extractor=extractor,
        backbone_hidden_size=hidden_size,
        design=args.design,
        max_options=args.max_options,
        dropout_prob=args.dropout_prob,
        dropout_type=args.dropout_type,
        feature_layers=args.feature_layers,
        loss_type=args.loss_type,
    )
    device = f'cuda:{local_rank}'
    probe.to(device)
    trainable = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    logger.info(f'trainable head params: {trainable:,}')
    dist_barrier()
    model = DistributedDataParallel(probe, device_ids=[local_rank], find_unused_parameters=True)
    probe_without_ddp = model.module

    marker_max_id = marker_max_id_for(args.design, args.max_options)
    collator = JevCollator(tokenizer, args.max_length, marker_max_id, args.marker_sight,
                           args.overlap_mode, generation_prompt_ids)
    train_dataset = JevJsonlDataset(args.train_table, 0)
    val_dataset = JevJsonlDataset(args.val_table, args.eval_rows)
    sampler = LengthBucketSampler(train_dataset.lengths, args.batch_size, args.mega_batch_size, True, args.seed)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, collate_fn=collator,
                              num_workers=args.num_workers, pin_memory=False)

    steps_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    num_training_steps = math.ceil(steps_per_epoch * args.epochs / args.accumulation_steps)
    no_decay = ['bias', 'LayerNorm.weight']
    named = list(probe_without_ddp.wrapper.feature_classifier.named_parameters())
    optimizer_grouped_parameters = [
        {'params': [p for n, p in named if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay},
        {'params': [p for n, p in named if any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(num_training_steps * args.warmup_ratio),
        num_training_steps=num_training_steps,
    )
    logger.info(f'train rows={len(train_dataset)} steps/epoch={steps_per_epoch} total steps={num_training_steps}')

    global_step = 0
    best_acc = -1.0
    metric_path = os.path.join(args.output_path, 'metric.log')
    if rank == 0:
        save_checkpoint(probe_without_ddp.wrapper.feature_classifier, args,
                        os.path.join(args.output_path, 'init'), 'random-init')
    model.train()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        total_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader):
            kind = batch['kind'].to(device)
            n_options = batch['n_options'].to(device)
            target = batch['target'].to(device)
            loss, loss_dict, outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                token_type_ids={k: v.to(device) for k, v in batch['token_type_ids'].items()},
                kind=kind, n_options=n_options, target=target,
            )
            (loss / args.accumulation_steps).backward()
            if (batch_idx + 1) % args.accumulation_steps == 0 or (batch_idx + 1) == steps_per_epoch:
                grad_norm = nn.utils.clip_grad_norm_(
                    [p for p in probe.parameters() if p.requires_grad], args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            total_loss += loss.item()
            n_batches += 1
            if global_step > 0 and global_step % 50 == 0 and (batch_idx + 1) % args.accumulation_steps == 0:
                entry = {'epoch': round(epoch + batch_idx / steps_per_epoch, 4), 'step': global_step,
                         'loss': round(loss.item(), 5), 'smooth_loss': round(total_loss / n_batches, 5),
                         'lr': scheduler.get_last_lr()[0]}
                entry.update({k: round(v.item(), 5) for k, v in loss_dict.items()})
                if outputs.get('gate_all_scores') is not None:
                    gates = outputs['gate_all_scores'].mean(dim=[0, 2])
                    entry['gate_top_layers'] = gates.topk(3).indices.tolist()
                line = ','.join(f' {k}={v}' for k, v in entry.items())
                print(line, flush=True)
                if rank == 0:
                    with open(metric_path, 'a') as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

            if args.eval_every_steps > 0 and global_step > 0 and global_step % args.eval_every_steps == 0 \
                    and (batch_idx + 1) % args.accumulation_steps == 0:
                records = evaluate(probe_without_ddp, collator, val_dataset, args.batch_size, device, args.eval_rows)
                summary = summarize(records)
                acc = summary['overall'].get('hard_acc', 0.0)
                logger.info(f'eval @step {global_step}:\n{format_table(summary)}')
                if rank == 0:
                    with open(metric_path, 'a') as f:
                        f.write(json.dumps({'step': global_step, 'eval': summary}, ensure_ascii=False) + '\n')
                    if acc > best_acc:
                        best_acc = acc
                        save_checkpoint(probe_without_ddp.wrapper.feature_classifier, args,
                                        os.path.join(args.output_path, 'best'), f'best-step{global_step}')
                        logger.info(f'new best val hard_acc={acc:.4f}, saved best checkpoint')
                model.train()

        logger.info(f'epoch {epoch} completed, mean loss {total_loss / max(n_batches, 1):.5f}')
        if rank == 0:
            save_checkpoint(probe_without_ddp.wrapper.feature_classifier, args,
                            os.path.join(args.output_path, f'epoch{epoch}'), f'epoch{epoch}')
        dist_barrier()

    if rank == 0:
        save_checkpoint(probe_without_ddp.wrapper.feature_classifier, args, args.output_path, 'final')
        logger.info(f'final model saved to {args.output_path}')
    dist_barrier()
    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    RANK, LOCAL_RANK, WORLD_SIZE = init_ddp() or (0, 0, 1)
    if not is_dist_avail_and_initialized():
        raise Exception('DDP is not initialized; run with torchrun --standalone --nproc_per_node=1')
    parser = HfArgumentParser(JevTrainArguments)
    args = parser.parse_args_into_dataclasses()[0]
    logger.info(args)
    run_train(args, RANK, LOCAL_RANK)