# Jev probe heads on top of the unchanged PGuard EMA feature extractor.
#
# design 'slot':   kind-specific heads (choice/noul/score) over option slots,
#                  read out at a single marker after the full option list.
# design 'option': one shared binary head read out at per-option markers;
#                  option scores are normalized listwise across markers.
#
# Labels are soft distributions over options (Open-Jev `target`); invalid
# slots (>= n_options) are masked to -inf before softmax.

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pguard.modeling_ema import PluginGuard
from src.pguard.wrapper import PguardWrapper
from src.jev.rendering import MAX_OPTIONS, SCORE_MAX_OPTIONS, KIND2ID

NEG_INF = float('-inf')


def head_specs(design, max_options):
    if design == 'slot':
        return [('choice', max_options), ('noul', 2), ('score', SCORE_MAX_OPTIONS)]
    if design == 'option':
        return [('option', 2)]
    raise ValueError(design)


def build_probe(backbone_hidden_size, design, max_options, dropout_prob, dropout_type, feature_layers):
    specs = head_specs(design, max_options)
    classifier_config = {
        'dropout_prob': dropout_prob,
        'dropout_type': dropout_type,
        'classification_heads': specs,
    }
    cfg = type('ProbeConfig', (), {})()
    cfg.hidden_size = backbone_hidden_size
    cfg.classifier = classifier_config
    probe = PluginGuard(cfg)
    return probe, specs


class JevProbe(nn.Module):
    def __init__(self, feature_extractor, backbone_hidden_size, design, max_options,
                 dropout_prob, dropout_type, feature_layers, loss_type):
        super().__init__()
        probe, specs = build_probe(backbone_hidden_size, design, max_options,
                                   dropout_prob, dropout_type, feature_layers)
        self.design = design
        self.max_options = max_options
        self.specs = specs
        self.loss_type = loss_type
        self.wrapper = PguardWrapper(
            feature_extractor=feature_extractor,
            feature_classifier=probe,
            layers=feature_layers,
        )

    def forward(self, input_ids, attention_mask, token_type_ids, kind, n_options, target):
        outputs = self.wrapper(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            label_type=None,
            label_marker=None,
        )
        # masks: (max_marker, B, S') at marker-filtered positions
        masks = outputs['token_type_ids'] > 0
        logits_list = outputs['full_classification_logits']
        if self.design == 'slot':
            loss, loss_dict = slot_loss(logits_list, masks, kind, n_options, target)
        else:
            loss, loss_dict = option_loss(logits_list, masks, n_options, target, self.loss_type)
        return loss, loss_dict, outputs

    def predict(self, input_ids, attention_mask, token_type_ids, kind, n_options, temperature):
        outputs = self.wrapper(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            label_type=None,
            label_marker=None,
        )
        masks = outputs['token_type_ids'] > 0
        logits_list = outputs['full_classification_logits']
        if self.design == 'slot':
            probs = slot_probs(logits_list, masks, kind, n_options, temperature)
        else:
            probs = option_probs(logits_list, masks, n_options, temperature)
        return probs


def _mask_invalid(logits, n_options):
    # logits (B, C) or (B, S', C); slots >= n_options are invalid.
    # returned valid mask broadcasts against logits.
    C = logits.shape[-1]
    ar = torch.arange(C, device=logits.device)
    if logits.dim() == 3:
        valid = ar.view(1, 1, C) < n_options.view(-1, 1, 1)
    else:
        valid = ar.view(1, C) < n_options.view(-1, 1)
    return logits.masked_fill(~valid, NEG_INF), valid


def slot_loss(logits_list, masks, kind, n_options, target):
    m = masks[0]  # (B, S')
    total = None
    n_rows = 0
    loss_dict = {}
    for k, logits in enumerate(logits_list):
        idx = (kind == k).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        lg = logits[idx]  # (b, S', C)
        C = lg.shape[-1]
        lg, valid = _mask_invalid(lg, n_options[idx])
        logp = F.log_softmax(lg.float(), dim=-1)
        logp = logp.masked_fill(~valid, 0.0)
        t = target[idx, :C].unsqueeze(1)
        tok_loss = -(t * logp).sum(-1)  # (b, S')
        mk = m[idx]
        n_tok = mk.sum(1).clamp(min=1)
        row_loss = (tok_loss * mk).sum(1) / n_tok
        has = mk.any(1)
        row_loss = row_loss[has]
        if row_loss.numel() == 0:
            continue
        s = row_loss.sum()
        total = s if total is None else total + s
        n_rows += row_loss.numel()
        loss_dict[f'loss/{["choice", "noul", "score"][k]}'] = row_loss.mean().detach()
    if total is None:
        total = sum(x.sum() for x in logits_list) * 0.0
        n_rows = 1
    return total / n_rows, loss_dict


def option_scores(logits, masks, n_options):
    # logits (B, S', 2) shared binary head; masks (max_options, B, S')
    sel = logits[..., 1].float()  # (B, S')
    scores = []
    for i in range(masks.shape[0]):
        mi = masks[i]
        cnt = mi.sum(1)
        s = (sel * mi).sum(1) / cnt.clamp(min=1)
        s = torch.where(cnt > 0, s, torch.full_like(s, NEG_INF))
        scores.append(s)
    scores = torch.stack(scores, dim=1)  # (B, max_options)
    scores, valid = _mask_invalid(scores, n_options)
    return scores, valid


def option_loss(logits_list, masks, n_options, target, loss_type):
    logits = logits_list[0]
    scores, valid = option_scores(logits, masks, n_options)
    if loss_type == 'listwise':
        logp = F.log_softmax(scores, dim=-1)
        logp = logp.masked_fill(~valid, 0.0)
        row_loss = -(target * logp).sum(-1)
        loss = row_loss.mean()
        return loss, {'loss/option': loss.detach()}
    if loss_type == 'binary':
        logp2 = F.log_softmax(logits.float(), dim=-1)  # (B, S', 2)
        total = None
        n_pairs = 0
        for i in range(masks.shape[0]):
            mi = masks[i]
            cnt = mi.sum(1)
            present = cnt > 0
            if not present.any():
                continue
            t_i = target[:, i].unsqueeze(1)
            tok_loss = -(t_i * logp2[..., 1] + (1 - t_i) * logp2[..., 0])
            row = (tok_loss * mi).sum(1) / cnt.clamp(min=1)
            row = row[present]
            s = row.sum()
            total = s if total is None else total + s
            n_pairs += row.numel()
        if total is None:
            total = logits.sum() * 0.0
            n_pairs = 1
        loss = total / n_pairs
        return loss, {'loss/option': loss.detach()}
    raise ValueError(loss_type)


def slot_probs(logits_list, masks, kind, n_options, temperature):
    B = kind.shape[0]
    probs = torch.zeros(B, MAX_OPTIONS, device=kind.device, dtype=torch.float)
    m = masks[0]
    for k, logits in enumerate(logits_list):
        idx = (kind == k).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        lg = logits[idx].float()
        C = lg.shape[-1]
        temp = temperature.get(['choice', 'noul', 'score'][k], 1.0)
        lg = lg / temp
        lg, valid = _mask_invalid(lg, n_options[idx])
        p = F.softmax(lg, dim=-1)  # (b, S', C)
        mk = m[idx].unsqueeze(-1)
        n_tok = mk.sum(1).clamp(min=1)
        avg = (p * mk).sum(1) / n_tok  # (b, C)
        avg = avg / avg.sum(-1, keepdim=True).clamp(min=1e-12)
        probs[idx, :C] = avg
    return probs


def option_probs(logits_list, masks, n_options, temperature):
    logits = logits_list[0]
    scores, valid = option_scores(logits, masks, n_options)
    temp = temperature.get('option', 1.0)
    p = F.softmax(scores / temp, dim=-1)
    return p