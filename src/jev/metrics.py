# Evaluation metrics for option-distribution predictions.
# hard rows = one-hot targets; soft rows stay in probability metrics.

import math


def _is_hard(target):
    return max(target) == 1.0


def _ece(confidences, corrects, n_bins):
    bins = [[] for _ in range(n_bins)]
    for c, ok in zip(confidences, corrects):
        b = min(int(c * n_bins), n_bins - 1)
        bins[b].append((c, ok))
    total = len(confidences)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        acc = sum(ok for _, ok in bucket) / len(bucket)
        conf = sum(c for c, _ in bucket) / len(bucket)
        ece += len(bucket) / total * abs(acc - conf)
    return ece


def group_metrics(records):
    """records: list of dicts with target, probs (both length n_options), kind_name."""
    n = len(records)
    if n == 0:
        return {}
    hard = [r for r in records if _is_hard(r['target'])]
    tv_sum = 0.0
    brier_sum = 0.0
    nll_sum = 0.0
    for r in records:
        t = r['target']
        p = r['probs']
        tv_sum += 0.5 * sum(abs(a - b) for a, b in zip(p, t))
        brier_sum += sum((a - b) ** 2 for a, b in zip(p, t))
        nll_sum += -sum(a * math.log(max(b, 1e-12)) for a, b in zip(t, p))
    out = {
        'rows': n,
        'hard_rows': len(hard),
        'tv': tv_sum / n,
        'brier': brier_sum / n,
        'nll': nll_sum / n,
    }
    if hard:
        correct = 0
        confs = []
        oks = []
        for r in hard:
            t = r['target']
            p = r['probs']
            ti = t.index(max(t))
            pi = max(range(len(p)), key=lambda i: p[i])
            ok = int(pi == ti)
            correct += ok
            confs.append(max(p))
            oks.append(ok)
        out['hard_acc'] = correct / len(hard)
        out['hard_correct'] = correct
        out['ece'] = _ece(confs, oks, 10)
        if records[0]['kind_name'] == 'score':
            mae_norm = 0.0
            mae_argmax = 0.0
            for r in hard:
                t = r['target']
                p = r['probs']
                ti = t.index(max(t))
                K = len(p)
                denom = max(K - 1, 1)
                mae_norm += sum(p_i * abs(i - ti) for i, p_i in enumerate(p)) / denom
                pi = max(range(K), key=lambda i: p[i])
                mae_argmax += abs(pi - ti) / denom
            out['score_mae_norm'] = mae_norm / len(hard)
            out['score_mae_argmax'] = mae_argmax / len(hard)
    return out


def summarize(records):
    by_kind = {}
    for r in records:
        by_kind.setdefault(r['kind_name'], []).append(r)
    result = {kind: group_metrics(rows) for kind, rows in sorted(by_kind.items())}
    result['overall'] = group_metrics(records)
    return result


def format_table(summary):
    lines = []
    header = f"{'group':<10} {'rows':>7} {'hard':>7} {'hard_acc':>9} {'tv':>8} {'brier':>8} {'nll':>8} {'ece':>7}"
    lines.append(header)
    for name, m in summary.items():
        if not m:
            continue
        acc = f"{m['hard_acc']:.4f}" if 'hard_acc' in m else '-'
        ece = f"{m['ece']:.4f}" if 'ece' in m else '-'
        lines.append(f"{name:<10} {m['rows']:>7} {m['hard_rows']:>7} {acc:>9} {m['tv']:>8.4f} {m['brier']:>8.4f} {m['nll']:>8.4f} {ece:>7}")
        if 'score_mae_norm' in m:
            lines.append(f"{'':<10} score_mae_norm={m['score_mae_norm']:.4f} score_mae_argmax={m['score_mae_argmax']:.4f}")
    return '\n'.join(lines)